"""任意座標系の図面を、町丁目の境界と建物の外形に合わせて実座標へ置く。"""
import functools, re
import numpy as np, duckdb, shapely
from shapely import wkb
from shapely.ops import unary_union
from pyproj import Transformer
from scipy import ndimage, optimize

TO_XY = Transformer.from_crs(4326, 6677, always_xy=True)  # JGD2011 平面直角 9 系
TO_LL = Transformer.from_crs(6677, 4326, always_xy=True)
KAN = dict(zip("１２３４５６７８９", "一二三四五六七八九"))
RES = 0.5  # ラスタの解像度 (m)


def norm_town(oaza, chome):
    """町字の名前をそろえる。小地域の名前には「大字」が付かないので外す"""
    c = "".join(KAN.get(ch, ch) for ch in (chome or ""))
    return re.sub(r"^大字", "", (oaza or "") + c).replace("ヶ", "ケ")


def load_towns(c, city):
    """町字の形を、登記と同じ大字・丁目の名前ごとにまとめる。字に分かれた町字は大字・丁目の形につなぐ。
    町字の形に無い名前だけ、町丁目（e-Stat の小地域）の境界を使う"""
    parts = {}
    for oaza, chome, g in c.sql("select oaza, chome, g from 'town.parquet' where shape_method <> 'parent_oaza'").fetchall():
        parts.setdefault(norm_town(oaza, chome), []).append(shapely.make_valid(proj(wkb.loads(bytes(g)))))
    sa = {}
    for name, g in c.sql(f"select area_name, g from 'sa.parquet' where key_code like '{city}%' and area_name is not null").fetchall():
        sa.setdefault(norm_town(name, ""), []).append(proj(wkb.loads(bytes(g))))
    return {k: unary_union(v) for k, v in {**sa, **parts}.items()}


def proj(geom):
    return shapely.transform(geom, lambda a: np.column_stack(TO_XY.transform(a[:, 0], a[:, 1])))


# 相似変換 p = (s, theta, tx, ty): 図面 (u, v) -> 平面 (x, y)
def apply(p, uv):
    s, th, tx, ty = p
    c, d = s * np.cos(th), s * np.sin(th)
    return np.column_stack([c * uv[:, 0] - d * uv[:, 1] + tx, d * uv[:, 0] + c * uv[:, 1] + ty])


def inverse(p, xy):
    s, th, tx, ty = p
    q = (xy - [tx, ty]) / s
    c, d = np.cos(-th), np.sin(-th)
    return np.column_stack([c * q[:, 0] - d * q[:, 1], d * q[:, 0] + c * q[:, 1]])


def fit_similarity(uv, xy, w=None):
    """重み付き最小二乗の相似変換（Umeyama）。"""
    w = np.ones(len(uv)) if w is None else w
    w = w / w.sum()
    mu, mx = w @ uv, w @ xy
    a, b = uv - mu, xy - mx
    z = (a[:, 0] + 1j * a[:, 1]); t = (b[:, 0] + 1j * b[:, 1])
    k = (w * np.conj(z) * t).sum() / (w * np.abs(z) ** 2).sum()
    s, th = abs(k), np.angle(k)
    tx, ty = mx - apply((s, th, 0, 0), mu[None])[0]
    return np.array([s, th, tx, ty])


def load_map(c, file):
    rows = c.sql(f"select fude_id, oaza, chome, chiban, lg from 'p.parquet' where file='{file}'").fetchall()
    ids, towns, chibans, geoms = [], [], [], []
    for fid, oaza, chome, chiban, lg in rows:
        if lg is None:
            continue
        g = wkb.loads(bytes(lg))
        ids.append(fid); towns.append(norm_town(oaza, chome)); chibans.append(chiban); geoms.append(g)
    geoms = np.array(geoms, dtype=object)
    cen = np.array([[g.centroid.x, g.centroid.y] for g in geoms])
    med = np.median(cen, axis=0)
    keep = np.linalg.norm(cen - med, axis=1) < 4000  # 桁違いの外れ値の筆を除く
    return dict(ids=np.array(ids)[keep], towns=np.array(towns)[keep], chiban=np.array(chibans)[keep],
                geoms=geoms[keep], cen=cen[keep])


def coarse(m, towns_real, low=0.6):
    """町丁目ごとの筆の和集合の重心を、境界の重心に合わせる。"""
    uv, xy, w = [], [], []
    for t in np.unique(m["towns"]):
        if t not in towns_real:
            continue
        u = unary_union(list(m["geoms"][m["towns"] == t]))
        r = towns_real[t]
        cover = u.area / r.area
        if low < cover < 1.1:  # 町丁目をほぼ覆う図面だけ使う
            uv.append([u.centroid.x, u.centroid.y]); xy.append([r.centroid.x, r.centroid.y]); w.append(r.area)
    if not uv and low > 0.2:
        # 大字が広く、1 つの図面が大字の一部しか覆わない地域（農地・山林）。粗い置き方でも、あとの周で探し直す
        return coarse(m, towns_real, 0.2)
    uv, xy = np.array(uv), np.array(xy)
    if len(uv) >= 2:
        p = fit_similarity(uv, xy, np.array(w))
        p[0] = 1.0  # 縮尺は図面のメートルを信じて 1 から始める
        p[2:] = (xy - apply(p, uv) + p[2:]).mean(0)
    elif len(uv) == 1:
        p = np.array([1.0, 0.0, *(xy[0] - uv[0])])
    else:
        return None, 0
    return p, len(uv)


@functools.cache
def isj_points():
    """isj.parquet（prepare.py が作る）の点を、町字と地番の組ごとに平面直角座標で返す"""
    return {(norm_town(name, ""), num): np.array(TO_XY.transform(lng, lat))
            for name, num, lng, lat in duckdb.sql("select oaza_chome_name, block_number, lng, lat from 'isj.parquet'").fetchall()}


def isj_init(m, min_pts=5):
    """位置参照情報の地番（親番）の点に、親番ごとの筆の重心を最小二乗で合わせる。図郭 1 枚分の m を渡す。
    合う点が min_pts 未満なら None。点は 1 つあたり数十 m ずれるので、外れた点を落として合わせ直す"""
    pts = isj_points()
    keys = {}
    for i, (t, ch) in enumerate(zip(m["towns"], m["chiban"])):
        n = re.match(r"\d+", ch or "")
        if n and (t, n.group(0)) in pts:
            keys.setdefault((t, n.group(0)), []).append(i)
    if len(keys) < min_pts:
        return None
    uv = np.array([m["cen"][i].mean(0) for i in keys.values()]); xy = np.array([pts[k] for k in keys])
    keep = np.ones(len(uv), bool)
    for _ in range(3):
        p = fit_similarity(uv[keep], xy[keep])
        p[0] = 1.0  # 縮尺は図面のメートルを信じる
        p[2:] += (xy[keep] - apply(p, uv[keep])).mean(0)
        r = np.linalg.norm(apply(p, uv) - xy, axis=1)
        keep = r < max(3 * np.median(r[keep]), 20)
    return p if keep.sum() >= min_pts else None


class Field:
    """図面の筆の境界からの符号付き距離（筆の内側が正、すき間が負）。"""

    def __init__(self, m, pad=60):
        b = shapely.total_bounds(m["geoms"])
        self.x0, self.y0 = b[0] - pad, b[1] - pad
        W = int((b[2] - b[0] + 2 * pad) / RES); H = int((b[3] - b[1] + 2 * pad) / RES)
        from rasterio import features, transform as rt
        tr = rt.from_origin(self.x0, self.y0 + H * RES, RES, RES)
        lab = features.rasterize(((g, i + 1) for i, g in enumerate(m["geoms"])), out_shape=(H, W), transform=tr, fill=0, dtype="int32")
        self.lab = lab[::-1]  # 行 0 が y0
        edge = np.zeros_like(self.lab, bool)
        edge[:-1] |= self.lab[:-1] != self.lab[1:]; edge[:, :-1] |= self.lab[:, :-1] != self.lab[:, 1:]
        edge |= self.lab == 0
        d_in = ndimage.distance_transform_edt(~edge) * RES
        d_out = ndimage.distance_transform_edt(self.lab != 0) * RES
        self.sd = np.where(self.lab > 0, d_in, -d_out).astype("float32")

    def idx(self, uv):
        return np.vstack([(uv[:, 1] - self.y0) / RES, (uv[:, 0] - self.x0) / RES])

    def sample(self, uv, cap=3.0):
        v = ndimage.map_coordinates(self.sd, self.idx(uv), order=1, cval=np.nan)
        return np.clip(v, -cap, cap)

    def label(self, uv):
        return ndimage.map_coordinates(self.lab, self.idx(uv), order=0, cval=-1)


def building_samples(bgeoms):
    """建物ごとに重心と、頂点を重心へ 30% 寄せた点を取る。"""
    pts, owner = [], []
    for i, g in enumerate(bgeoms):
        if g.geom_type != "Polygon":
            g = max(getattr(g, "geoms", [g]), key=lambda x: x.area)
        ring = np.asarray(g.exterior.coords)[:-1]
        cx, cy = g.centroid.x, g.centroid.y
        q = ring + 0.3 * ([cx, cy] - ring)
        pts.append([[cx, cy]]); pts.append(q); owner += [i] * (1 + len(q))
    return np.vstack(pts), np.array(owner)


def score(p, field, bxy):
    v = field.sample(inverse(p, bxy))
    return np.nan_to_num(v, nan=-3.0).mean(), np.isfinite(v).mean()


def refine(p0, field, bxy, search=40, step=4, ang=np.deg2rad(4)):
    """平行移動と回転の格子探索のあと、縮尺も含めて局所最適化する。"""
    sub = bxy[np.random.default_rng(0).choice(len(bxy), min(len(bxy), 40000), replace=False)]
    best = (-9, p0)
    for th in np.linspace(-ang, ang, 9):
        for dx in np.arange(-search, search + 1, step):
            for dy in np.arange(-search, search + 1, step):
                p = p0 + [0, th, dx, dy]
                s, cov = score(p, field, sub)
                if cov > 0.2 and s > best[0]:
                    best = (s, p)
    def f(q):
        sc, cov = score(np.array([np.exp(q[0]), q[1], q[2], q[3]]), field, bxy)
        return 9.0 if cov < 0.5 or not np.isfinite(sc) else -sc
    q0 = np.array([np.log(best[1][0]), *best[1][1:]])
    bnd = [(-0.03, 0.03), (q0[1] - 0.05, q0[1] + 0.05), (q0[2] - 15, q0[2] + 15), (q0[3] - 15, q0[3] + 15)]
    r = optimize.minimize(f, q0, method="Powell", bounds=bnd, options=dict(xtol=1e-5, ftol=1e-6))
    q = r.x
    return np.array([np.exp(q[0]), q[1], q[2], q[3]]), -r.fun, best


def fft_search(field, bxy_local0, cen, scales, thetas, cap=3.0, step=1.0):
    """回転・縮尺ごとに、建物の点の密度と符号付き距離の相互相関で平行移動を探す。
    bxy_local0: 初期変換で図面座標に戻した建物の点。cen: 回転の中心（図面座標）。"""
    from scipy.signal import fftconvolve
    k = int(step / RES)
    sd = np.clip(field.sd[::k, ::k], -cap, cap)
    H, W = sd.shape
    res = []
    for s in scales:
        for th in thetas:
            c, d = np.cos(th) / s, np.sin(th) / s
            q = bxy_local0 - cen
            q = np.column_stack([c * q[:, 0] - d * q[:, 1], d * q[:, 0] + c * q[:, 1]]) + cen
            ix = ((q[:, 0] - field.x0) / step).astype(int); iy = ((q[:, 1] - field.y0) / step).astype(int)
            ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
            img = np.zeros_like(sd); np.add.at(img, (iy[ok], ix[ok]), 1)
            corr = fftconvolve(sd, img[::-1, ::-1], mode="same") / max(len(q), 1)
            j = np.unravel_index(np.argmax(corr), corr.shape)
            res.append((corr[j], s, th, (j[1] - W // 2) * step, (j[0] - H // 2) * step, corr))
    return res
