"""任意座標系の図面を、町丁目の境界と建物の外形に合わせて実座標へ置く。"""
import functools, json, os, re
import numpy as np, duckdb, shapely
from shapely import wkb
from shapely.ops import unary_union
from pyproj import Transformer
from scipy import ndimage, optimize


def use_plane(w='.'):
    """計算に使う平面を、市区町村の真ん中（prepare.py が書く plane.json）を原点にした横メルカトルにする。
    遠い原点の平面では、図面の北と平面の北が何度もずれ、縮尺も変わる"""
    global TO_XY, TO_LL
    lon, lat = json.load(open(os.path.join(w, 'plane.json')))
    plane = f'+proj=tmerc +lon_0={lon} +lat_0={lat} +k=1 +ellps=GRS80 +units=m'
    TO_XY, TO_LL = Transformer.from_crs(4326, plane, always_xy=True), Transformer.from_crs(plane, 4326, always_xy=True)


if os.path.exists('plane.json'): use_plane()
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
    rows = c.sql(f"select fude_id, oaza, chome, koaza, chiban, lg from 'p.parquet' where file='{file}'").fetchall()
    ids, towns, koazas, chibans, geoms = [], [], [], [], []
    for fid, oaza, chome, koaza, chiban, lg in rows:
        if lg is None:
            continue
        g = wkb.loads(bytes(lg))
        ids.append(fid); towns.append(norm_town(oaza, chome)); koazas.append(koaza); chibans.append(chiban); geoms.append(g)
    geoms = np.array(geoms, dtype=object)
    cen = np.array([[g.centroid.x, g.centroid.y] for g in geoms])
    med = np.median(cen, axis=0)
    keep = np.linalg.norm(cen - med, axis=1) < 4000  # 桁違いの外れ値の筆を除く
    return dict(ids=np.array(ids)[keep], towns=np.array(towns)[keep], koaza=np.array(koazas, dtype=object)[keep], chiban=np.array(chibans)[keep],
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


def norm_koaza(koaza):
    """字の名前をそろえる。登記の「字」は位置参照情報の名前に付かない"""
    return re.sub(r"^字", "", koaza or "").replace("ヶ", "ケ")


@functools.cache
def isj_points():
    """isj.parquet（prepare.py が作る）の点を、町字・字・地番の組ごとに平面直角座標で返す"""
    return {(norm_town(name, ""), norm_koaza(koaza), num): np.array(TO_XY.transform(lng, lat))
            for name, koaza, num, lng, lat in duckdb.sql("""select oaza_chome_name, koaza, block_number, median(lng), median(lat)
              from 'isj.parquet' group by all""").fetchall()}


def isj_pairs(m):
    """図郭 1 枚分の m の、親番ごとの筆の重心と、同じ町字・字・親番の位置参照情報の点。
    地番は字ごとに 1 から振り直されることがあるので、字まで一致する点だけを使う"""
    pts = isj_points()
    keys = {}
    for i, (t, k, ch) in enumerate(zip(m["towns"], m["koaza"], m["chiban"])):
        n = re.match(r"\d+", ch or "")
        if n and (t, norm_koaza(k), n.group(0)) in pts:
            keys.setdefault((t, norm_koaza(k), n.group(0)), []).append(i)
    return (np.array([m["cen"][i].mean(0) for i in keys.values()]).reshape(-1, 2),
            np.array([pts[k] for k in keys]).reshape(-1, 2))


def geometric_median(a):
    t = np.median(a, axis=0)
    for _ in range(12):
        w = 1 / np.maximum(np.linalg.norm(a - t, axis=1), 5)
        t = (a * w[:, None]).sum(0) / w.sum()
    return t


def fit_points(uv, xy, scales, max_deg):
    """uv を xy に合わせる相似変換を、縮尺と回転の格子で探す。外れた点は 100m で頭打ちにする。
    点は 1 つあたり数十 m ずれるので、点だけで回転を決めると図面が大きく回る。公図はほぼ北が上なので、
    回転は ±max_deg 度に限り、0 度から離れるほど不利にする"""
    def fit(s, th):
        r = xy - apply((s, th, 0, 0), uv)
        t = geometric_median(r)
        cost = np.minimum(np.linalg.norm(r - t, axis=1), 100).sum() / 35 + (th / np.deg2rad(8)) ** 2 / 2
        return cost, np.array([s, th, *t])
    return min((fit(s, th) for s in scales for th in np.deg2rad(np.arange(-max_deg, max_deg + 1, 1.0))), key=lambda x: x[0])[1]


SHEET_SCALE = 1.02  # 図郭そのものの縮尺の目安


def isj_init(uv, xy, min_pts=2):
    """図郭 1 枚を、その図郭の点に合わせる。点が min_pts 未満なら None"""
    return fit_points(uv, xy, [SHEET_SCALE], 20) if len(uv) >= min_pts else None


def isj_init_file(uv, xy, min_pts=5):
    """図面全体を点に合わせる。図郭は実際より間を空けて並んでいるので、縮尺も探す"""
    return fit_points(uv, xy, np.arange(0.70, 1.06, 0.03), 15) if len(uv) >= min_pts else None


def starts(m, sheet, p_file, p_town):
    """図郭 sheet の初めの置き方の候補。図郭の点、図面全体の点（p_file）、町字の境界（p_town）の順に、
    前の候補と 40m・5 度以内のものを除いて返す"""
    k = m["sheet"] == sheet
    cu = m["cen"][k].mean(0)
    out = []
    for p in (isj_init(*isj_pairs({a: v[k] for a, v in m.items()})), p_file, p_town):
        if p is None:
            continue
        q = np.array([SHEET_SCALE, p[1], 0, 0])
        q[2:] = apply(p, cu[None])[0] - apply(q, cu[None])[0]
        same = lambda o: np.linalg.norm(apply(o, cu[None]) - apply(q, cu[None])) < 40 and abs(o[1] - q[1]) < np.deg2rad(5)
        if not any(same(o) for o in out):
            out.append(q)
    return out


NOT_LAND = ('道', '水', '長狭物', '無地番')  # 筆の地としない地番。すき間として扱う


def sheet_jobs(c, city, towns, files=None):
    """図郭ごとに、合わせる筆と初めの置き方の候補を返す。道・水路などを除いた筆が 10 未満の図郭は候補を作らない（p0s が None）。
    from_points・from_file・from_town は、図郭の点・図面全体の点・町字の境界のどれで初めの置き方が決まるか"""
    for (file,) in c.sql(f"select distinct file from 'p.parquet' where city_code='{city}' and lg is not null order by 1").fetchall():
        if files and file not in files:
            continue
        m = load_map(c, file)
        sf = dict(c.sql(f"select fude_id, sheet from 'sheet_fude.parquet' where file='{file}'").fetchall())
        m['sheet'] = np.array([sf.get(i, 'none') for i in m['ids']])
        p0, _ = coarse(m, towns)
        pf = isj_init_file(*isj_pairs(m))
        for sh in np.unique(m['sheet']):
            k = m['sheet'] == sh
            land = k & ~np.array([str(x).startswith(NOT_LAND) for x in m['chiban']])
            pts = isj_pairs({a: v[k] for a, v in m.items()})
            yield dict(file=file, sheet=sh, parcels=int(k.sum()), ids=m['ids'][land], geoms=m['geoms'][land], pts=pts,
                       p0s=starts(m, sh, pf, p0) if land.sum() >= 10 else None,
                       from_points=len(pts[0]) >= 2, from_file=pf is not None, from_town=p0 is not None)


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
