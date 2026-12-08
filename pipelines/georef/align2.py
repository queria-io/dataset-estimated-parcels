"""図郭（公図 1 枚）を、道路の中心線と建物の外形に合わせる。"""
import numpy as np, shapely, ast
from shapely import wkb
from scipy import ndimage, optimize
from scipy.signal import fftconvolve
from core import *

def load_roads(c):
    """位置合わせに使う道路の線（経緯度）。環境変数 ROADS=edge なら国土地理院の道路縁（re.parquet、prepare.py が作る）、既定は Overture の道路中心線"""
    import os
    if os.environ.get('ROADS') == 'edge':
        return [proj(wkb.loads(bytes(g))) for (g,) in c.sql("select g from 're.parquet'").fetchall()]
    return [proj(wkb.loads(bytes(g))) for (g,) in c.sql(f"select g from 'r.parquet' where class in {ROAD_CLASSES} and not coalesce(is_bridge,false) and not coalesce(is_tunnel,false)").fetchall()]

ROAD_CLASSES = ('residential', 'unclassified', 'tertiary', 'secondary', 'primary', 'trunk', 'living_street')
CAP = 3.0

def road_points(lines, step=2.0):
    pts = []
    for g in lines:
        for l in getattr(g, 'geoms', [g]):
            n = max(int(l.length / step), 1)
            a = shapely.line_interpolate_point(l, np.linspace(0, l.length, n + 1))
            pts.append(shapely.get_coordinates(a))
    return np.vstack(pts) if pts else np.zeros((0, 2))

def frame_poly(corners):
    c = ast.literal_eval(corners)
    return shapely.Polygon([c['左下座標'], c['右下座標'], c['右上座標'], c['左上座標']])

class SheetField:
    def __init__(self, geoms, frame, pad=120):
        b = np.array(frame.bounds)
        b = [min(b[0], shapely.total_bounds(geoms)[0]), min(b[1], shapely.total_bounds(geoms)[1]),
             max(b[2], shapely.total_bounds(geoms)[2]), max(b[3], shapely.total_bounds(geoms)[3])]
        self.x0, self.y0 = b[0] - pad, b[1] - pad
        W = int((b[2] - b[0] + 2 * pad) / RES); H = int((b[3] - b[1] + 2 * pad) / RES)
        from rasterio import features, transform as rt
        tr = rt.from_origin(self.x0, self.y0 + H * RES, RES, RES)
        lab = features.rasterize(((g, i + 1) for i, g in enumerate(geoms)), out_shape=(H, W), transform=tr, fill=0, dtype='int32')[::-1]
        dom = features.rasterize([(frame.buffer(-3), 1)], out_shape=(H, W), transform=tr, fill=0, dtype='uint8')[::-1]
        edge = np.zeros_like(lab, bool)
        edge[:-1] |= lab[:-1] != lab[1:]; edge[:, :-1] |= lab[:, :-1] != lab[:, 1:]
        edge |= lab == 0
        d_in = ndimage.distance_transform_edt(~edge) * RES
        d_out = ndimage.distance_transform_edt(lab != 0) * RES
        sd = np.clip(np.where(lab > 0, d_in, -d_out), -CAP, CAP).astype('float32')
        self.lab, self.dom = lab, dom.astype('float32')
        self.sd = np.where(dom > 0, sd, np.nan).astype('float32')

    def idx(self, uv):
        return np.vstack([(uv[:, 1] - self.y0) / RES, (uv[:, 0] - self.x0) / RES])

    def mean(self, uv, sign):
        v = ndimage.map_coordinates(np.nan_to_num(self.sd, nan=0), self.idx(uv), order=1, cval=0)
        d = ndimage.map_coordinates(self.dom, self.idx(uv), order=0, cval=0)
        n = d.sum()
        return (sign * v * d).sum() / max(n, 1), n

def transform_local(b, cen, s, th, tx, ty):
    c_, d_ = np.cos(th) / s, np.sin(th) / s
    q = b - cen
    return np.column_stack([c_ * q[:, 0] - d_ * q[:, 1], d_ * q[:, 0] + c_ * q[:, 1]]) + cen + [tx, ty]

def objective(F, rb, bb, cen, q, wr=1.0, wb=1.0):
    sr, nr = F.mean(transform_local(rb, cen, *q), -1)
    sb, nb = F.mean(transform_local(bb, cen, *q), +1)
    return wr * sr + wb * sb, nr, nb

def align(F, frame, rxy, bxy, p0, scales, thetas, step=1.0, wr=1.0, wb=1.0, maxt=100):
    """rxy, bxy: 実座標の道路の点と建物の点。p0: 図面→実座標の初期変換。"""
    rb, bb = inverse(p0, rxy), inverse(p0, bxy)
    cen = np.array(frame.centroid.coords[0])
    k = int(step / RES)
    sd = np.nan_to_num(F.sd[::k, ::k], nan=0); dom = F.dom[::k, ::k]
    H, W = sd.shape
    best = []
    def img(q):
        ix = ((q[:, 0] - F.x0) / step).astype(int); iy = ((q[:, 1] - F.y0) / step).astype(int)
        ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        im = np.zeros((H, W), 'float32'); np.add.at(im, (iy[ok], ix[ok]), 1)
        return im[::-1, ::-1]
    for s in scales:
        for th in thetas:
            ir = img(transform_local(rb, cen, s, th, 0, 0)); ib = img(transform_local(bb, cen, s, th, 0, 0))
            num_r = fftconvolve(sd, ir, mode='same'); den_r = fftconvolve(dom, ir, mode='same')
            num_b = fftconvolve(sd, ib, mode='same'); den_b = fftconvolve(dom, ib, mode='same')
            sc = wr * (-num_r / np.maximum(den_r, 30)) + wb * (num_b / np.maximum(den_b, 30))
            sc[(den_r < 30) | (den_b < 30)] = -9
            yy_, xx_ = np.ogrid[:H, :W]
            sc[((yy_ - H // 2) ** 2 + (xx_ - W // 2) ** 2) * step ** 2 > maxt ** 2] = -9
            j = np.unravel_index(np.argmax(sc), sc.shape)
            best.append((sc[j], s, th, (j[1] - W // 2) * step, (j[0] - H // 2) * step, sc))
    best.sort(key=lambda r: -r[0])
    top = best[0]
    sc = top[5].copy(); H, W = sc.shape
    jy, jx = int(round(top[4] / step)) + H // 2, int(round(top[3] / step)) + W // 2
    yy, xx = np.ogrid[:H, :W]
    sc[(yy - jy) ** 2 + (xx - jx) ** 2 < (8 / step) ** 2] = -9
    second = sc.max()
    q0 = np.array(top[1:5])
    f = lambda q: -objective(F, rb, bb, cen, q, wr, wb)[0]
    r = optimize.minimize(f, q0, method='Powell', bounds=[(scales[0], scales[-1]), (q0[1] - .03, q0[1] + .03), (q0[2] - 4, q0[2] + 4), (q0[3] - 4, q0[3] + 4)])
    q = r.x
    # 局所の補正と初期変換を合わせて、図面→実座標の相似変換にする
    p = fit_similarity(transform_local(np.vstack([rb, bb]), cen, *q), np.vstack([rxy, bxy]))
    return dict(p=p, q=q, score=-r.fun, fft=top[0], second=second, others=[(b[0], b[1], b[2], b[3], b[4]) for b in best[:10]])
