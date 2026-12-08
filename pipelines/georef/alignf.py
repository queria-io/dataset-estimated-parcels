"""図郭 1 枚を、農林水産省の筆ポリゴン（田畑の区画）の境界に合わせる。建物の少ない図郭に使う。

区画は筆と 1 対 1 ではない（何筆かをまとめて 1 区画にしたものがある）。そこで建物の「1 つの筆に収まる割合」の代わりに、
区画の境界の点が図面の筆界（筆の境とすき間）から NEAR m 以内にある割合を合い具合にする。
区画をまとめた側の筆界は区画の境界に現れないが、区画の境界はどれも筆界に乗るはずなので、向きはこれで足りる。"""
import numpy as np, shapely
from scipy import ndimage, fft
from core import fit_similarity, inverse, apply, RES
from align2 import transform_local

NEAR = 1.5  # 筆界の近くとみなす距離 (m)
STEP = 2.0  # 区画の境界に点を取る間隔 (m)


def field_samples(fgeoms, step=STEP):
    """区画ごとに、外周に step m おきの点を取る。owner は区画の番号"""
    pts, owner = [], []
    for i, g in enumerate(fgeoms):
        for p in getattr(g, "geoms", [g]):
            ring = p.exterior
            n = max(int(ring.length / step), 4)
            a = shapely.get_coordinates(shapely.line_interpolate_point(ring, np.linspace(0, ring.length, n, endpoint=False)))
            pts.append(a); owner += [i] * len(a)
    return (np.vstack(pts), np.array(owner)) if pts else (np.zeros((0, 2)), np.zeros(0, int))


def near_map(F):
    """筆界から NEAR m 以内なら 1 の格子（図郭の範囲の外は 0）。F.sd は筆の内側が正・すき間が負の距離（CAP で頭打ち）"""
    sd = np.nan_to_num(F.sd, nan=99)
    return ((np.abs(sd) <= NEAR) & (F.dom > 0)).astype("float32")


def rate(F, near, pts):
    """点のうち図郭の範囲にあるものについて、筆界の近くにある割合と、範囲にある点の数"""
    idx = F.idx(pts)
    d = ndimage.map_coordinates(F.dom, idx, order=0, cval=0) > 0
    v = ndimage.map_coordinates(near, idx, order=0, cval=0) > 0
    return (v[d].mean() if d.any() else 0.0), int(d.sum())


def candidates(F, near, fb, cen, scales, thetas, step=1.0, maxt=100, k=8, min_pts=200):
    """縮尺・回転ごとに、平行移動を FFT で総当たりし、筆界の近くにある割合の高い位置を候補にする"""
    kk = int(step / RES)
    a = near[::kk, ::kk]; dom = F.dom[::kk, ::kk]
    H, W = a.shape
    yy, xx = np.ogrid[:H, :W]
    far = ((yy - H // 2) ** 2 + (xx - W // 2) ** 2) * step ** 2 > maxt ** 2

    def img(q):
        ix = ((q[:, 0] - F.x0) / step).astype(int); iy = ((q[:, 1] - F.y0) / step).astype(int)
        ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        im = np.zeros((H, W), "float32"); np.add.at(im, (iy[ok], ix[ok]), 1)
        return im[::-1, ::-1]
    # scipy.signal.fftconvolve(a, b, mode='same') と同じ値（折り返さない大きさで変換し、中央を切り出す）
    ny, nx = fft.next_fast_len(2 * H, real=True), fft.next_fast_len(2 * W, real=True)
    rows, cols = (H - 1) // 2 + np.arange(H), (W - 1) // 2 + np.arange(W)
    f_a, f_dom = fft.rfft2(a, (ny, nx)), fft.rfft2(dom, (ny, nx))
    conv = lambda fa, fb_: fft.irfft2(fa * fb_, (ny, nx))[np.ix_(rows, cols)]
    cands = []
    for s in scales:
        for th in thetas:
            f_f = fft.rfft2(img(transform_local(fb, cen, s, th, 0, 0)), (ny, nx))
            num, den = conv(f_a, f_f), np.rint(conv(f_dom, f_f))
            sc = num / np.maximum(den, min_pts)
            sc[(den < min_pts) | far] = -9
            mx = ndimage.maximum_filter(sc, size=int(10 / step))
            peaks = np.argwhere((sc == mx) & (sc > -9))
            vals = sc[peaks[:, 0], peaks[:, 1]]
            for j in np.argsort(-vals)[:3]:
                y, x = peaks[j]
                cands.append((vals[j], s, th, (x - W // 2) * step, (y - H // 2) * step))
    cands.sort(key=lambda c: -c[0])
    out = []
    for c in cands:
        if all(np.hypot(c[3] - o[3], c[4] - o[4]) > 6 or abs(c[2] - o[2]) > 0.05 for o in out):
            out.append(c)
        if len(out) >= k:
            break
    return out


def polish(F, near, fb, cen, q, r_t=3.0, r_th=0.015, r_s=0.012):
    best = (rate(F, near, transform_local(fb, cen, *q))[0], q)
    for _ in range(2):
        q = best[1]
        for s in q[0] + np.linspace(-r_s, r_s, 3):
            for th in q[1] + np.linspace(-r_th, r_th, 5):
                base = transform_local(fb, cen, s, th, 0, 0)
                for dx in q[2] + np.linspace(-r_t, r_t, 7):
                    for dy in q[3] + np.linspace(-r_t, r_t, 7):
                        v = rate(F, near, base + [dx, dy])[0]
                        if v > best[0]:
                            best = (v, np.array([s, th, dx, dy]))
        r_t, r_th, r_s = r_t / 3, r_th / 3, r_s / 3
    return best


def align_sheet(F, frame, fxy, p0, uv_check, scales=np.linspace(0.94, 1.06, 5),
                thetas=np.deg2rad(np.arange(-10.5, 10.6, 1.5)), maxt=100):
    """align4.align_sheet と同じ形の結果を返す。spr は筆界の近くにある区画の境界の点の割合"""
    fb = inverse(p0, fxy)
    cen = np.array(frame.centroid.coords[0])
    near = near_map(F)
    cs = candidates(F, near, fb, cen, scales, thetas, maxt=maxt)
    res = []
    for c in cs[:5]:
        v, q = polish(F, near, fb, cen, np.array(c[1:]))
        p = fit_similarity(transform_local(fb, cen, *q), fxy)
        res.append((v, p))
    if not res:
        return dict(p=p0, spr=0.0, second=0.0, margin=0.0, n_cand=0)
    res.sort(key=lambda x: -x[0])
    best_v, best_p = res[0]
    pos = apply(best_p, uv_check)
    others = [v for v, p in res[1:] if np.median(np.linalg.norm(apply(p, uv_check) - pos, axis=1)) > 5]
    second = max(others) if others else 0.0
    return dict(p=best_p, spr=best_v, second=second, margin=best_v - second, n_cand=len(res))
