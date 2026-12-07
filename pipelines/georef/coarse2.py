"""図面全体の置き方を、筆が自分の町丁目に入る割合が最大になるよう、縮尺も含めて広く探す。
図面の中の図郭の並びは実際より間が空いているので、縮尺は 0.70〜1.04 を探す。"""
import numpy as np, shapely
from scipy.signal import fftconvolve
from rasterio.features import rasterize
from rasterio.transform import from_origin
from core import apply

def coarse2(m, towns, p_init, res=10.0, span=700, scales=np.arange(0.70, 1.05, 0.02), thetas=np.deg2rad(np.arange(-15, 15.1, 1.5))):
    ts = [t for t in np.unique(m['towns']) if t in towns]
    if not ts: return None, 0
    keep = np.isin(m['towns'], ts)
    uv = m['cen'][keep]; lab = m['towns'][keep]
    w = np.array([g.area for g in m['geoms'][keep]]); w = w / w.sum()
    c_uv = np.average(uv, axis=0, weights=w)
    c_xy = apply(p_init, c_uv[None])[0]
    n = int(2 * (span + 1500) / res)
    x0, y1 = c_xy[0] - n * res / 2, c_xy[1] + n * res / 2
    tr = from_origin(x0, y1, res, res)
    masks = {t: rasterize([towns[t]], out_shape=(n, n), transform=tr).astype('float32') for t in ts}
    k = int(span / res)
    best = (-1, None)
    for s in scales:
        for th in thetas:
            c, d = s * np.cos(th), s * np.sin(th)
            q = uv - c_uv
            xy = np.column_stack([c * q[:, 0] - d * q[:, 1], d * q[:, 0] + c * q[:, 1]])
            ix = np.round(xy[:, 0] / res).astype(int) + n // 2
            iy = n // 2 - np.round(xy[:, 1] / res).astype(int)
            tot = np.zeros((n, n), 'float32')
            for t in ts:
                sel = lab == t
                im = np.zeros((n, n), 'float32')
                ok = sel & (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
                np.add.at(im, (iy[ok], ix[ok]), w[ok])
                tot += fftconvolve(masks[t], im[::-1, ::-1], mode='same')
            sub = tot[n // 2 - k:n // 2 + k + 1, n // 2 - k:n // 2 + k + 1]
            j = np.unravel_index(np.argmax(sub), sub.shape)
            if sub[j] > best[0]:
                dy, dx = j[0] - k, j[1] - k
                best = (sub[j], (s, th, c_xy[0] + dx * res, c_xy[1] - dy * res))
    v, (s, th, cx, cy) = best
    p = np.array([s, th, 0, 0.0]); p[2:] = np.array([cx, cy]) - apply(p, c_uv[None])[0]
    return p, v
