"""align2 の候補を、建物が 1 つの筆に収まる割合で選び直す。"""
import numpy as np
from scipy import ndimage, optimize
from scipy import fft
from core import fit_similarity, inverse, RES
from align2 import transform_local, objective, CAP

def candidates(F, frame, rb, bb, cen, scales, thetas, step=1.0, maxt=100, k=12):
    kk = int(step / RES)
    sd = np.nan_to_num(F.sd[::kk, ::kk], nan=0); dom = F.dom[::kk, ::kk]
    H, W = sd.shape
    yy, xx = np.ogrid[:H, :W]
    far = ((yy - H // 2) ** 2 + (xx - W // 2) ** 2) * step ** 2 > maxt ** 2
    def img(q):
        ix = ((q[:, 0] - F.x0) / step).astype(int); iy = ((q[:, 1] - F.y0) / step).astype(int)
        ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        im = np.zeros((H, W), 'float32'); np.add.at(im, (iy[ok], ix[ok]), 1)
        return im[::-1, ::-1]
    # sd・dom の周波数は 1 度だけ求め、角度と縮尺ごとには道路と建物の像だけを変換する。
    # 使うのは中心から maxt 以内のずれだけなので、そこが折り返さない最小の大きさで変換する
    # (その範囲は scipy.signal.fftconvolve(a, b, mode='same') と同じ値。外は far で捨てる)
    M = int(np.ceil(maxt / step)) + 1
    def size(n):
        o = (n - 1) // 2; lo, hi = o + n // 2 - M, o + n // 2 + M
        return o, fft.next_fast_len(max(hi + 1, 2 * n - 1 - lo), real=True)
    (oy, ny), (ox, nx) = size(H), size(W)
    rows, cols = (oy + np.arange(H)) % ny, (ox + np.arange(W)) % nx
    f_sd, f_dom = fft.rfft2(sd, (ny, nx)), fft.rfft2(dom, (ny, nx))
    def conv(fa, fb):
        return fft.irfft2(fa * fb, (ny, nx))[np.ix_(rows, cols)]
    cands = []
    for s in scales:
        for th in thetas:
            f_r = fft.rfft2(img(transform_local(rb, cen, s, th, 0, 0)), (ny, nx))
            f_b = fft.rfft2(img(transform_local(bb, cen, s, th, 0, 0)), (ny, nx))
            # den は点の数なので整数に丸める (FFT の誤差で 30 の線をまたがないように)
            num_r, den_r = conv(f_sd, f_r), np.rint(conv(f_dom, f_r))
            num_b, den_b = conv(f_sd, f_b), np.rint(conv(f_dom, f_b))
            sc = -num_r / np.maximum(den_r, 30) + num_b / np.maximum(den_b, 30)
            sc[(den_r < 30) | (den_b < 30) | far] = -9
            # 局所最大を 3 つまで
            mx = ndimage.maximum_filter(sc, size=int(10 / step))
            peaks = np.argwhere((sc == mx) & (sc > -9))
            vals = sc[peaks[:, 0], peaks[:, 1]]
            for j in np.argsort(-vals)[:3]:
                y, x = peaks[j]
                cands.append((vals[j], s, th, (x - W // 2) * step, (y - H // 2) * step))
    cands.sort(key=lambda c: -c[0])
    # 位置の近い候補を間引く
    out = []
    for c in cands:
        if all(np.hypot(c[3] - o[3], c[4] - o[4]) > 6 or abs(c[2] - o[2]) > 0.05 for o in out):
            out.append(c)
        if len(out) >= k: break
    return out

def single_parcel_rate(F, pts, owner, nb):
    lab = ndimage.map_coordinates(F.lab, F.idx(pts), order=0, cval=-1)
    dom = ndimage.map_coordinates(F.dom, F.idx(pts), order=0, cval=0)
    ok = np.zeros(nb, bool); seen = np.zeros(nb, bool)
    # 建物ごとに、点が全部同じ筆（>0）か
    first = np.full(nb, -2); same = np.ones(nb, bool); indom = np.ones(nb, bool)
    for o in range(nb): pass
    order = np.argsort(owner, kind='stable'); lab, dom, own = lab[order], dom[order], owner[order]
    starts = np.r_[0, np.flatnonzero(np.diff(own)) + 1]; ends = np.r_[starts[1:], len(own)]
    res = []
    for a, b in zip(starts, ends):
        if dom[a:b].min() == 0: continue
        res.append(lab[a] > 0 and (lab[a:b] == lab[a]).all())
    return np.mean(res) if res else 0.0, len(res)

def align(F, frame, rxy, bxy, bown, p0, scales, thetas, maxt=100):
    rb, bb = inverse(p0, rxy), inverse(p0, bxy)
    cen = np.array(frame.centroid.coords[0])
    cs = candidates(F, frame, rb, bb, cen, scales, thetas, maxt=maxt)
    nb = int(bown.max()) + 1 if len(bown) else 0
    ranked = []
    for c in cs:
        q0 = np.array(c[1:])
        f = lambda q: -objective(F, rb, bb, cen, q)[0]
        r = optimize.minimize(f, q0, method='Powell', bounds=[(scales[0], scales[-1]), (q0[1] - .03, q0[1] + .03), (q0[2] - 4, q0[2] + 4), (q0[3] - 4, q0[3] + 4)], options=dict(maxfev=400))
        spr, n = single_parcel_rate(F, transform_local(bb, cen, *r.x), bown, nb)
        ranked.append(dict(q=r.x, score=-r.fun, spr=spr, nspr=n, fft=c[0]))
    ranked.sort(key=lambda r: -(r['spr'] + 0.15 * r['score']))
    best = ranked[0]
    best['p'] = fit_similarity(transform_local(np.vstack([rb, bb]), cen, *best['q']), np.vstack([rxy, bxy]))
    best['margin'] = (best['spr'] + 0.15 * best['score']) - (ranked[1]['spr'] + 0.15 * ranked[1]['score']) if len(ranked) > 1 else 1
    best['ranked'] = ranked
    return best


class SPR:
    """建物が 1 つの筆に収まる割合を速く数える。"""
    def __init__(self, owner):
        self.order = np.argsort(owner, kind='stable'); own = owner[self.order]
        self.starts = np.r_[0, np.flatnonzero(np.diff(own)) + 1]

    def __call__(self, F, pts):
        return self.many(F, pts, np.zeros((1, 2)))[0]

    def many(self, F, pts, shifts):
        """pts を shifts (m) の分ずつずらした割合を、まとめて数える。"""
        iy, ix = F.idx(pts[self.order])
        sy, sx = shifts[:, 1:2] / RES, shifts[:, 0:1] / RES
        # 最も近い画素 (ndimage.map_coordinates の order=0 と同じ)。外は lab -1・dom 0
        iy = np.floor(iy + sy + 0.5).astype(np.int64); ix = np.floor(ix + sx + 0.5).astype(np.int64)
        H, W = F.lab.shape
        ok = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
        iy, ix = np.where(ok, iy, 0), np.where(ok, ix, 0)
        lab = np.where(ok, F.lab[iy, ix], -1); dom = np.where(ok, F.dom[iy, ix], 0)
        lo = np.minimum.reduceat(lab, self.starts, axis=1); hi = np.maximum.reduceat(lab, self.starts, axis=1)
        din = np.minimum.reduceat(dom, self.starts, axis=1) > 0
        good = (lo == hi) & (lo > 0) & din
        n = din.sum(axis=1)
        return np.where(n > 0, good.sum(axis=1) / np.maximum(n, 1), 0.0)


def polish(F, rb, bb, own, cen, q, r_t=3.0, r_th=0.015, r_s=0.012):
    spr = SPR(own)
    best = (spr(F, transform_local(bb, cen, *q)), q)
    for it in range(2):
        q = best[1]
        d = np.linspace(-r_t, r_t, 7)
        shifts = np.array([(dx, dy) for dx in q[2] + d for dy in q[3] + d])
        for s in q[0] + np.linspace(-r_s, r_s, 3):
            for th in q[1] + np.linspace(-r_th, r_th, 5):
                v = spr.many(F, transform_local(bb, cen, s, th, 0, 0), shifts)
                k = int(np.argmax(v))
                if v[k] > best[0]: best = (v[k], np.array([s, th, *shifts[k]]))
        r_t, r_th, r_s = r_t / 3, r_th / 3, r_s / 3
    return best


def align_polish(F, frame, rxy, bxy, bown, p0, scales, thetas, maxt=100, top=2):
    r = align(F, frame, rxy, bxy, bown, p0, scales, thetas, maxt)
    rb, bb = inverse(p0, rxy), inverse(p0, bxy)
    cen = np.array(frame.centroid.coords[0])
    pol = [polish(F, rb, bb, bown, cen, c['q']) for c in r['ranked'][:top]]
    pol.sort(key=lambda x: -x[0])
    q = pol[0][1]
    r['p'] = fit_similarity(transform_local(np.vstack([rb, bb]), cen, *q), np.vstack([rxy, bxy]))
    r['spr'] = pol[0][0]; r['margin'] = pol[0][0] - (pol[1][0] if len(pol) > 1 else 0)
    r['q'] = q
    return r
