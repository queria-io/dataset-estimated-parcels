"""align2 の候補を、建物が 1 つの筆に収まる割合で選び直す。"""
import numpy as np
from scipy import ndimage, optimize
from scipy.signal import fftconvolve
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
    cands = []
    for s in scales:
        for th in thetas:
            ir = img(transform_local(rb, cen, s, th, 0, 0)); ib = img(transform_local(bb, cen, s, th, 0, 0))
            num_r = fftconvolve(sd, ir, mode='same'); den_r = fftconvolve(dom, ir, mode='same')
            num_b = fftconvolve(sd, ib, mode='same'); den_b = fftconvolve(dom, ib, mode='same')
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
        idx = F.idx(pts[self.order])
        lab = ndimage.map_coordinates(F.lab, idx, order=0, cval=-1)
        dom = ndimage.map_coordinates(F.dom, idx, order=0, cval=0)
        lo = np.minimum.reduceat(lab, self.starts); hi = np.maximum.reduceat(lab, self.starts)
        din = np.minimum.reduceat(dom, self.starts) > 0
        good = (lo == hi) & (lo > 0)
        return good[din].mean() if din.any() else 0.0


def polish(F, rb, bb, own, cen, q, r_t=3.0, r_th=0.015, r_s=0.012):
    spr = SPR(own)
    best = (spr(F, transform_local(bb, cen, *q)), q)
    for it in range(2):
        q = best[1]
        for s in q[0] + np.linspace(-r_s, r_s, 3):
            for th in q[1] + np.linspace(-r_th, r_th, 5):
                base = transform_local(bb, cen, s, th, 0, 0)
                for dx in q[2] + np.linspace(-r_t, r_t, 7):
                    for dy in q[3] + np.linspace(-r_t, r_t, 7):
                        v = spr(F, base + [dx, dy])
                        if v > best[0]: best = (v, np.array([s, th, dx, dy]))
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
