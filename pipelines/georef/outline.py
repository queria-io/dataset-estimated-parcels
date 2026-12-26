"""確信ありの図郭のすき間に、残った図郭の外形をはめ合わせて置けるかを測る（試作）。

使い方: python outline.py（作業ディレクトリで。p4.parquet.chk.pkl・p.parquet・b.parquet・truth.parquet を読む）
図郭ごとに 1 行: 筆の数、答えとのずれ（m）、点数、次点との差、建物が 1 つの筆に収まる割合、まわりにある筆の数、初めの位置のずれ
"""
import os, sys, json, pickle, numpy as np, duckdb, shapely
from multiprocessing import Pool
from shapely import wkb
from scipy import fft
from rasterio.features import rasterize
from rasterio.transform import from_origin
from core import *

REACH, TURN, OVER = 60, 6, 3.0  # 探すずらし（m）と回転（度）、重なりの重み
q = lambda s: duckdb.sql(s).fetchall()
RES_ = pickle.load(open('p4.parquet.chk.pkl', 'rb'))['res']
geo = {(f, i): wkb.loads(bytes(g)) for f, i, g in q("select file, fude_id, lg from 'p.parquet' where lg is not null")}
place = lambda p, gs: shapely.transform(np.array(gs, dtype=object), lambda a: apply(p, a))
solid = lambda gs: shapely.union_all(shapely.buffer(np.array(gs, dtype=object), .3)).buffer(-.3)
own = lambda r: [([geo[(r['file'], i)] for i in r['ids']], r['p'])] if r['conf'] else [([geo[(r['file'], i)] for i in np.array(r['ids'])[b['mask']]], b['p']) for b in r['blocks'] if b['conf']]
DONE = [g for r in RES_ for gs, p in ([([geo[(r['file'], i)] for i in r['ids']], r['join'])] if 'join' in r else own(r)) for g in place(p, gs)]
KNOWN = [proj(wkb.loads(bytes(g))) for (g,) in q("select g from 'p.parquet' where g is not null")]
D = shapely.make_valid(np.array(DONE + KNOWN, dtype=object)); TREE = shapely.STRtree(D)
B = shapely.make_valid(np.array([proj(wkb.loads(bytes(g))) for (g,) in q("select g from 'b.parquet'")], dtype=object)); B = B[shapely.area(B) > 30]; BT = shapely.STRtree(B)
ANS = {(f, i): np.array(TO_XY.transform(x, y)) for f, i, x, y in q("select file, fude_id, lng, lat from 'truth.parquet'")}


def ras(g, x0, y1, n):
    return rasterize([g], out_shape=(n, n), transform=from_origin(x0, y1, 1, 1), dtype='uint8').astype('float32') if not g.is_empty else np.zeros((n, n), 'float32')


def starts(r, c):
    out = []
    for p in [r['p'], r.get('p0')] + list(r.get('near', [])):
        if p is not None and not any(np.hypot(*(apply(p, c[None]) - apply(o, c[None]))[0]) < REACH * .7 for o in out): out.append(np.array(p[:4], float))
    return out[:3]


def spr(gs, p):
    P = shapely.make_valid(place(p, gs)); a, b = BT.query(P, predicate='intersects')
    f = shapely.area(shapely.intersection(P[a], B[b])) / shapely.area(B[b]); top = np.zeros(len(B)); np.maximum.at(top, b, f); tot = np.zeros(len(B)); np.add.at(tot, b, f)
    k = tot > .5
    return float((top[k] > .9).mean()) if k.any() else 0, int(k.sum())


def fit(r):
    """外形の線が、置けた筆の外周に乗る割合から、重なりの割合の OVER 倍を引いた点数で、いちばん良い置き方を探す"""
    gs = [geo[(r['file'], i)] for i in r['ids']]; g = solid(gs); c = np.array(g.centroid.coords[0]); best = []; seen = 0
    for p0 in starts(r, c):
        cx = apply(p0, c[None])[0]; R = np.hypot(*(np.array(g.bounds[2:]) - g.bounds[:2])) * .6; n = 2 * int(R + REACH + 5); x0, y1 = cx[0] - n / 2, cx[1] + n / 2
        k = TREE.query(shapely.box(x0, y1 - n, x0 + n, y1)); seen = max(seen, len(k))
        if len(k) < 5: continue
        occ = solid(D[k]); N = fft.next_fast_len(n * 2, real=True); ft = lambda a: fft.rfft2(a, (N, N))
        fM, fB = ft(ras(occ, x0, y1, n)), ft(ras(occ.boundary.buffer(1.5), x0, y1, n)); m = REACH
        corr = lambda F, a: np.roll(fft.irfft2(F * np.conj(ft(a)), (N, N)), (m, m), (0, 1))[:2 * m + 1, :2 * m + 1]
        for s in p0[0] * np.array([.985, 1, 1.015]):
            for th in p0[1] + np.deg2rad(np.arange(-TURN, TURN + .1, 1)):
                G = shapely.transform(g, lambda a: apply((s, th, 0, 0), a - c) + cx); S, L = ras(G, x0, y1, n), ras(G.boundary.buffer(.7), x0, y1, n)
                sc = corr(fB, L) / L.sum() - OVER * corr(fM, S) / S.sum()
                for _ in range(2):
                    y, x = np.unravel_index(np.argmax(sc), sc.shape); t = cx + [x - m, m - y] - apply((s, th, 0, 0), c[None])[0]
                    best.append((float(sc[y, x]), (s, th, *t))); sc[max(0, y - 5):y + 6, max(0, x - 5):x + 6] = -9
    if not best: return None
    best.sort(key=lambda b: -b[0]); v, p = best[0]; uv = np.array([x.centroid.coords[0] for x in gs])
    other = next((b[0] for b in best if np.median(np.linalg.norm(apply(b[1], uv) - apply(p, uv), axis=1)) > 5), 0)
    k = [j for j, i in enumerate(r['ids']) if (r['file'], i) in ANS]; err = lambda p: float(np.median(np.linalg.norm(apply(p, uv[k]) - np.array([ANS[(r['file'], r['ids'][j])] for j in k]), axis=1))) if len(k) >= 5 else -1
    u, nb = spr(gs, p)
    return len(gs), err(p), v, v - other, u, nb, seen, err(r['p']), r['margin'], r['reason']


if __name__ == '__main__':
    todo = [r for r in RES_ if not r['conf'] and 'join' not in r and not any(b['conf'] for b in r['blocks']) and len(r['ids']) >= 20]
    print('#', os.getcwd().split('/')[-1], 'left', len(todo), 'placed', len(DONE), 'known', len(KNOWN), flush=True)
    with Pool(int(os.environ.get('PROCS', 4))) as pool:
        for x in pool.imap_unordered(fit, todo):
            if x: print('%d %.1f %.2f %.3f %.2f %d %d %.1f %.3f %s' % x, flush=True)
