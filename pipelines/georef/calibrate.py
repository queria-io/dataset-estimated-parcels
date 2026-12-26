"""確信ありの線を決める材料: 地番図で答えの分かる図郭・街区について、線の引き方ごとに、採る筆の数と 1 位が正しい割合を出す。

使い方: python calibrate.py <1 周目の結果のあるディレクトリ>...（p1.pkl か、途中の p1.pkl.d を読む）
出力: 1 行に、kind（図郭・街区）、点（位置参照情報の点が 3 つ以上あるか）、w（点とのずれ 1m の重み）、rule、線、
採った図郭・街区の数、採った筆の数、そのうち 1 位の置き方の誤差の中央値が 5m 以内の筆の割合
rule の margin は次点との点数の差、z は margin × √建物の数（差が建物何棟分かを、数のばらつきに対して見る）
"""
import sys, os, glob, pickle, numpy as np, duckdb, shapely
from shapely import wkb
import core
from core import *
import align4

SCALE = (0.97, 1.06)


def units(w):
    """答えのある筆が 5 つ以上ある図郭・街区ごとに、候補の点数・点とのずれ・誤差・建物の数を返す"""
    q = lambda sql: duckdb.sql(sql).fetchall()
    core.use_plane(w)
    BC = np.array([proj(wkb.loads(bytes(g))).centroid.coords[0] for (g,) in q(f"select g from '{w}/b.parquet'")])
    ans = {(f, i): core.TO_XY.transform(x, y) for f, i, x, y in q(f"select file, fude_id, lng, lat from '{w}/truth.parquet'")}
    geo = {(f, i): wkb.loads(bytes(g)) for f, i, g in q(f"select file, fude_id, lg from '{w}/p.parquet' where lg is not null")}
    whole = f'{w}/p1.pkl'
    res = pickle.load(open(whole, 'rb')) if os.path.exists(whole) else [pickle.load(open(f, 'rb')) for f in glob.glob(f'{whole}.d/*.pkl')]
    for r in res:
        if not r.get('ok'): continue
        ids = [(r['file'], i) for i in r['ids']]
        for kind, u, mask in [('sheet', r, np.ones(len(ids), bool))] + [('block', b, b['mask']) for b in r['blocks']]:
            keys = [k for k, m in zip(ids, mask) if m]
            known = np.array([k in ans for k in keys])
            if known.sum() < 5: continue
            uv = np.array([geo[k].centroid.coords[0] for k in keys]); xy = np.array([ans[k] for k in keys if k in ans])
            hull = shapely.convex_hull(shapely.union_all([geo[k] for k in keys]))
            nb = lambda p: int(shapely.contains_xy(shapely.transform(hull, lambda a: apply(p, a)), BC[:, 0], BC[:, 1]).sum())
            yield dict(kind=kind, n=len(keys), points=len(r['pts'][0]) >= align4.MIN_ISJ,
                       cands=[dict(v=v, p=p, gap=align4.isj_gap(p, r['pts']), pos=apply(p, uv), nb=nb(p),
                                   err=float(np.median(np.linalg.norm(apply(p, uv[known]) - xy, axis=1)))) for v, p, _ in u['cands']])


def top(u, w):
    """点とのずれの重みを w にして選んだ 1 位と、5m より離れた次点との差"""
    s = np.array([c['v'] - w * c['gap'] for c in u['cands']])
    i = int(np.argmax(s)); b = u['cands'][i]
    others = [x for x, c in zip(s, u['cands']) if np.median(np.linalg.norm(c['pos'] - b['pos'], axis=1)) > 5]
    return b, s[i] - max(others) if others else b['v']


if __name__ == '__main__':
    U = [u for w in sys.argv[1:] for u in units(w)]
    for kind, points in [('sheet', True), ('sheet', False), ('block', True), ('block', False)]:
        X = [u for u in U if (u['kind'], u['points']) == (kind, points)]
        hit = sum(min(c['err'] for c in u['cands']) <= 5 for u in X)
        print(f"{kind} points={points}: {len(X)} 個 {sum(u['n'] for u in X)} 筆、候補に正しい位置がある {hit} 個")
        for w in (0.003, 0.006, 0.01):
            R = [(u['n'], b['err'], m, b['nb']) for u in X for b, m in [top(u, w)] if SCALE[0] <= b['p'][0] <= SCALE[1]]
            for rule, f, minb, lines in [('margin', lambda m, nb: m, 25, (0.05, 0.1, 0.15, 0.2)), ('z', lambda m, nb: m * nb ** 0.5, 10, (0.3, 0.5, 0.7, 1.0, 1.4))]:
                for t in lines:
                    S = [r for r in R if r[3] >= minb and f(r[2], r[3]) >= t]
                    n = sum(r[0] for r in S)
                    print(f"  w={w} {rule}>={t} 建物>={minb}: {len(S)} 個 {n} 筆 正しい {sum(r[0] for r in S if r[1] <= 5) / max(n, 1):.3f}")
