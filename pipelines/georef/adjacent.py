"""確信ありになった図郭・街区と、図面の上でつながっている図郭を、同じ変換で置く。

公図の図面は、1 つの XML ファイルの中に図郭が並ぶ。図郭どうしが境を接して描かれている所は続きの図面で、
縮尺も向きも同じなので、片方の置き方がもう片方にも当てはまる。建物が少ない図郭や、初めの置き方が遠い図郭を拾える。
"""
import numpy as np, shapely
from core import apply

TOUCH = 0.5     # 図面の上の距離（m）がこれ以下なら、つながっているとみなす
CONTACT = 0.15  # 外周のうち、つながった相手と接している長さの割合の下限。少しだけ触れている図郭は、続きの図面とは限らない
OVERLAP = 0.02  # 置いた筆が、すでに置いた確信ありの筆と重なってよい面積の割合


def placed(p, geoms):
    return shapely.transform(np.array(geoms, dtype=object), lambda a: apply(p, a))


def join(res, geoms_of, steps=8):
    """res の図郭のうち確信ありでも、確信ありの街区を持つ図郭でもないものに、つながった図郭・街区の変換 r['join'] を付ける。
    隣から隣へ steps 段まで広げる。重なりの検査は、その時点で置けている筆の全部に対して行う"""
    seeds, done = {}, []  # 図面ごとの (図面の上の形, 変換)、置けている筆
    def add(file, geoms, p):
        seeds.setdefault(file, []).append((shapely.union_all(geoms), p)); done.append(placed(p, geoms))
    free = []
    for r in res:
        r.pop('join', None)  # 前の周の結果に付いたもの
        gs = np.array(geoms_of(r), dtype=object)
        if r['conf']: add(r['file'], gs, r['p'])
        for b in r['blocks']:
            if b['conf'] and not r['conf']: add(r['file'], gs[b['mask']], b['p'])
        if not r['conf'] and not any(b['conf'] for b in r['blocks']): free.append((r, gs, shapely.union_all(gs)))
    for _ in range(steps):
        if not done: return
        tree = shapely.STRtree(np.concatenate(done)); new, rest = [], []
        for r, gs, u in free:
            near = min(((shapely.distance(u, s), k) for k, (s, _) in enumerate(seeds.get(r['file'], []))), default=(np.inf, 0))
            s, p = seeds[r['file']][near[1]] if near[0] <= TOUCH else (None, None)
            if s is not None and shapely.length(shapely.intersection(u.boundary, s.buffer(TOUCH))) >= CONTACT * u.length:
                gx = placed(p, gs); a, b = tree.query(shapely.buffer(gx, -1), predicate='intersects')
                over = shapely.area(shapely.intersection(shapely.buffer(gx[a], -1), tree.geometries[b])).sum() / max(shapely.area(gx).sum(), 1)
                if over < OVERLAP: r['join'] = p; new.append((r, gs)); continue
            rest.append((r, gs, u))
        if not new: return
        for r, gs in new: add(r['file'], gs, r['join'])
        free = rest
