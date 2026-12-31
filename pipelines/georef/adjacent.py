"""確信ありになった図郭・街区と、図面の上でつながっている図郭を、同じ変換で置く。

公図の図面は、1 つの XML ファイルの中に図郭が並ぶ。図郭どうしが境を接して描かれている所は続きの図面で、
縮尺も向きも同じなので、片方の置き方がもう片方にも当てはまる。建物が少ない図郭や、初めの置き方が遠い図郭を拾える。
"""
import numpy as np, shapely
from core import apply

TOUCH = 0.5     # 図面の上の距離（m）がこれ以下なら、つながっているとみなす
CONTACT = 0.15  # 外周のうち、つながった相手と接している長さの割合の下限。少しだけ触れている図郭は、続きの図面とは限らない
AGREE = 3       # 同じ図面の別の確信ありの図郭の変換で置いたときとの差（m）の上限。続きの図面なら、どの図郭の変換でも同じ場所に来る
OVERLAP = 0.02  # 置いた筆が、すでに置いた確信ありの筆と重なってよい面積の割合


def placed(p, geoms):
    return shapely.transform(np.array(geoms, dtype=object), lambda a: apply(p, a))


def join(res, geoms_of, steps=8):
    """res の図郭のうち確信ありでも、確信ありの街区を持つ図郭でもないものに、つながった図郭・街区の変換 r['join'] を付ける。
    隣から隣へ steps 段まで広げる。重なりの検査は、その時点で置けている筆の全部に対して行う"""
    seeds, done = {}, []  # 図面ごとの (図面の上の形, 変換, 変換を決めた図郭)、置けている筆
    fits = {}             # 図面ごとの、建物に合わせて決めた (図郭, 変換)
    def add(file, geoms, p, origin):
        seeds.setdefault(file, []).append((shapely.union_all(geoms), p, origin)); done.append(placed(p, geoms))
    def start(r, geoms, p):
        add(r['file'], geoms, p, r['sheet']); fits.setdefault(r['file'], []).append((r['sheet'], p))
    def agree(file, u, p, origin):
        at = shapely.get_coordinates(u.centroid)
        return any(o != origin and np.linalg.norm(apply(q, at) - apply(p, at)) <= AGREE for o, q in fits[file])
    def spread(free):
        for _ in range(steps):
            if not done: return free
            tree = shapely.STRtree(np.concatenate(done)); new, rest = [], []
            for r, gs, u in free:
                gap, k = min(((shapely.distance(u, s[0]), k) for k, s in enumerate(seeds.get(r['file'], []))), default=(np.inf, 0))
                if gap <= TOUCH:
                    s, p, origin = seeds[r['file']][k]
                    if shapely.length(shapely.intersection(u.boundary, s.buffer(TOUCH))) >= CONTACT * u.length and agree(r['file'], u, p, origin):
                        gx = placed(p, gs); a, b = tree.query(shapely.buffer(gx, -1), predicate='intersects')
                        over = shapely.area(shapely.intersection(shapely.buffer(gx[a], -1), tree.geometries[b])).sum() / max(shapely.area(gx).sum(), 1)
                        if over < OVERLAP: r['join'] = p; new.append((r, gs, origin)); continue
                rest.append((r, gs, u))
            if not new: return free
            for r, gs, origin in new: add(r['file'], gs, r['join'], origin)
            free = rest
        return free
    free, late = [], []  # late は recheck.py が足した図郭と spring.py が足した街区。前からの図郭のつながりを変えないように、あとから加える
    for r in res:
        r.pop('join', None)  # 前の周の結果に付いたもの
        gs = np.array(geoms_of(r), dtype=object); added = r['conf'] and r.get('sure', False)
        own = [(gs, r['p'])] if r['conf'] and not added else [(gs[b['mask']], b['p']) for b in r['blocks'] if b['conf'] and not b.get('spring')]
        after = [(r, gs, r['p'])] if added else [(r, gs[b['mask']], b['p']) for b in r['blocks'] if b['conf'] and b.get('spring') and not r['conf']]
        for g, p in own: start(r, g, p)
        late += after
        if not own and not after: free.append((r, gs, shapely.union_all(gs)))
    free = spread(free)
    if late:
        for r, gs, p in late: start(r, gs, p)
        spread(free)
