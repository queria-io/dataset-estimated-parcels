"""置いた筆を、建物が 1 つの筆に収まるように、まとまりごとのアフィン変換（ずらし・縦横の伸び・せん断）で少しだけ直す。

まとまりは、置き方が同じ図郭・街区の筆。建物の角を、その建物が載る筆の境より INSET m 内側に入れる最小二乗を、繰り返し解く。
"""
import numpy as np, shapely
from fit import MIN_AREA

OWN = 0.6         # 建物の面積のうち、この割合以上が載る筆を、その建物の筆とみなす
MIN_BUILDINGS = 8 # 筆の決まった建物がこれより少ないまとまりは直さない
INSET = 0.5       # 建物の角を、筆の境からこの距離（m）だけ内側に入れる
RIDGE = 0.3       # 変換を小さく保つ重み（建物の数に換算）
SOFT = 1.5        # はみ出しがこの距離（m）を超える角は、重みを下げる
CAP = 3.0         # 動かす距離の上限（m）
STEPS = 12


def corners(buildings, parcels):
    """建物の角の座標と、その建物が載る筆、角の重み（建物 1 棟で 1）。建物が足りなければ None"""
    b, p = shapely.STRtree(parcels).query(buildings, predicate='intersects')
    own = shapely.area(shapely.intersection(buildings[b], parcels[p])) >= OWN * shapely.area(buildings[b])
    if own.sum() < MIN_BUILDINGS: return None
    rings = [shapely.get_coordinates(g)[:-1] for g in shapely.simplify(shapely.convex_hull(buildings[b[own]]), .3)]
    n = [len(r) for r in rings]
    return np.vstack(rings), parcels[np.repeat(p[own], n)], np.repeat(1 / np.array(n), n)


def outside(xy, parcels, borders):
    """点ごとの、筆の境の外へ向かう単位ベクトルと、境から外へ出ている距離（内側なら負）"""
    pt = shapely.points(xy)
    v = xy - shapely.get_coordinates(shapely.shortest_line(pt, borders)).reshape(-1, 2, 2)[:, 1]
    d, side = np.linalg.norm(v, axis=1), np.where(shapely.contains(parcels, pt), -1, 1)
    return side[:, None] * v / np.maximum(d, 1e-6)[:, None], side * d


def solve(parcels, buildings):
    """まとまりの筆を動かす関数（座標 → 座標）。直さないときは None"""
    c = corners(buildings, parcels)
    if c is None: return None
    xy, own, weight = c
    borders = shapely.boundary(own)
    cen = shapely.get_coordinates(shapely.centroid(parcels))
    lo, hi = cen.min(0), cen.max(0)
    basis = lambda a: np.column_stack([np.ones(len(a)), (a - (lo + hi) / 2) / max(20, (hi - lo).max() / 2)])
    A, C, ridge = basis(xy), np.zeros((3, 2)), np.sqrt(RIDGE) * np.eye(6)
    for k in range(STEPS):
        # 筆を動かす代わりに、建物の角を逆に動かして測る
        n, d = outside(xy - A @ C, own, borders)
        on = (d + INSET > 0) & (np.abs(d) > 1e-6)
        if on.sum() < 3: break
        r = d[on] + INSET
        w = np.sqrt(weight[on] / (1 + (r / SOFT) ** 2))
        X = np.column_stack([A[on] * n[on][:, :1], A[on] * n[on][:, 1:]])
        y = r + (n[on] * (A[on] @ C)).sum(1)
        new = np.linalg.lstsq(np.vstack([X * w[:, None], ridge]), np.r_[y * w, np.zeros(6)], rcond=None)[0].reshape(2, 3).T
        done = np.abs(new - C).max() < .01
        C = new if k == STEPS - 1 else (C + new) / 2
        if done: break

    def shift(a):
        u = basis(a) @ C
        return a + u * np.minimum(1, CAP / np.maximum(np.linalg.norm(u, axis=1), 1e-9))[:, None]
    return shift


def move(parcels, blocks, buildings):
    """直した筆と、直したまとまりの数を返す。blocks は、置き方が同じ筆のまとまりの番号"""
    out, blocks, n = np.array(parcels, dtype=object), np.asarray(blocks), 0
    if not len(out): return out, 0
    valid = shapely.make_valid(out)
    buildings = shapely.make_valid(buildings[shapely.area(buildings) >= MIN_AREA])
    tree = shapely.STRtree(buildings)
    for b in np.unique(blocks):
        i = np.flatnonzero(blocks == b)
        shift = solve(valid[i], buildings[np.unique(tree.query(valid[i], predicate='intersects')[1])])
        if shift: out[i] = shapely.transform(out[i], shift); n += 1
    return out, n
