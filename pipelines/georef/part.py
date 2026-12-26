"""まとまりの中で、つながった筆のかたまり（道路に囲まれた街区）だけがずれていないかを、建物で確かめる。
図面の街区どうしの間隔が実際と違うと、まとまりを 1 つの変換で置いたとき、端の街区だけがずれる。"""
import numpy as np, shapely
from fit import MIN_AREA

STEP, REACH = 2, 15   # かたまりをずらしてみる間隔と、いちばん遠いずらし（m）
NEAR, AWAY = 3, 5     # いまの位置とみなすずらしの上限と、別の位置とみなすずらしの下限（m）
GAIN = 0.2            # 別の位置の点数が、いまの位置の点数をこれより上回るかたまりは公開しない
FEW = 5               # かたまりにかかる建物がこれより少なければ見ない
MIN_PARCELS = 3       # 筆がこれより少ないかたまりは見ない
SHIFTS = np.array([(x, y) for x in range(-14, 15, STEP) for y in range(-14, 15, STEP) if x * x + y * y <= REACH ** 2])
DIST = np.hypot(*SHIFTS.T)


def fitting(parcels, tree, buildings, shift):
    """parcels を shift だけずらしたとき、1 つの筆に面積の 9 割以上が載る建物の数と、かたまりに 3 割より多く載る建物の数"""
    b = shapely.transform(buildings, lambda a: a - shift); area = shapely.area(b)
    i, j = tree.query(b, predicate='intersects')
    f = shapely.area(shapely.intersection(b[i], parcels[j])) / area[i]
    most = np.zeros(len(b)); np.maximum.at(most, i, f)
    return (most >= .9).sum(), (np.bincount(i, f, len(b)) > .3).sum()


def off(parcels, buildings):
    """かたまりを別の位置へずらすと、建物の収まりがはっきり良くなるか"""
    tree = shapely.STRtree(parcels)
    if fitting(parcels, tree, buildings, (0, 0))[1] < FEW: return False
    one, some = np.array([fitting(parcels, tree, buildings, s) for s in SHIFTS]).T
    score = (one + 1) / (some + 2)
    return score[DIST >= AWAY].max() - score[DIST <= NEAR].max() > GAIN


def shifted(parcels, blocks, land, buildings):
    """公開しない筆の印を返す。blocks は置き方が同じ筆のまとまりの番号、land は道・水路などを除いた筆の印。
    道・水路はかたまりをつないでしまうので、かたまりに入れず、印も付けない"""
    out = np.zeros(len(parcels), bool)
    parcels = shapely.make_valid(np.array(parcels, dtype=object)); blocks = np.asarray(blocks)
    buildings = shapely.make_valid(buildings); buildings = buildings[shapely.area(buildings) >= MIN_AREA]
    near = shapely.STRtree(buildings)
    for b in np.unique(blocks[land]):
        k = np.flatnonzero(land & (blocks == b))
        whole = shapely.get_parts(shapely.union_all(shapely.buffer(parcels[k], .3)))
        i, j = shapely.STRtree(whole).query(shapely.point_on_surface(parcels[k]), predicate='intersects')
        for w in np.unique(j):
            m = k[i[j == w]]
            if len(m) < MIN_PARCELS: continue
            around = buildings[near.query(shapely.union_all(parcels[m]).buffer(REACH + 1), predicate='intersects')]
            out[m] = len(around) >= FEW and off(parcels[m], around)
    return out
