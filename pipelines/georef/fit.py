"""置いた筆が、建物と、座標の付いた筆に合っているかを確かめる。合わないまとまりの筆と、座標の付いた筆に重なる筆は公開しない。"""
import numpy as np, shapely

MIN_AREA = 30     # これより小さい建物（m2）は物置などが多く、筆をまたいでも見ない
CUT = 0.2         # 筆の境が建物を切る深さ。建物の面積のうち、筆の内と外の小さいほうの割合がこれを超えた筆に crosses_building を付ける
CUT_GROUP = 0.1   # まとまりの検査で、建物に合っている筆とみなす深さの上限
GROUP = 0.3       # 建物のある筆のうち、建物に合っている筆の割合がこれに満たないまとまりは、全部の筆を公開しない
KNOWN = 0.2       # 座標の付いた筆と重なってよい面積の割合


def share(parcels, others, of):
    """重なる組 (parcels の番号, others の番号) と、重なりの面積を of の面積で割った割合"""
    a, b = shapely.STRtree(others).query(parcels, predicate='intersects')
    return a, shapely.area(shapely.intersection(parcels[a], others[b])) / np.maximum(shapely.area(parcels[a] if of == 'parcel' else others[b]), 1e-9)


def check(parcels, blocks, buildings, known):
    """公開しない筆と、境が建物を切っている筆の印を返す。blocks は、置き方が同じ筆のまとまりの番号"""
    if not len(parcels): return np.zeros(0, bool), np.zeros(0, bool)
    parcels = shapely.make_valid(np.array(parcels, dtype=object))
    buildings = shapely.make_valid(buildings[shapely.area(buildings) >= MIN_AREA])
    n = len(parcels); cut, has, over = np.zeros(n), np.zeros(n, bool), np.zeros(n)
    a, f = share(parcels, buildings, 'building')
    np.maximum.at(cut, a, np.minimum(f, 1 - f)); has[a] = True
    if len(known): np.add.at(over, *share(parcels, known, 'parcel'))
    _, g = np.unique(blocks, return_inverse=True)
    good = np.bincount(g, has & (cut <= CUT_GROUP)) / np.maximum(np.bincount(g, has), 1)
    return (good[g] < GROUP) | (over > KNOWN), cut > CUT
