"""置いた筆が、図面に書かれた町丁目にあるかを確かめる。町丁目の境界から遠く離れて置かれたまとまりの筆は公開しない。"""
import numpy as np, shapely
from shapely import wkb
from core import norm_town, proj

FAR = 400  # まとまりの筆から町丁目の境界までの距離の中央値（m）が、これを超えたら公開しない


def boundaries(c, city):
    """「二丁目」のように丁目の付いた町丁目（e-Stat の小地域）の境界を、名前ごとにまとめる。
    丁目の無い名前は、同じ名前の境界が大字の一部しか覆わないことがあるので使わない"""
    parts = {}
    for name, g in c.sql(f"select area_name, g from 'sa.parquet' where key_code like '{city}%' and area_name is not null").fetchall():
        if '丁目' in norm_town(name, ''): parts.setdefault(norm_town(name, ''), []).append(proj(wkb.loads(bytes(g))))
    return {k: shapely.union_all(v) for k, v in parts.items()}


def far(parcels, blocks, shapes):
    """公開しない筆の印を返す。blocks は置き方が同じ筆のまとまりの番号、shapes は筆ごとの町丁目の形（分からなければ None）。
    形の分かる筆だけで距離の中央値を見る。まとまりの全部の筆が None なら印を付けない"""
    if not len(parcels): return np.zeros(0, bool)
    d = shapely.distance(shapely.point_on_surface(np.array(parcels, dtype=object)), np.array(shapes, dtype=object))
    k = np.flatnonzero(~np.isnan(d)); k = k[np.argsort(np.asarray(blocks)[k], kind='stable')]
    u, first = np.unique(np.asarray(blocks)[k], return_index=True)
    return np.isin(blocks, [b for b, x in zip(u, np.split(d[k], first[1:])) if np.median(x) > FAR])
