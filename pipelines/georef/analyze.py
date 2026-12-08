"""合わせた結果を筆ごとにまとめ、食い違いを検査する。"""
import os, sys, pickle, numpy as np, duckdb, shapely, pyarrow as pa, pyarrow.parquet as pq
from shapely import wkb
from core import *
pk, city, out = sys.argv[1], sys.argv[2], sys.argv[3]
TH = 0.2
TH_BLOCK = TH
c = duckdb.connect()
res = [r for r in pickle.load(open(pk, 'rb')) if r.get('ok')]
BC = np.array([proj(wkb.loads(bytes(g))).centroid.coords[0] for (g,) in c.sql("select g from 'b.parquet'").fetchall()])
geo = {(f, i): wkb.loads(bytes(g)) for f, i, g in c.sql(f"select file, fude_id, lg from 'p.parquet' where city_code='{city}' and lg is not null").fetchall()}
MINB = 25
MINF = 25
def nbuild(p, gs):
    hull = shapely.transform(shapely.convex_hull(shapely.union_all(list(gs))), lambda a: apply(p, a))
    return int(shapely.contains_xy(hull, BC[:, 0], BC[:, 1]).sum())
for r in res:
    gs = [geo[(r['file'], i)] for i in r['ids']]
    r['nbuild'] = nbuild(r['p'], gs)
    # 筆ポリゴンで合わせた図郭（passf.py）は、建物の代わりに区画の数で下限を見る
    r['conf'] = r['margin'] >= TH and (r['nfield'] >= MINF if r.get('by') == 'field' else r['nbuild'] >= MINB)
    for b in r['blocks']:
        b['nbuild'] = nbuild(b['p'], [gs[k] for k in np.where(b['mask'])[0]])
        b['conf'] = b['margin'] >= TH_BLOCK and b['nbuild'] >= MINB
meta = {(f, i): (o, ch, cb, g) for f, i, o, ch, cb, g in c.sql(f"select file, fude_id, oaza, chome, chiban, lg from 'p.parquet' where city_code='{city}' and lg is not null").fetchall()}
total = c.sql(f"select count(*) from 'p.parquet' where city_code='{city}' and lg is not null").fetchall()[0][0]
rows, polys, blk = [], [], []
for si, r in enumerate(res):
    level = np.array(['none'] * len(r['ids']), dtype=object); P = [None] * len(r['ids']); M = np.zeros(len(r['ids'])); bid = np.full(len(r['ids']), -1)
    if r['conf']:
        for k in range(len(r['ids'])): level[k], P[k], M[k], bid[k] = 'sheet', r['p'], r['margin'], si * 1000
    for bi, b in enumerate(r['blocks']):
        if b['conf']:
            for k in np.where(b['mask'])[0]: level[k], P[k], M[k], bid[k] = 'block', b['p'], b['margin'], si * 1000 + bi + 1
    for k, fid in enumerate(r['ids']):
        o, ch, cb, g = meta[(r['file'], fid)]
        g = wkb.loads(bytes(g))
        row = dict(file=r['file'], fude_id=fid, sheet=r['sheet'], oaza=o, chome=ch, chiban=cb, level=level[k], margin=float(M[k]), lng=None, lat=None, geometry=None)
        if P[k] is not None:
            gx = shapely.transform(g, lambda a: apply(P[k], a))
            pt = gx.representative_point(); lon, lat = TO_LL.transform(pt.x, pt.y)
            row.update(lng=lon, lat=lat, geometry=shapely.to_wkb(shapely.transform(gx, lambda a: np.column_stack(TO_LL.transform(a[:, 0], a[:, 1])))))
            polys.append(gx); blk.append(bid[k])
        rows.append(row)
pq.write_table(pa.Table.from_pylist(rows), out)
lv = {}
for r in rows: lv[r['level']] = lv.get(r['level'], 0) + 1
print('parcels in sheets', len(rows), 'of', total, lv, 'confident share %.1f%%' % (100 * (lv.get('block', 0) + lv.get('sheet', 0)) / total))
# 食い違い: 別の図郭・街区の確信ありの筆と 1m より深く重なる割合
polys = np.array(polys, dtype=object); blk = np.array(blk)
inner = shapely.buffer(polys, -1.0)
tree = shapely.STRtree(polys)
a_idx, b_idx = tree.query(inner, predicate='intersects')
m = blk[a_idx] != blk[b_idx]
ov = np.zeros(len(polys))
inter = shapely.area(shapely.intersection(inner[a_idx[m]], polys[b_idx[m]]))
np.add.at(ov, a_idx[m], inter)
area = shapely.area(polys)
bad = ov / np.maximum(area, 1) > 0.2
print('confident parcels overlapping another block by >20%% of area: %d of %d (%.1f%%)' % (bad.sum(), len(polys), 100 * bad.mean()))
# 公共座標の筆との重なり
pub = np.array([proj(wkb.loads(bytes(g))) for (g,) in c.sql(f"select g from 'p.parquet' where city_code='{city}' and g is not null").fetchall()], dtype=object)
if len(pub):
    pi, qi = shapely.STRtree(polys).query(shapely.buffer(pub, -1.0), predicate='intersects')
    print('public parcels', len(pub), 'touched by confident aligned parcels (overlap deeper than 1m):', len(np.unique(pi)))
pickle.dump(dict(bad=bad, blk=blk, res=res), open(out + '.chk.pkl', 'wb'))
