"""合わせた結果を筆ごとにまとめ、食い違いを検査する。

使い方: python analyze.py <周の結果 .pkl> <city_code> <出力 .parquet> [town] [adjust] [part]
town を付けると（見直しのあと）、図面に書かれた町丁目から遠く離れたまとまりにも、公開しない印（hold）を付ける（town.py）。
adjust を付けると（4 周目）、公開する確信ありの筆の形を adjust.py で直す。level・margin と、part のほかの hold は直す前の形で決める。
part を付けると（見直しのあと）、直したあとの形で、まとまりの中でずれている街区にも hold を付ける（part.py）
"""
import os, sys, pickle, numpy as np, duckdb, shapely, pyarrow as pa, pyarrow.parquet as pq
from shapely import wkb
from core import *
from align4 import MIN_ISJ
import adjacent, adjust, fit, part, town
pk, city, out = sys.argv[1], sys.argv[2], sys.argv[3]
# 次点との差の下限（図郭, 街区）。位置参照情報の点でも候補を比べられる図郭（点が MIN_ISJ 以上）は、点の無い図郭より小さくてよい
TH = lambda r: (0.1, 0.15) if r['n_isj'] >= MIN_ISJ else (0.2, 0.2)
# 下の段（estimate）: 確信ありの条件は満たさないが、次点との差が TH_LOW 以上で、初めの置き方から MOVE m 未満しか動いていない図郭
TH_LOW = 0.1
MOVE = 30
SCALE = (0.97, 1.06)  # 図面の縮尺がこの外に出た置き方は採らない
# 次点との差が足りるか。recheck.py で見直した図郭・街区は、その結果（sure）に従う
clear = lambda r, th: r.get('sure', r['margin'] >= th)
c = duckdb.connect()
res = [r for r in pickle.load(open(pk, 'rb')) if r.get('ok')]
B = np.array([proj(wkb.loads(bytes(g))) for (g,) in c.sql("select g from 'b.parquet'").fetchall()], dtype=object)
BC = shapely.get_coordinates(shapely.centroid(B))
geo = {(f, i): wkb.loads(bytes(g)) for f, i, g in c.sql(f"select file, fude_id, lg from 'p.parquet' where city_code='{city}' and lg is not null").fetchall()}
MINB = 25
scale_ok = lambda p: SCALE[0] <= p[0] <= SCALE[1]
def area_only(g):
    """面の部分だけにする。形を直したときに線や点が混ざった筆（GeometryCollection）がある"""
    if g.geom_type != 'GeometryCollection': return g
    return shapely.union_all([x for x in g.geoms if x.geom_type in ('Polygon', 'MultiPolygon')])
def lonlat(gx):
    """平面直角座標の形を、出力する列（代表点と形、経緯度）にする"""
    pt = gx.representative_point(); lon, lat = TO_LL.transform(pt.x, pt.y)
    return dict(lng=lon, lat=lat, geometry=shapely.to_wkb(shapely.transform(gx, lambda a: np.column_stack(TO_LL.transform(a[:, 0], a[:, 1])))))
def nbuild(p, gs):
    hull = shapely.transform(shapely.convex_hull(shapely.union_all(list(gs))), lambda a: apply(p, a))
    return int(shapely.contains_xy(hull, BC[:, 0], BC[:, 1]).sum())
for r in res:
    gs = [geo[(r['file'], i)] for i in r['ids']]
    r['nbuild'] = nbuild(r['p'], gs)
    r['conf'] = clear(r, TH(r)[0]) and r['nbuild'] >= MINB and scale_ok(r['p'])
    cu = np.array(shapely.union_all(gs).centroid.coords[0])[None]
    r['move'] = float(np.linalg.norm(apply(r['p0'], cu) - apply(r['p'], cu))) if 'p0' in r else None
    r['estimate'] = ('sure' not in r and not r['conf'] and r['margin'] >= TH_LOW and r['nbuild'] >= MINB and scale_ok(r['p'])
                     and r['move'] is not None and r['move'] < MOVE)
    # 確信ありにならなかった理由（georef.py report が数える）
    r['reason'] = ('confident' if r['conf'] else 'estimate' if r['estimate'] else 'few_buildings' if r['nbuild'] < MINB
                   else 'low_margin' if not clear(r, TH(r)[0]) else 'scale')
    for b in r['blocks']:
        b['nbuild'] = nbuild(b['p'], [gs[k] for k in np.where(b['mask'])[0]])
        minb = 5 if b.get('spring') else MINB
        b['conf'] = clear(b, TH(b)[1]) and b['nbuild'] >= minb and scale_ok(b['p'])
# 確信ありの図郭・街区と図面の上でつながった図郭（下の段の図郭も含む）は、同じ変換で置く
adjacent.join(res, lambda r: [geo[(r['file'], i)] for i in r['ids']])
meta = {(f, i): (o, ch, cb, g) for f, i, o, ch, cb, g in c.sql(f"select file, fude_id, oaza, chome, chiban, lg from 'p.parquet' where city_code='{city}' and lg is not null").fetchall()}
total = c.sql(f"select count(*) from 'p.parquet' where city_code='{city}' and lg is not null").fetchall()[0][0]
rows, polys, blk, at, placed, where = [], [], [], [], [], []
for si, r in enumerate(res):
    level = np.array(['none'] * len(r['ids']), dtype=object); P = [None] * len(r['ids']); M = np.zeros(len(r['ids'])); bid = np.full(len(r['ids']), -1)
    if 'join' in r:
        for k in range(len(r['ids'])): level[k], P[k], M[k], bid[k] = 'adjacent', r['join'], r['margin'], si * 1000
    elif r['conf'] or r['estimate']:
        for k in range(len(r['ids'])): level[k], P[k], M[k], bid[k] = 'sheet' if r['conf'] else 'estimate', r['p'], r['margin'], si * 1000
    for bi, b in enumerate(r['blocks']):
        if b['conf']:
            for k in np.where(b['mask'])[0]: level[k], P[k], M[k], bid[k] = 'block', b['p'], b['margin'], si * 1000 + bi + 1
    for k, fid in enumerate(r['ids']):
        o, ch, cb, g = meta[(r['file'], fid)]
        g = area_only(wkb.loads(bytes(g)))
        row = dict(file=r['file'], fude_id=fid, sheet=r['sheet'], oaza=o, chome=ch, chiban=cb, level=level[k], margin=float(M[k]),
                   block=int(bid[k]), hold=False, crosses_building=False, lng=None, lat=None, geometry=None)
        if g.is_empty: row['level'] = 'none'
        elif P[k] is not None:
            gx = shapely.transform(g, lambda a: apply(P[k], a))
            row.update(lonlat(gx))
            placed.append(gx); where.append(len(rows))
            if level[k] != 'estimate': polys.append(gx); blk.append(bid[k]); at.append(len(rows))
        rows.append(row)
lv = {}
for r in rows: lv[r['level']] = lv.get(r['level'], 0) + 1
print('parcels in sheets', len(rows), 'of', total, lv, 'confident share %.1f%%' % (100 * sum(lv.get(k, 0) for k in ('block', 'sheet', 'adjacent')) / total))
# 食い違い（確信ありの筆だけで測る）: 別の図郭・街区の確信ありの筆と 1m より深く重なる割合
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
# 公開しない筆に印（hold）を付ける（block は置き方が同じ筆のまとまりの番号）。公開する形にするとき export.py が除く
# 見直しの前から公開する筆（was）は、見直しで足した筆との重なりでは除かない
was = {(r['file'], i) for r in res for i in r.get('was', ())}
new = np.array([(rows[i]['file'], rows[i]['fude_id']) not in was for i in at], bool)
seen = new[a_idx[m]] | ~new[b_idx[m]]
over = np.bincount(a_idx[m][seen], inter[seen], len(polys))
for i in np.where(over / np.maximum(area, 1) > 0.2)[0]: rows[at[i]]['hold'] = True
# 地番が「地区外」「別図」で始まる筆は、座標の付いた図面の余白を表す大きな図形で、土地ではない。そこに任意座標系の図面の筆が入る
pub = np.array([proj(wkb.loads(bytes(g))) for (g,) in c.sql(f"""select g from 'p.parquet' where city_code='{city}' and g is not null
  and not regexp_matches(coalesce(chiban, ''), '^(地区外|別図)')""").fetchall()], dtype=object)
pub = shapely.make_valid(pub); blocks = np.array([rows[i]['block'] for i in where])
hold, cut = fit.check(placed, blocks, B, pub)
for i, h in zip(where, hold): rows[i]['hold'] = rows[i]['hold'] or bool(h)
if 'town' in sys.argv[4:] and len(placed):
    towns = town.boundaries(c, city)
    names = {(f, i): norm_town(o, ch or k) for f, i, o, ch, k in c.sql(f"select file, fude_id, oaza, chome, koaza from 'p.parquet' where city_code='{city}' and lg is not null").fetchall()}
    sure = np.array([rows[i]['level'] != 'estimate' for i in where])
    # 丁目を字の欄に書いた図面があるので、丁目の欄が空なら字を丁目とみなす
    shapes = [towns.get(names[(rows[i]['file'], rows[i]['fude_id'])]) if s else None for i, s in zip(where, sure)]
    away = town.far(placed, blocks, shapes) & sure
    for j in np.flatnonzero(away): rows[where[j]]['hold'] = True
    print('confident parcels away from their town: %d (town known for %d of %d)' % (away.sum(), sum(x is not None for x in shapes), sure.sum()))
adjusted = 0
if 'adjust' in sys.argv[4:] and placed:
    k = np.array([rows[i]['level'] != 'estimate' and not rows[i]['hold'] for i in where])
    placed = np.array(placed, dtype=object)
    placed[k], adjusted = adjust.move(placed[k], blocks[k], B)
    for j in np.flatnonzero(k): rows[where[j]].update(lonlat(placed[j]))
    cut = fit.check(placed, blocks, B, pub)[1]
if 'part' in sys.argv[4:] and len(placed):
    k = np.array([rows[i]['level'] != 'estimate' and not rows[i]['hold'] for i in where])
    land = np.array([not str(rows[i]['chiban']).startswith(('道', '水', '長狭物', '無地番')) for i in where])
    off = np.zeros(len(where), bool); off[k] = part.shifted(np.array(placed, dtype=object)[k], blocks[k], land[k], B)
    for j in np.flatnonzero(off): rows[where[j]]['hold'] = True
    print('confident parcels in shifted parts: %d of %d' % (off.sum(), k.sum()))
for i, x in zip(where, cut): rows[i]['crosses_building'] = bool(x)
pq.write_table(pa.Table.from_pylist(rows), out)
print('confident parcels overlapping another block by >20%% of area: %d of %d (%.1f%%)' % (bad.sum(), len(polys), 100 * bad.mean()))
# 公共座標の筆との重なり
if len(pub):
    pi, qi = shapely.STRtree(polys).query(shapely.buffer(pub, -1.0), predicate='intersects')
    print('public parcels', len(pub), 'touched by confident aligned parcels (overlap deeper than 1m):', len(np.unique(pi)))
pickle.dump(dict(bad=bad, blk=blk, res=res, adjusted=adjusted), open(out + '.chk.pkl', 'wb'))
