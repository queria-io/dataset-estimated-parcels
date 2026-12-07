"""2 周目: 確信の持てなかった図郭を、同じ図面の近くの確信ありの図郭・街区の変換から始め直す。"""
import sys, os, hashlib, pickle, numpy as np, duckdb, shapely, time
from multiprocessing import Pool
from shapely import wkb
from core import *; from align2 import SheetField, road_points, ROAD_CLASSES
import align4, blocks
city, lgs, chk, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
c = duckdb.connect()
B = np.array([proj(wkb.loads(bytes(g))) for (g,) in c.sql(f"select g from 'b.parquet' where lg in {lgs}").fetchall()], dtype=object)
R = [proj(wkb.loads(bytes(g))) for (g,) in c.sql(f"select g from 'r.parquet' where class in {ROAD_CLASSES} and not coalesce(is_bridge,false) and not coalesce(is_tunnel,false)").fetchall()]
RXY = road_points(R); BXY, BOWN = building_samples(B)
res = pickle.load(open(chk, 'rb'))['res']
geo = {(f, i): wkb.loads(bytes(g)) for f, i, g in c.sql(f"select file, fude_id, lg from 'p.parquet' where city_code='{city}' and lg is not null").fetchall()}
# 確信ありの単位: (図面, 図面上の中心, 変換)
units = []
for r in res:
    gs = np.array([geo[(r['file'], i)] for i in r['ids']], dtype=object)
    if r['conf']:
        units.append((r['file'], np.array(shapely.union_all(list(gs)).centroid.coords[0]), r['p']))
    for b in r['blocks']:
        if b['conf']:
            units.append((b and r['file'], np.array(shapely.union_all(list(gs[b['mask']])).centroid.coords[0]), b['p']))
jobs = []
for r in res:
    if r['conf'] or any(b['conf'] for b in r['blocks']): continue
    gs = np.array([geo[(r['file'], i)] for i in r['ids']], dtype=object)
    cen = np.array(shapely.union_all(list(gs)).centroid.coords[0])
    near = sorted([u for u in units if u[0] == r['file']], key=lambda u: np.linalg.norm(u[1] - cen))[:1]
    if near:
        jobs.append((r['file'], r['sheet'], [u[2] for u in near], r['ids'], gs))

def run(job):
    file, sh, p0s, ids, geoms = job
    try:
        dom = shapely.convex_hull(shapely.union_all(list(geoms))).buffer(5)
        F = SheetField(geoms, dom)
        uv = np.array([[g.centroid.x, g.centroid.y] for g in geoms])
        best = None
        for p0 in p0s:
            reg = shapely.Polygon(apply(p0, np.asarray(dom.exterior.coords))).buffer(120)
            rs = shapely.contains_xy(reg, RXY[:, 0], RXY[:, 1]); bs = shapely.contains_xy(reg, BXY[:, 0], BXY[:, 1])
            if bs.sum() < 50 or rs.sum() < 30: continue
            bm = np.isin(BOWN, np.unique(BOWN[bs])); _, own = np.unique(BOWN[bm], return_inverse=True)
            r = align4.align_sheet(F, dom, RXY[rs], BXY[bm], own, p0, uv, maxt=int(os.environ.get("MAXT", 60)))
            r['blocks'] = blocks.align_blocks(geoms, r['p'], RXY, BXY, BOWN)
            score = max([r['margin']] + [b['margin'] for b in r['blocks']])
            if best is None or score > best[0]: best = (score, r)
        if best is None: return dict(file=file, sheet=sh, ids=ids, ok=False)
        r = best[1]; r.update(file=file, sheet=sh, ids=ids, ok=True, n=len(ids))
        print(sh, 'margin %.3f' % r['margin'], [round(b['margin'], 2) for b in r['blocks']], flush=True)
        return r
    except Exception as e:
        print('error', sh, e, flush=True)
        return dict(file=file, sheet=sh, ids=ids, ok=False)

if __name__ == '__main__':
    d = out + '.d'; os.makedirs(d, exist_ok=True)
    key = lambda s: os.path.join(d, hashlib.md5(s.encode()).hexdigest() + '.pkl')
    todo = [j for j in jobs if not os.path.exists(key(j[1]))]
    print(len(units), 'confident units;', len(jobs), 'sheets to retry;', len(todo), 'todo', flush=True)
    with Pool(int(os.environ.get('PROCS', 4))) as pool:
        for r in pool.imap_unordered(run, todo, chunksize=1):
            pickle.dump(r, open(key(r['sheet']), 'wb'))
    new = {pickle.load(open(key(j[1]), 'rb'))['sheet']: pickle.load(open(key(j[1]), 'rb')) for j in jobs}
    merged = [new.get(r['sheet'], r) if new.get(r['sheet'], {}).get('ok') else r for r in res]
    pickle.dump(merged, open(out, 'wb'))
