"""1 周目: 町丁目の境界で図面全体を置き、図郭ごと・街区ごとに建物と道路に合わせる。"""
import sys, numpy as np, duckdb, shapely, pickle, time
from multiprocessing import Pool
from shapely import wkb
from core import *; from align2 import SheetField, road_points, ROAD_CLASSES
import align4, blocks
city, lgs, out = sys.argv[1], sys.argv[2], sys.argv[3]
files = [f for f in sys.argv[4].split(',') if f] if len(sys.argv) > 4 else None
c = duckdb.connect()
B = np.array([proj(wkb.loads(bytes(g))) for (g,) in c.sql(f"select g from 'b.parquet' where lg in {lgs}").fetchall()], dtype=object)
R = [proj(wkb.loads(bytes(g))) for (g,) in c.sql(f"select g from 'r.parquet' where class in {ROAD_CLASSES} and not coalesce(is_bridge,false) and not coalesce(is_tunnel,false)").fetchall()]
RXY = road_points(R); BXY, BOWN = building_samples(B)
towns = {}
for name, g in c.sql(f"select area_name, g from 'sa.parquet' where key_code like '{city}%' and area_name is not null").fetchall():
    towns.setdefault(name.replace('ヶ', 'ケ'), proj(wkb.loads(bytes(g))))
jobs = []
for (file,) in c.sql(f"select distinct file from 'p.parquet' where city_code='{city}' and lg is not null order by 1").fetchall():
    if files and file not in files: continue
    m = load_map(c, file)
    sf = dict(c.sql(f"select fude_id, sheet from 'sheet_fude.parquet' where file='{file}'").fetchall())
    m['sheet'] = np.array([sf.get(i, 'none') for i in m['ids']])
    p0, n = coarse(m, towns)
    if p0 is None: continue
    for sh in np.unique(m['sheet']):
        msk = m['sheet'] == sh
        # 道・水路など（長狭物）は筆の地としない。すき間として扱う
        msk &= ~np.array([str(x).startswith(('道', '水', '長狭物', '無地番')) for x in m['chiban']])
        if msk.sum() >= 10:
            jobs.append((file, sh, p0, m['ids'][msk], m['geoms'][msk]))

def run(job):
    try:
        return run1(job)
    except Exception as e:
        print('error', job[1], e, flush=True)
        return dict(file=job[0], sheet=job[1], ids=job[3], ok=False)

def run1(job):
    file, sh, p0, ids, geoms = job
    t = time.time()
    dom = shapely.convex_hull(shapely.union_all(geoms)).buffer(5)
    F = SheetField(geoms, dom)
    reg = shapely.Polygon(apply(p0, np.asarray(dom.exterior.coords))).buffer(180)
    rs = shapely.contains_xy(reg, RXY[:, 0], RXY[:, 1]); bs = shapely.contains_xy(reg, BXY[:, 0], BXY[:, 1])
    if bs.sum() < 50 or rs.sum() < 30:
        return dict(file=file, sheet=sh, ids=ids, ok=False)
    bm = np.isin(BOWN, np.unique(BOWN[bs])); _, own = np.unique(BOWN[bm], return_inverse=True)
    uv = np.array([[g.centroid.x, g.centroid.y] for g in geoms])
    r = align4.align_sheet(F, dom, RXY[rs], BXY[bm], own, p0, uv)
    r.update(file=file, sheet=sh, ids=ids, ok=True, p0=p0, n=len(ids))
    r['blocks'] = blocks.align_blocks(geoms, r['p'], RXY, BXY, BOWN)
    r['sec'] = time.time() - t
    nb = len(r['blocks']); good = sum(b['margin'] >= 0.2 for b in r['blocks'])
    r['block_summary'] = (nb, good, sum(b['n'] for b in r['blocks'] if b['margin'] >= 0.2))
    print(sh, len(ids), 'spr %.2f margin %.3f s %.3f %.0fs blocks %s' % (r['spr'], r['margin'], r['p'][0], r['sec'], r['block_summary']), flush=True)
    return r

if __name__ == '__main__':
    print(len(jobs), 'sheets', flush=True)
    import os, hashlib
    d = out + '.d'; os.makedirs(d, exist_ok=True)
    key = lambda j: os.path.join(d, hashlib.md5(j[1].encode()).hexdigest() + '.pkl')
    todo = [j for j in jobs if not os.path.exists(key(j))]
    print('todo', len(todo), flush=True)
    with Pool(int(sys.argv[5]) if len(sys.argv) > 5 else 4) as pool:
        for r in pool.imap_unordered(run, todo, chunksize=1):
            pickle.dump(r, open(key((r['file'], r['sheet'])), 'wb'))
    res = [pickle.load(open(key(j), 'rb')) for j in jobs]
    pickle.dump(res, open(out, 'wb'))
