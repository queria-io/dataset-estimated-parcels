"""2 周目: 確信の持てなかった図郭を、同じ図面の近くの確信ありの図郭・街区の変換から始め直す。
近くに 3 つ以上あれば、その並びから図郭の中心の位置を見積もった置き方も使う。"""
import sys, os, hashlib, pickle, numpy as np, duckdb, shapely, time
from multiprocessing import Pool
from shapely import wkb
from core import *; from align2 import SheetField, road_points
import align4, blocks
city, chk, out = sys.argv[1], sys.argv[2], sys.argv[3]
c = duckdb.connect()
B = np.array([proj(wkb.loads(bytes(g))) for (g,) in c.sql("select g from 'b.parquet'").fetchall()], dtype=object)
R = [proj(wkb.loads(bytes(g))) for (g,) in c.sql("select g from 'r.parquet'").fetchall()]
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
def around(near, cen):
    """near の図面上の中心と地図上の中心を相似変換で合わせ、図郭の中心 cen の位置を決めた置き方。図郭は図面の中で間を空けて
    並ぶので、1 つの図郭の変換を離れた図郭に当てるとずれる。回転と縮尺は、近い 3 つの中央値にする"""
    if len(near) < 3: return []
    at = apply(fit_similarity(np.array([u[1] for u in near]), np.array([apply(u[2], u[1][None])[0] for u in near])), cen[None])[0]
    s, th = np.median([u[2][:2] for u in near[:3]], axis=0)
    p = np.array([s, th, *(at - apply((s, th, 0, 0), cen[None])[0])])
    return [] if np.linalg.norm(at - apply(near[0][2], cen[None])[0]) < 15 else [p]


jobs = []
for r in res:
    if r['conf'] or r.get('estimate') or any(b['conf'] for b in r['blocks']): continue
    gs = np.array([geo[(r['file'], i)] for i in r['ids']], dtype=object)
    cen = np.array(shapely.union_all(list(gs)).centroid.coords[0])
    near = sorted([u for u in units if u[0] == r['file']], key=lambda u: np.linalg.norm(u[1] - cen))[:8]
    if near:
        jobs.append((r['file'], r['sheet'], [near[0][2]] + around(near, cen), r['ids'], gs))

PREV = {(r['file'], r['sheet']): r for r in res}

def run(job):
    file, sh, p0s, ids, geoms = job
    try:
        dom = shapely.convex_hull(shapely.union_all(list(geoms))).buffer(5)
        F = SheetField(geoms, dom)
        uv = np.array([[g.centroid.x, g.centroid.y] for g in geoms])
        prev = PREV[(file, sh)]
        cands = list(prev['cands'])
        for p0 in p0s:
            reg = shapely.Polygon(apply(p0, np.asarray(dom.exterior.coords))).buffer(120)
            rs = shapely.contains_xy(reg, RXY[:, 0], RXY[:, 1]); bs = shapely.contains_xy(reg, BXY[:, 0], BXY[:, 1])
            if bs.sum() < 50 or rs.sum() < 30: continue
            bm = np.isin(BOWN, np.unique(BOWN[bs])); _, own = np.unique(BOWN[bm], return_inverse=True)
            cands += align4.align_sheet(F, dom, RXY[rs], BXY[bm], own, p0, uv, maxt=int(os.environ.get("MAXT", 60)))
        if len(cands) == len(prev['cands']): return dict(file=file, sheet=sh, ids=ids, ok=False)
        # 前の周の候補も残して選び直す。前の周の 1 位が正しいまま、新しい起点の探索で失われることがある
        r = align4.choose(cands, uv, prev['pts'])
        # 街区は図郭の候補から合わせる。候補が前の周と同じなら合わせ直さない
        same = [id(p) for p in r['near']] == [id(p) for p in prev['near']]
        r['blocks'] = prev['blocks'] if same else blocks.align_blocks(geoms, r['near'], prev['pts'], RXY, BXY, BOWN)
        r.update(file=file, sheet=sh, ids=ids, ok=True, n=len(ids), pts=prev['pts'])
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
