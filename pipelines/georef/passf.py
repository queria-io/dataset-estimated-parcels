"""5 周目: 建物が MINB 棟に満たず確信の無い図郭を、農林水産省の筆ポリゴン（f.parquet、prepare.py が作る）の境界に合わせ直す。
1 周目の初めの置き場所（無ければそれまでの結果）から、半径 MAXT m を探す。

使い方: python passf.py <city_code> <chk.pkl> <出力 pkl> [並列数]"""
import sys, os, hashlib, pickle, numpy as np, duckdb, shapely
from multiprocessing import Pool
from shapely import wkb
from core import *
from align2 import SheetField
import alignf

city, chk, out = sys.argv[1], sys.argv[2], sys.argv[3]
MINB = 25  # analyze.py の建物の下限と同じ
c = duckdb.connect()
FG = np.array([proj(wkb.loads(bytes(g))) for (g,) in c.sql("select g from 'f.parquet'").fetchall()], dtype=object)
FXY, FOWN = alignf.field_samples(FG)
FC = np.array([g.centroid.coords[0] for g in FG]) if len(FG) else np.zeros((0, 2))
geo = {(f, i): wkb.loads(bytes(g)) for f, i, g in c.sql(f"select file, fude_id, lg from 'p.parquet' where city_code='{city}' and lg is not null").fetchall()}
res = pickle.load(open(chk, 'rb'))['res']
jobs = []
for r in res:
    if not r.get('ok') or r['conf'] or any(b['conf'] for b in r['blocks']) or r.get('nbuild', 0) >= MINB:
        continue
    gs = np.array([geo[(r['file'], i)] for i in r['ids']], dtype=object)
    jobs.append((r['file'], r['sheet'], r.get('p0', r['p']), r['ids'], gs))


def nfield(p, geoms):
    hull = shapely.transform(shapely.convex_hull(shapely.union_all(list(geoms))), lambda a: apply(p, a))
    return int(shapely.contains_xy(hull, FC[:, 0], FC[:, 1]).sum()) if len(FC) else 0


def run(job):
    file, sh, p0, ids, geoms = job
    try:
        dom = shapely.convex_hull(shapely.union_all(list(geoms))).buffer(5)
        reg = shapely.Polygon(apply(p0, np.asarray(dom.exterior.coords))).buffer(int(os.environ.get('MAXT', 100)) + 80)
        fs = shapely.contains_xy(reg, FC[:, 0], FC[:, 1]) if len(FC) else np.zeros(0, bool)
        if fs.sum() < 10:
            return dict(file=file, sheet=sh, ids=ids, ok=False)
        pts = FXY[np.isin(FOWN, np.flatnonzero(fs))]
        F = SheetField(geoms, dom)
        uv = np.array([[g.centroid.x, g.centroid.y] for g in geoms])
        r = alignf.align_sheet(F, dom, pts, p0, uv, maxt=int(os.environ.get('MAXT', 100)))
        r.update(file=file, sheet=sh, ids=ids, ok=True, p0=p0, n=len(ids), blocks=[], by='field', nfield=nfield(r['p'], geoms))
        print(sh, 'fields %d rate %.3f margin %.3f' % (r['nfield'], r['spr'], r['margin']), flush=True)
        return r
    except Exception as e:
        print('error', sh, e, flush=True)
        return dict(file=file, sheet=sh, ids=ids, ok=False)


if __name__ == '__main__':
    d = out + '.d'; os.makedirs(d, exist_ok=True)
    key = lambda s: os.path.join(d, hashlib.md5(s.encode()).hexdigest() + '.pkl')
    todo = [j for j in jobs if not os.path.exists(key(j[1]))]
    print(len(FG), 'fields;', len(jobs), 'sheets with few buildings;', len(todo), 'todo', flush=True)
    with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else int(os.environ.get('PROCS', 4))) as pool:
        for r in pool.imap_unordered(run, todo, chunksize=1):
            pickle.dump(r, open(key(r['sheet']), 'wb'))
    new = {j[1]: pickle.load(open(key(j[1]), 'rb')) for j in jobs}
    merged = [new[r['sheet']] if r['sheet'] in new and new[r['sheet']].get('ok') else r for r in res]
    pickle.dump(merged, open(out, 'wb'))
