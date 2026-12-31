"""spring.py が選んだ街区の組み合わせの特徴量と、答えとの差を、図郭ごとに 1 行の CSV にして標準出力へ書く。

使い方: python collect.py <city_code> <作業ディレクトリ> >> features.csv
作業ディレクトリは georef.py run --sheets 60 の結果（recheck.pkl・before.parquet と材料）に、答えの truth.parquet（file・fude_id・lng・lat）を足したもの。
"""
import csv, os, runpy, sys
from multiprocessing import get_context
import duckdb, numpy as np, shapely

GEOREF = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'pipelines', 'georef')
sys.path.insert(0, GEOREF)
from core import TO_XY

city, work = sys.argv[1:3]
os.chdir(work)
sys.argv = ['spring.py', city, 'before.parquet', 'recheck.pkl', '']
spring = runpy.run_path(os.path.join(GEOREF, 'spring.py'))
truth = {(f, i): TO_XY.transform(lng, lat) for f, i, lng, lat in duckdb.sql("select file, fude_id, lng, lat from 'truth.parquet'").fetchall()}


def row(n):
    x, r = spring['best_fit'](n), spring['res'][n]
    if x is None: return None
    pairs = [(shapely.get_coordinates(shapely.centroid(g))[0], truth[(r['file'], i)]) for i, g in x['parcels'].items() if (r['file'], i) in truth]
    err = np.array([np.linalg.norm(np.subtract(a, b)) for a, b in pairs])
    return dict(city=city, sheet=r['sheet'], **{k: round(float(v), 4) for k, v in x['feats'].items()},
                parcels=len(x['parcels']), checked=len(err), within5=int((err <= 5).sum()), over30=int((err > 30).sum()))


if __name__ == '__main__':
    with get_context('fork').Pool(int(os.environ.get('PROCS', 4))) as pool:
        rows = [x for x in pool.map(row, spring['targets'](), chunksize=1) if x]
    if rows:
        w = csv.DictWriter(sys.stdout, rows[0].keys())
        if os.environ.get('HEADER'): w.writeheader()
        w.writerows(rows)
