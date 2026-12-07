"""図面ごとに、縮尺も含めた置き方（coarse2）を求めて coarse2.pkl に書く。pass4 が使う。

使い方: python coarse2_run.py <city_code>
"""
import sys, pickle, numpy as np, duckdb
from shapely import wkb
from core import *
from coarse2 import coarse2
city = sys.argv[1]
c = duckdb.connect()
towns = {}
for name, g in c.sql(f"select area_name, g from 'sa.parquet' where key_code like '{city}%' and area_name is not null").fetchall():
    towns.setdefault(name.replace('ヶ', 'ケ'), proj(wkb.loads(bytes(g))))
P = {}
for (f,) in c.sql(f"select distinct file from 'p.parquet' where city_code='{city}' and lg is not null order by 1").fetchall():
    m = load_map(c, f)
    pold = coarse(m, towns)[0]
    if pold is None: continue
    pn, v = coarse2(m, towns, pold)
    if pn is None: continue
    P[f] = (pn, pold)
    print(f, 'scale %.3f theta %.1f in-own-town %.2f' % (pn[0], np.rad2deg(pn[1]), v), flush=True)
pickle.dump(P, open('coarse2.pkl', 'wb'))
