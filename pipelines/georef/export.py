"""4 周目の結果から確信ありの筆と下の段の筆を取り出し、公開する形の Parquet にする。
次の筆は除く: 公開しない印（hold、analyze.py が付ける）の筆、地価公示の地点から 5m より離れたまとまりの筆、
自治体の地番図に同じ筆がある筆（truth.parquet）、代表点が自治体の地番図（municipal_chiban）の区画の中に入る筆。

使い方: python export.py <city_code> <出力 .parquet>（作業ディレクトリで実行する）
"""
import json
import sys
import duckdb
import numpy as np
import shapely
from georef import connect

city, out = sys.argv[1], sys.argv[2]
far = json.loads(open('metrics.jsonl').read().splitlines()[-1])['metrics']['anchors_far_blocks']
MUNICIPAL = 'municipal_chiban'  # 自治体が公開している地番図の区画（Queria の公開データセット）


def covered():
    """代表点が自治体の地番図の区画の中に入る筆の (file, fude_id)。町名や地番の書き方が違っても除けるように、位置だけで決める"""
    c = connect()
    p = c.sql("select file, fude_id, lng, lat from 'p4.parquet' where lng is not null and level in ('block', 'sheet', 'adjacent', 'estimate')").fetchnumpy()
    c.sql(f"""ATTACH 'ducklake:https://data.queria.io/{MUNICIPAL}/metadata.db' AS m
      (READ_ONLY, DATA_PATH 'https://data.queria.io/datasets/queria/{MUNICIPAL}/tables/', OVERRIDE_DATA_PATH true)""")
    # 政令市の地番図は、区ではなく市のコード（下 1 桁か 2 桁が 0）で入っている。位置で決めるので、関係のない市が混ざってもよい
    g = c.execute('select 形状 from m.ods.parcel_numbers where substr(全国地方公共団体コード, 1, 5) in ($1, $2, $3) and 形状 is not null', [city, city[:3] + '00', city[:4] + '0']).fetchnumpy()['形状']
    i, _ = shapely.STRtree(shapely.from_wkt(g, on_invalid='ignore')).query(shapely.points(np.asarray(p['lng'], float), np.asarray(p['lat'], float)), predicate='intersects')
    i = np.unique(i)
    return p['file'][i], p['fude_id'][i]


files, ids = (list(map(str, x)) for x in covered())
duckdb.execute('create temp table covered as select unnest($1) as file, unnest($2) as fude_id', [files, ids])
duckdb.sql(f"""copy (
  select '{city}' as city_code, p.file, p.fude_id, p.sheet, p.oaza, p.chome, p.chiban,
         p.level, p.margin, p.crosses_building, p.lng, p.lat, p.geometry
  from 'p4.parquet' p
  where p.level in ('block', 'sheet', 'adjacent', 'estimate') and not p.hold and not list_contains({far}, p.block)
    and not exists (from 'truth.parquet' t where t.file = p.file and t.fude_id = p.fude_id)
    and not exists (from covered c where c.file = p.file and c.fude_id = p.fude_id)
  order by p.file, p.fude_id
) to '{out}' (format parquet)""")
print(out, duckdb.sql(f"select count(*) from '{out}'").fetchall()[0][0], 'rows')
