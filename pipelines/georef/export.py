"""4 周目の結果から確信ありの筆と下の段の筆を取り出し、公開する形の Parquet にする。
次の筆は除く: 公開しない印（hold、analyze.py と fit.py が付ける）の筆、地価公示の地点から 5m より離れたまとまりの筆、
自治体の地番図に同じ筆がある筆（truth.parquet）。

使い方: python export.py <city_code> <出力 .parquet>（作業ディレクトリで実行する）
"""
import json
import sys
import duckdb

city, out = sys.argv[1], sys.argv[2]
far = json.loads(open('metrics.jsonl').read().splitlines()[-1])['metrics']['anchors_far_blocks']
duckdb.sql(f"""copy (
  select '{city}' as city_code, p.file, p.fude_id, p.sheet, p.oaza, p.chome, p.chiban,
         p.level, p.margin, p.crosses_building, p.lng, p.lat, p.geometry
  from 'p4.parquet' p
  where p.level in ('block', 'sheet', 'adjacent', 'estimate') and not p.hold and not list_contains({far}, p.block)
    and not exists (from 'truth.parquet' t where t.file = p.file and t.fude_id = p.fude_id)
  order by p.file, p.fude_id
) to '{out}' (format parquet)""")
print(out, duckdb.sql(f"select count(*) from '{out}'").fetchall()[0][0], 'rows')
