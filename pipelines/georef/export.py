"""4 周目の結果から確信ありの筆と下の段の筆を取り出し、公開する形の Parquet にする。
別のまとまりの確信ありの筆と重なった筆と、地価公示の地点から 5m より離れたまとまりの筆は除く。

使い方: python export.py <city_code> <出力 .parquet>（作業ディレクトリで実行する）
"""
import json
import sys
import duckdb

city, out = sys.argv[1], sys.argv[2]
far = json.loads(open('metrics.jsonl').read().splitlines()[-1])['metrics']['anchors_far_blocks']
duckdb.sql(f"""copy (
  select '{city}' as city_code, p.file, p.fude_id, p.sheet, p.oaza, p.chome, p.chiban,
         p.level, p.margin, p.lng, p.lat, p.geometry
  from 'p4.parquet' p
  where p.level in ('block', 'sheet', 'adjacent', 'estimate') and not p.overlap and not list_contains({far}, p.block)
  order by p.file, p.fude_id
) to '{out}' (format parquet)""")
print(out, duckdb.sql(f"select count(*) from '{out}'").fetchall()[0][0], 'rows')
