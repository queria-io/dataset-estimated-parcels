"""4 周目の結果から確信ありの筆と下の段の筆を取り出し、公開する形の Parquet にする。

使い方: python export.py <city_code> <出力 .parquet>（作業ディレクトリで実行する）
"""
import sys
import duckdb

city, out = sys.argv[1], sys.argv[2]
duckdb.sql(f"""copy (
  select '{city}' as city_code, p.file, p.fude_id, p.sheet, p.oaza, p.chome, p.chiban,
         p.level, p.margin, p.lng, p.lat, p.geometry
  from 'p4.parquet' p
  where p.level in ('block', 'sheet', 'estimate')
  order by p.file, p.fude_id
) to '{out}' (format parquet)""")
print(out, duckdb.sql(f"select count(*) from '{out}'").fetchall()[0][0], 'rows')
