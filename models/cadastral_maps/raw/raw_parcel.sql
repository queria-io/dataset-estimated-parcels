{# 市区町村ごとの計算結果 (data/parcel/*.parquet、pipelines/download.py が取る)。
   crosses_building は方法のバージョン 8 からの列で、それより前の結果には無い #}

select null::boolean as crosses_building where false
union all by name
select * from read_parquet('data/parcel/*.parquet', union_by_name = true)
