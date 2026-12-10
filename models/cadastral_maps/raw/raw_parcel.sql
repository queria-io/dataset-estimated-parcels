{# 市区町村ごとの計算結果 (data/parcel/*.parquet、pipelines/download.py が取る) #}

select * from read_parquet('data/parcel/*.parquet')
