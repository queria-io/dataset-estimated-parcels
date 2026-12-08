{# 市区町村ごとの計算結果 (data/parcel/*.parquet、pipelines/download.py が取る) #}

select
    city_code,
    file,
    fude_id,
    sheet,
    oaza,
    chome,
    chiban,
    level,
    round(margin, 4) as margin,
    lng,
    lat,
    st_geomfromwkb(geometry) as geometry
from read_parquet('data/parcel/*.parquet')
order by city_code, file, fude_id
