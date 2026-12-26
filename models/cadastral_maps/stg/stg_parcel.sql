{# 市区町村ごとの計算結果 (data/parcel/*.parquet、pipelines/download.py が取る) #}

select
    city_code,
    file,
    fude_id as parcel_id,
    sheet,
    oaza as larger_section_town,
    chome,
    chiban as land_number,
    level,
    round(margin, 4) as margin,
    crosses_building,
    lng as longitude,
    lat as latitude,
    st_geomfromwkb(geometry) as geometry
from {{ ref('raw_parcel') }}
