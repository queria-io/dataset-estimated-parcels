{# 市区町村ごとの評価の数字 (data/city.json、pipelines/download.py が書く) #}

select
    city_code,
    city_name as city_and_county,
    method_version,
    p4.local_parcels::bigint as local_parcels,
    p4.confident::bigint as confident_parcels,
    p4.estimate::bigint as estimate_parcels,
    p4.share::double as share,
    p4.overlap::double as overlap,
    p2.anchors_hit::integer as anchors_hit_before_seed,
    p2.anchors_5m::integer as anchors_5m_before_seed,
    p4.anchors_hit::integer as anchors_hit,
    p4.anchors_5m::integer as anchors_5m
from {{ ref('raw_city') }}
