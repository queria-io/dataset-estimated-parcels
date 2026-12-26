{# 市区町村ごとの評価の数字 (data/city.json、pipelines/download.py が書く)。mappable_parcels だけは筆の表から数える #}

with mappable as (
    select city_code, count(*) as parcels
    from {{ ref('stg_parcel') }}
    where level in ('sheet', 'block') and crosses_building is not true
    group by city_code
)

select
    city_code,
    city_name as city_and_county,
    method_version,
    p4.local_parcels::bigint as local_parcels,
    p4.confident::bigint as confident_parcels,
    p4.estimate::bigint as estimate_parcels,
    coalesce(mappable.parcels, 0) as mappable_parcels,
    p4.share::double as share,
    p4.overlap::double as overlap,
    p2.anchors_hit::integer as anchors_hit_before_seed,
    p2.anchors_5m::integer as anchors_5m_before_seed,
    p4.anchors_hit::integer as anchors_hit,
    p4.anchors_5m::integer as anchors_5m
from {{ ref('raw_city') }}
left join mappable using (city_code)
