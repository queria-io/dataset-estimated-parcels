{# mappable_parcels は筆の表から数える #}

with mappable as (
    select city_code, count(*) as parcels
    from {{ ref('stg_parcel') }}
    where level in ('sheet', 'block') and crosses_building is not true
    group by city_code
)

select
    city.city_code,
    city.city_and_county,
    city.method_version,
    city.local_parcels,
    city.confident_parcels,
    city.estimate_parcels,
    coalesce(mappable.parcels, 0) as mappable_parcels,
    city.share,
    city.overlap,
    city.anchors_hit_before_seed,
    city.anchors_5m_before_seed,
    city.anchors_hit,
    city.anchors_5m
from {{ ref('stg_city') }} as city
left join mappable on mappable.city_code = city.city_code
order by city.city_code
