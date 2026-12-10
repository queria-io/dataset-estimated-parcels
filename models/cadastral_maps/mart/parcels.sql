select * from {{ ref('stg_parcel') }}
order by city_code, file, parcel_id
