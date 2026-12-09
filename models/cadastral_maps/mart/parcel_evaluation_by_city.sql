select * from {{ ref('stg_city') }}
order by city_code
