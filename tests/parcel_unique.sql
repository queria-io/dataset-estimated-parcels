-- 1 筆は 1 行だけ
select file, parcel_id from {{ ref('parcels') }} group by all having count(*) > 1
