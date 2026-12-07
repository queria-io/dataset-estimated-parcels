-- 1 筆は 1 行だけ
select file, fude_id from {{ ref('parcel') }} group by all having count(*) > 1
