{# 市区町村ごとの評価の数字 (data/city.json、pipelines/download.py が書く) #}

select * from read_json('data/city.json')
