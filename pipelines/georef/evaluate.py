"""合わせた結果を、同じ数字で比べられる指標にまとめる。

使い方: python evaluate.py <city_code> <placed.parquet>（analyze.py の出力。同じ名前の .chk.pkl も読む）
出力: 1 行の JSON
  local_parcels   任意座標系の筆の数（分母）
  confident       確信ありの筆の数（level が block・sheet・adjacent）。removed の筆は数えない
  removed         確信ありのうち公開しない筆の数（analyze.py が hold を付けた筆と、地価公示の地点から 5m より離れたまとまりの筆）
  estimate        下の段の筆の数（level が estimate）
  share           confident / local_parcels
  overlap         確信ありの筆のうち、別の図郭・街区の確信ありの筆と面積の 20% 以上重なる割合
  anchors_hit     確信ありの筆に当たった地価公示の地点の数
  anchors_5m      そのうち筆から 5m 以内の数（筆の中なら 0m）
  anchors_far     5m より離れた地点（地番と距離）
  anchors_far_blocks  その地点が当たった筆のまとまり（p4.parquet の block）。export.py がこのまとまりを除く
  estimate_anchors_hit / estimate_anchors_5m  下の段の筆に当たった地点の数と、そのうち 5m 以内の数
"""
import sys, re, json, pickle, duckdb, numpy as np
from duckdb_extensions import import_extension
city, placed = sys.argv[1], sys.argv[2]
c = duckdb.connect(config={'extension_directory': '.duckdb_extensions'}); import_extension('spatial', con=c); c.load_extension('spatial'); c.sql('SET geometry_always_xy=true')
K = '〇一二三四五六七八九'
z2h = lambda s: s.translate(str.maketrans('０１２３４５６７８９', '0123456789'))
rows = []
for cc, loc, lng, lat in json.load(open('anchors.json')):
    m = re.match(r'(.+?)([０-９]+|[一二三四五六七八九])丁目([０-９]+)番([０-９]+)', loc) or re.match(r'(.+?)()([０-９]+)番([０-９]+)', loc)
    if not m: continue
    o, ch, b, g = m.groups()
    ch = str(K.index(ch)) if ch and ch in K else z2h(ch)
    rows.append((re.sub(r'^大字', '', o).replace('ヶ', 'ケ'), ch, f'{int(z2h(b))}-{int(z2h(g))}', lng, lat))
c.execute("create table a(oaza varchar, ch varchar, chiban varchar, lng double, lat double)")
if rows: c.executemany("insert into a values (?,?,?,?,?)", sorted(set(rows)))
hits = c.sql(f"""with p as (select *, regexp_replace(replace(coalesce(oaza,''),'ヶ','ケ'),'^大字','') o2,
    regexp_replace(translate(coalesce(chome,''),'０１２３４５６７８９','0123456789'),'丁目','') c2 from '{placed}' where geometry is not null)
  select p.level = 'estimate', p.block, a.oaza || a.ch || '-' || a.chiban, ST_Distance(ST_Transform(ST_Point(a.lng,a.lat),'EPSG:4326','EPSG:6677'),
    ST_Transform(ST_GeomFromWKB(p.geometry),'EPSG:4326','EPSG:6677')) d
  from a join p on p.o2=a.oaza and p.c2=a.ch and p.chiban=a.chiban""").fetchall()
total = c.sql(f"select count(*) from 'p.parquet' where city_code='{city}' and lg is not null").fetchall()[0][0]
est = c.sql(f"select count(*) from '{placed}' where level = 'estimate'").fetchall()[0][0]
far = sorted({h[1] for h in hits if not h[0] and h[3] > 5})
allc, conf = c.sql(f"select count(*), count(*) filter (not hold and not list_contains({far}, block)) from '{placed}' where level in ('block','sheet','adjacent')").fetchall()[0]
hits, ehits = [h[2:] for h in hits if not h[0]], [h[2:] for h in hits if h[0]]
bad = pickle.load(open(placed + '.chk.pkl', 'rb'))['bad']
print(json.dumps(dict(city=city, local_parcels=total, confident=conf, removed=allc - conf, estimate=est, share=round(conf / max(total, 1), 4),
    overlap=round(float(np.mean(bad)) if len(bad) else 0.0, 4), anchors_hit=len(hits),
    anchors_5m=sum(d <= 5 for _, d in hits), anchors_far=[[k, round(d, 1)] for k, d in hits if d > 5], anchors_far_blocks=far,
    estimate_anchors_hit=len(ehits), estimate_anchors_5m=sum(d <= 5 for _, d in ehits)), ensure_ascii=False))
