"""市区町村 1 つ分の材料を、作業ディレクトリ（カレントディレクトリ）に集める。

使い方: python prepare.py <city_code 5 桁>
作るもの: p.parquet（筆）、town.parquet（町字の形）、sa.parquet（小地域）、b.parquet（建物）、r.parquet（道路中心線）、
isj.parquet（位置参照情報の地番の点）、sheet.parquet・sheet_fude.parquet（図郭と筆の対応）、
anchors.json（地価公示の地番つきの地点）
"""
import sys, os, io, json, zipfile, math
import duckdb
import requests
from duckdb_extensions import import_extension
from lxml import etree
from requests.adapters import HTTPAdapter
from urllib3.util import Retry
import pyarrow as pa, pyarrow.parquet as pq
from core import norm_town

city = sys.argv[1]
EXT = ['httpfs', 'ducklake', 'spatial']
# 拡張は作業ディレクトリの中に入れる。手元にほかの入手元から入れた同じ拡張があっても影響しない
c = duckdb.connect(config={'extension_directory': '.duckdb_extensions'})
for e in EXT: import_extension(e, con=c); c.load_extension(e)
c.sql("SET geometry_always_xy = true")
for alias, ds in [('g', 'geospatial'), ('gsi', 'gsi'), ('n', 'nlftp'), ('e', 'e_stat'), ('rl', 'reinfolib'),
                  ('j', 'japan_address_code'), ('a', 'address_br')]:
    # データファイルは tables/ にある。メタデータの data_path が古い場所を指すことがあるので、渡して上書きする
    c.sql(f"""ATTACH 'ducklake:https://data.queria.io/{ds}/metadata.db' AS {alias}
      (READ_ONLY, DATA_PATH 'https://data.queria.io/datasets/queria/{ds}/tables/', OVERRIDE_DATA_PATH true)""")

# 通信が途中で切れたときと、サーバーが混み合っているとき（502・503・504）は、間をあけて取り直す
HTTP = requests.Session()
HTTP.mount('https://', HTTPAdapter(max_retries=Retry(
    total=5, status_forcelist=(502, 503, 504), backoff_factor=2, respect_retry_after_header=False)))

def download(url):
    r = HTTP.get(url, timeout=120)
    r.raise_for_status()
    return r.content

def done(f): return os.path.exists(f) and os.path.getsize(f) > 0

if not done('p.parquet'):
    c.sql(f"""copy (select city_code, file, parcel_id as fude_id, larger_section_town as oaza, chome, small_administrative_unit as koaza,
        land_number as chiban, coordinate_system as crs, st_aswkb(geometry) g, st_aswkb(local_geometry) lg
      from g.cadastral_maps.parcels where city_code = '{city}') to 'p.parquet'""")
pref = city[:2]
if not done('town.parquet'):
    c.sql(f"""copy (select t.oaza_cho::varchar oaza, t.chome::varchar chome, t.koaza::varchar koaza, s.shape_method::varchar shape_method,
        st_aswkb(s.geometry) g
      from j.address.town_shapes s
      join (select distinct local_government_code, street_address_id,
          larger_section_town as oaza_cho, chome, small_administrative_unit as koaza
          from a.addresses.towns) t using (local_government_code, street_address_id)
      where substr(s.local_government_code, 1, 5) = '{city}') to 'town.parquet'""")
if not done('sa.parquet'):
    c.sql(f"copy (select key_code, city_code, area_name, st_aswkb(geometry) g from e.boundary.small_area_boundaries where prefecture_code = '{pref}') to 'sa.parquet'")
# 計算する範囲。小地域が今の市区町村コードで引けないとき（区の再編など）は、町字の形の範囲を使う
bounds = lambda src: c.sql(f"select min(st_xmin(st_geomfromwkb(g))), min(st_ymin(st_geomfromwkb(g))), max(st_xmax(st_geomfromwkb(g))), max(st_ymax(st_geomfromwkb(g))) from {src}").fetchall()[0]
x0, y0, x1, y1 = next((b for b in map(bounds, [f"'sa.parquet' where key_code like '{city}%'", "'town.parquet'"]) if b[0] is not None), (None,) * 4)
if x0 is None: sys.exit(f'{city}: 小地域も町字の形も無いので、計算する範囲が決まらない')
x0, y0, x1, y1 = x0 - 0.02, y0 - 0.02, x1 + 0.02, y1 + 0.02  # 市境の外 2km ほども含める
# 国土地理院の建物と道路は、ズームレベル 16 のタイルごとに切ってある。範囲にかかるタイルの行を取る
N = 2 ** 16
tx = lambda lon: int((lon + 180) / 360 * N)
ty = lambda lat: int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * N)
tiles = f"tile_x between {tx(x0)} and {tx(x1)} and tile_y between {ty(y1)} and {ty(y0)}"
if not done('b.parquet'):
    c.sql(f"copy (select st_aswkb(geometry) g from gsi.base_map.building where {tiles}) to 'b.parquet'")
if not done('r.parquet'):
    # 高架の道路と高速道路は、下の筆のすき間に重ならないので使わない
    c.sql(f"""copy (select st_aswkb(geometry) g from gsi.base_map.road
      where {tiles} and coalesce(level, 0) = 0 and road_class <> '高速自動車国道等') to 'r.parquet'""")
# 位置参照情報の地番（親番）の点。図郭ごとの初めの位置に使う（core.isj_init）
if not done('isj.parquet'):
    c.sql(f"""copy (select larger_section_town_and_chome as oaza_chome_name, small_administrative_unit as koaza, block_number,
        longitude as lng, latitude as lat from n.location_reference.blocks
      where substr(local_government_code, 1, 5) = '{city}' and not is_residential_address and is_representative) to 'isj.parquet'""")

# 登記が町の名前を大字と字に分けて持つ市区町村（京都市の「太秦」と「一ノ井町」）では、つないだ名前が町字の形・小地域・地番の点の名前になる。
# 大字だけではどれにも当たらず、つなぐと当たる筆だけ、つないだ名前を大字に入れて字を空にする。1 度書き換えたあとは何も変わらない
known = {norm_town(o, ch) for o, ch in c.sql("""select distinct oaza, chome from 'town.parquet' where shape_method <> 'parent_oaza'""").fetchall()}
known |= {norm_town(n, '') for (n,) in c.sql(f"""select distinct area_name from 'sa.parquet' where key_code like '{city}%'
  union select distinct oaza_chome_name from 'isj.parquet'""").fetchall()}
joined = [(o, k) for o, k in c.sql("select distinct oaza, koaza from 'p.parquet' where coalesce(chome, '') = '' and oaza <> '' and koaza <> ''").fetchall()
          if norm_town(o, '') not in known and norm_town(o + k, '') in known]
if joined:
    c.sql("create temp table joined(oaza varchar, koaza varchar)")
    c.executemany("insert into joined values (?, ?)", joined)
    c.sql("""copy (select p.* replace (if(j.oaza is null, p.oaza, p.oaza || p.koaza) as oaza, if(j.oaza is null, p.koaza, null) as koaza)
      from 'p.parquet' p left join joined j on p.oaza = j.oaza and p.koaza = j.koaza and coalesce(p.chome, '') = '') to 'p.joined.parquet'""")
    os.replace('p.joined.parquet', 'p.parquet')
print('joined town names', len(joined))

# 図郭: 元の XML の「図郭／筆参照」から取る（cadastral_maps.parcels には無い）
NS = '{http://www.moj.go.jp/MINJI/tizuxml}'
Z = '{http://www.moj.go.jp/MINJI/tizuzumen}'
def sheets_from_xml(name, data, rows, sh):
    r = etree.fromstring(data)
    for i, z in enumerate(r.iterfind(f'{NS}図郭')):
        corners = {k: (float(z.find(f'{NS}{k}/{Z}Y').text), float(z.find(f'{NS}{k}/{Z}X').text))
                   for k in ['左下座標', '左上座標', '右下座標', '右上座標']} if z.find(f'{NS}左下座標') is not None else {}
        sid = f"{name}#{z.findtext(f'{NS}地図番号')}#{i}"
        sh.append(dict(file=name, sheet=sid, no=z.findtext(f'{NS}地図番号'), scale=z.findtext(f'{NS}縮尺分母'),
                       kind=z.findtext(f'{NS}地図種類'), cls=z.findtext(f'{NS}地図分類'),
                       orient_unknown=z.findtext(f'{NS}方位不明フラグ'), corners=str(corners)))
        for ref in z.iterfind(f'{NS}筆参照'):
            rows.append(dict(file=name, fude_id=ref.get('idref'), sheet=sid))
if not done('sheet_fude.parquet'):
    local = {f for (f,) in c.sql("select distinct file from 'p.parquet' where crs = '任意座標系'").fetchall()}
    rows, sh = [], []
    for (url,) in c.sql(f"select source_url from g.cadastral_maps.source_files where city_code = '{city}'").fetchall():
        outer = zipfile.ZipFile(io.BytesIO(download(url)))
        for n in outer.namelist():
            blobs = [(n, outer.read(n))]
            if n.endswith('.zip'):
                inner = zipfile.ZipFile(io.BytesIO(blobs[0][1]))
                blobs = [(m, inner.read(m)) for m in inner.namelist() if m.endswith('.xml')]
            for m, data in blobs:
                name = os.path.basename(m)
                if name.endswith('.xml') and name in local:
                    sheets_from_xml(name, data, rows, sh)
    pq.write_table(pa.Table.from_pylist(rows), 'sheet_fude.parquet')
    pq.write_table(pa.Table.from_pylist(sh), 'sheet.parquet')

# 地価公示・地価調査の標準地。所在は地番で書かれ、経緯度が公表されている。2002 年以前の座標はずれがあるので使わない
if not done('anchors.json'):
    rows = c.sql(f"""select city_code, location, city_and_county, prefecture, arg_max(longitude, year), arg_max(latitude, year)
      from rl.real_estate.land_prices where city_code = '{city}' and year >= 2003 group by all""").fetchall()
    out = []
    for cc, loc, mun, prefn, lng, lat in rows:
        for pre in (prefn or '', mun or ''):
            if pre and loc.startswith(pre): loc = loc[len(pre):]
        out.append([cc, loc, lng, lat])
    json.dump(out, open('anchors.json', 'w'), ensure_ascii=False)

for f in ['p.parquet', 'b.parquet', 'r.parquet', 'isj.parquet', 'sheet.parquet']:
    print(f, c.sql(f"select count(*) from '{f}'").fetchall()[0][0])
print('local parcels', c.sql("select count(*) from 'p.parquet' where crs = '任意座標系'").fetchall()[0][0])
print('anchors', len(json.load(open('anchors.json'))))
