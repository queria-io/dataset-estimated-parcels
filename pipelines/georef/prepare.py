"""市区町村 1 つ分の材料を、作業ディレクトリ（カレントディレクトリ）に集める。

使い方: python prepare.py <city_code 5 桁>
作るもの: p.parquet（筆）、sa.parquet（小地域）、b.parquet（建物）、r.parquet（道路）、re.parquet（道路縁）、
sheet.parquet・sheet_fude.parquet（図郭と筆の対応）、anchors.json（地価公示の地番つきの地点）
"""
import sys, os, io, json, zipfile, urllib.request, math
import duckdb
from duckdb_extensions import import_extension
from lxml import etree
import pyarrow as pa, pyarrow.parquet as pq

city = sys.argv[1]
EXT = ['httpfs', 'ducklake', 'spatial']
# 拡張は作業ディレクトリの中に入れる。手元にほかの入手元から入れた同じ拡張があっても影響しない
c = duckdb.connect(config={'extension_directory': '.duckdb_extensions'})
for e in EXT: import_extension(e, con=c); c.load_extension(e)
c.sql("SET geometry_always_xy = true")
for alias, ds in [('g', 'geospatial'), ('o', 'overturemaps'), ('e', 'e_stat'), ('rl', 'reinfolib'), ('gsi', 'gsi')]:
    c.sql(f"ATTACH 'ducklake:https://data.queria.io/{ds}/metadata.db' AS {alias} (READ_ONLY)")

def done(f): return os.path.exists(f) and os.path.getsize(f) > 0

if not done('p.parquet'):
    c.sql(f"""copy (select * exclude(geometry, local_geometry), st_aswkb(geometry) g, st_aswkb(local_geometry) lg
      from g.chizu.parcel where city_code = '{city}') to 'p.parquet'""")
pref = city[:2]
if not done('sa.parquet'):
    c.sql(f"copy (select key_code, city_code, area_name, st_aswkb(geometry) g from e.boundary.small_area where prefecture_code = '{pref}') to 'sa.parquet'")
x0, y0, x1, y1 = c.sql(f"select min(st_xmin(st_geomfromwkb(g))), min(st_ymin(st_geomfromwkb(g))), max(st_xmax(st_geomfromwkb(g))), max(st_ymax(st_geomfromwkb(g))) from 'sa.parquet' where key_code like '{city}%'").fetchall()[0]
x0, y0, x1, y1 = x0 - 0.02, y0 - 0.02, x1 + 0.02, y1 + 0.02  # 市境の外 2km ほども含める
mesh1 = sorted({int(lat * 1.5) * 100 + int(lon - 100) for lat in (y0, y1, (y0 + y1) / 2) for lon in (x0, x1, (x0 + x1) / 2)})
ms = ','.join(map(str, mesh1))
if not done('b.parquet'):
    c.sql(f"""copy (select building_id, source_dataset, local_government_code lg, st_aswkb(geometry) g from o.buildings.building
      where mesh1 in ({ms}) and longitude between {x0} and {x1} and latitude between {y0} and {y1}) to 'b.parquet'""")
if not done('r.parquet'):
    c.sql(f"""copy (select edge_id, class, is_bridge, is_tunnel, st_aswkb(geometry) g from o.transportation.road_edge
      where mesh1 in ({ms}) and st_xmin(geometry) between {x0} and {x1} and st_ymin(geometry) between {y0} and {y1}) to 'r.parquet'""")
if not done('re.parquet'):
    # 道路縁はズームレベル 16 のタイルごとに切ってある。範囲にかかるタイルの行を取る
    N = 2 ** 16
    tx = lambda lon: int((lon + 180) / 360 * N)
    ty = lambda lat: int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * N)
    c.sql(f"""copy (select code, st_aswkb(geometry) g from gsi.base_map.road_edge
      where tile_x between {tx(x0)} and {tx(x1)} and tile_y between {ty(y1)} and {ty(y0)}) to 're.parquet'""")

# 図郭: 元の XML の「図郭／筆参照」から取る（chizu.parcel には無い）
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
    for (url,) in c.sql(f"select url from g.chizu.source_file where city_code = '{city}'").fetchall():
        outer = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url).read()))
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
    rows = c.sql(f"""select city_code, location, municipality_name, prefecture_name, arg_max(longitude, year), arg_max(latitude, year)
      from rl.main.mart_land_prices where city_code = '{city}' and year >= 2003 group by all""").fetchall()
    out = []
    for cc, loc, mun, prefn, lng, lat in rows:
        for pre in (prefn or '', mun or ''):
            if pre and loc.startswith(pre): loc = loc[len(pre):]
        out.append([cc, loc, lng, lat])
    json.dump(out, open('anchors.json', 'w'), ensure_ascii=False)

for f in ['p.parquet', 'b.parquet', 'r.parquet', 're.parquet', 'sheet.parquet']:
    print(f, c.sql(f"select count(*) from '{f}'").fetchall()[0][0])
print('local parcels', c.sql("select count(*) from 'p.parquet' where crs = '任意座標系'").fetchall()[0][0])
print('anchors', len(json.load(open('anchors.json'))))
