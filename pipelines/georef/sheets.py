"""図郭の一覧（sheet.parquet）と、筆がどの図郭にあるか（sheet_fude.parquet）を用意する。

どちらも、登記所備付地図の元の ZIP に入っている XML の「図郭／筆参照」から作る（cadastral_maps.parcels には無い）。
ZIP は大きいので、市区町村ごとに 1 回だけ取得し、作った表を GitHub のリリース georef-sheets に置いて使い回す。
表の名前には、cadastral_maps.source_files に記録した ZIP の sha256 から作る短い値を入れる。ZIP が更新されると名前が変わり、作り直す。

使い方: python sheets.py <city_code 5 桁>... --out <dir>
リリースに無い市区町村の表を <dir> に作り、{"ready": [使える市区町村], "failed": {市区町村: 理由}} を出力する
"""
import argparse, hashlib, io, json, os, sys, zipfile
import duckdb
import pyarrow as pa, pyarrow.parquet as pq
import requests
from duckdb_extensions import import_extension
from lxml import etree
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

RELEASE = 'https://github.com/queria-io/dataset-estimated-parcels/releases/download/georef-sheets'
TABLES = ['sheet.parquet', 'sheet_fude.parquet']
NS = '{http://www.moj.go.jp/MINJI/tizuxml}'
Z = '{http://www.moj.go.jp/MINJI/tizuzumen}'

# 通信が途中で切れたときと、サーバーが混み合っているとき（502・503・504）は、間をあけて取り直す
HTTP = requests.Session()
HTTP.mount('https://', HTTPAdapter(max_retries=Retry(
    total=5, status_forcelist=(502, 503, 504), backoff_factor=2, respect_retry_after_header=False)))


def sources(c, city):
    return c.sql(f"select source_url, sha256 from g.cadastral_maps.source_files where city_code = '{city}' order by sha256").fetchall()


def names(city, src):
    key = hashlib.sha256(''.join(s for _, s in src).encode()).hexdigest()[:12]
    return [f'{city}-{key}.{t}' for t in TABLES]


def download(url, sha256):
    """ZIP を取得する。配布元は停止中も 200 でお知らせのページを返すので、記録した sha256 と同じことを確かめる"""
    r = HTTP.get(url, timeout=120)
    r.raise_for_status()
    if hashlib.sha256(r.content).hexdigest() != sha256:
        raise ValueError(f'{url}: 記録した sha256 と違う（配布元の停止中か、ファイルが更新された）')
    return r.content


def xmls(data):
    """ZIP の中の XML を (名前, 中身) で返す。ZIP の中の ZIP も開く"""
    with zipfile.ZipFile(io.BytesIO(data)) as f:
        for n in f.namelist():
            if n.endswith('.zip'):
                yield from xmls(f.read(n))
            elif n.endswith('.xml'):
                yield os.path.basename(n), f.read(n)


def parse(name, data):
    """1 つの XML の図郭と、図郭ごとの筆"""
    def sheet(i, z):
        corners = {k: (float(z.find(f'{NS}{k}/{Z}Y').text), float(z.find(f'{NS}{k}/{Z}X').text))
                   for k in ['左下座標', '左上座標', '右下座標', '右上座標']} if z.find(f'{NS}左下座標') is not None else {}
        no = z.findtext(f'{NS}地図番号')
        return dict(file=name, sheet=f'{name}#{no}#{i}', no=no, scale=z.findtext(f'{NS}縮尺分母'),
                    kind=z.findtext(f'{NS}地図種類'), cls=z.findtext(f'{NS}地図分類'),
                    orient_unknown=z.findtext(f'{NS}方位不明フラグ'), corners=str(corners))
    found = [(sheet(i, z), z) for i, z in enumerate(etree.fromstring(data).iterfind(f'{NS}図郭'))]
    return ([s for s, _ in found],
            [dict(file=name, fude_id=ref.get('idref'), sheet=s['sheet']) for s, z in found for ref in z.iterfind(f'{NS}筆参照')])


def build(c, city, src, paths):
    local = {f for (f,) in c.sql(f"""select distinct file from g.cadastral_maps.parcels
      where city_code = '{city}' and coordinate_system = '任意座標系'""").fetchall()}
    parsed = [parse(name, data) for url, sha in src for name, data in xmls(download(url, sha)) if name in local]
    for k, path in enumerate(paths):
        pq.write_table(pa.Table.from_pylist([row for p in parsed for row in p[k]]), path)


def fetch(name, path):
    """リリースから取得する。無ければ False"""
    r = HTTP.get(f'{RELEASE}/{name}', timeout=120)
    if r.status_code == 404:
        return False
    r.raise_for_status()
    with open(path, 'wb') as f:
        f.write(r.content)
    return True


def ensure(c, city):
    """カレントディレクトリに 2 つの表を置く。リリースに無ければ ZIP から作る"""
    src = sources(c, city)
    if not all([fetch(n, t) for n, t in zip(names(city, src), TABLES)]):
        build(c, city, src, TABLES)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('cities', nargs='*')
    a.add_argument('--out', required=True)
    a = a.parse_args()
    os.makedirs(a.out, exist_ok=True)
    c = duckdb.connect(config={'extension_directory': '.duckdb_extensions'})
    for e in ('httpfs', 'ducklake'):
        import_extension(e, con=c); c.load_extension(e)
    c.sql("""ATTACH 'ducklake:https://data.queria.io/geospatial/metadata.db' AS g
      (READ_ONLY, DATA_PATH 'https://data.queria.io/datasets/queria/geospatial/tables/', OVERRIDE_DATA_PATH true)""")

    def prepare(city):
        try:
            src = sources(c, city)
            if not src:
                return 'source_files に無い'
            ns = names(city, src)
            if not all(HTTP.head(f'{RELEASE}/{n}', timeout=60).ok for n in ns):
                build(c, city, src, [os.path.join(a.out, n) for n in ns])
        except (requests.RequestException, ValueError, zipfile.BadZipFile) as e:
            return str(e)[:300]

    result = {city: prepare(city) for city in a.cities}
    print(json.dumps(dict(ready=[k for k, e in result.items() if not e], failed={k: e for k, e in result.items() if e}), ensure_ascii=False))


if __name__ == '__main__':
    sys.exit(main())
