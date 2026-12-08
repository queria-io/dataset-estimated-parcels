"""国土地理院の最適化ベクトルタイル（試験公開、PMTiles）から、建物の範囲（b.parquet）の道路縁を取り出して re.parquet に書く。
作業ディレクトリで実行する。出典: 国土地理院最適化ベクトルタイル（国土地理院コンテンツ利用規約）。"""
import math, gzip, time, requests, numpy as np, duckdb, shapely, pyarrow as pa, pyarrow.parquet as pq
from shapely import wkb
from shapely.geometry import shape
from pmtiles.reader import Reader
import mapbox_vector_tile as mvt

URL = "https://cyberjapandata.gsi.go.jp/xyz/optimal_bvmap-v1/optimal_bvmap-v1.pmtiles"
Z = 16
S = requests.Session(); S.headers["User-Agent"] = "queria-estimated-parcels"


def get(o, n):
    for k in range(5):
        try:
            r = S.get(URL, headers={"Range": f"bytes={o}-{o + n - 1}"}, timeout=60)
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            time.sleep(2 ** k)
    raise RuntimeError("最適化ベクトルタイルを取得できない")


w, s, e, n = shapely.total_bounds(np.array([wkb.loads(bytes(g)) for (g,) in duckdb.sql("select g from 'b.parquet'").fetchall()]))
N = 2 ** Z
tx = lambda lon: int((lon + 180) / 360 * N)
ty = lambda lat: int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * N)
rd = Reader(get); geoms, codes = [], []
for x in range(tx(w), tx(e) + 1):
    for y in range(ty(n), ty(s) + 1):
        t = rd.get(Z, x, y)
        if not t:
            continue
        t = gzip.decompress(t) if t[:2] == b"\x1f\x8b" else t
        L = mvt.decode(t, default_options={"y_coord_down": True}).get("RdEdg")
        if not L:
            continue
        ext = L["extent"]
        to_ll = lambda a: np.column_stack([(x + a[:, 0] / ext) / N * 360 - 180,
                                           np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (y + a[:, 1] / ext) / N))))])
        for f in L["features"]:
            geoms.append(shapely.to_wkb(shapely.transform(shape(f["geometry"]), to_ll)))
            codes.append(int(f["properties"].get("vt_code", 0)))
pq.write_table(pa.table({"code": codes, "g": geoms}), "re.parquet")
print("road edges", len(geoms))
