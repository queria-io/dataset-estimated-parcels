"""収録する筆を航空写真に重ねた図を作る。目で見て、建物が筆の中に収まっているかを確かめるため。

使い方: python figure.py <city_code> <出力 .parquet（export.py が書く）> <出力ディレクトリ> [図郭の数（既定 4）]
作るもの: <city_code>.png（市区町村全体と、図郭ごとの図を 1 枚に並べる。図郭は乱数の種を固定して選ぶ）
背景は地理院タイル（全国最新写真（シームレス））、水色の線は位置合わせに使った建物、黄色の線は収録する筆
"""
import io
import math
import os
import sys

import duckdb
import matplotlib
import numpy as np
import requests
import shapely
from PIL import Image
from requests.adapters import HTTPAdapter
from shapely import wkb
from urllib3.util import Retry

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TILE = "https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg"
CREDIT = "Background: GSI Tiles (seamlessphoto)  Buildings: GSI Optimal Vector Tiles"

# 通信が途中で切れたときだけ、間をあけて取り直す
HTTP = requests.Session()
HTTP.mount("https://", HTTPAdapter(max_retries=Retry(total=5, status=0, backoff_factor=1, respect_retry_after_header=False)))


def tile_xy(lon, lat, z):
    n = 2**z
    return (lon + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n


def xy_lonlat(x, y, z):
    n = 2**z
    return x / n * 360 - 180, math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))


def photo(lon0, lat0, lon1, lat1, z):
    x0, y0 = tile_xy(lon0, lat1, z)
    x1, y1 = tile_xy(lon1, lat0, z)
    xs, ys = range(int(x0), int(x1) + 1), range(int(y0), int(y1) + 1)
    img = Image.new("RGB", (256 * len(xs), 256 * len(ys)))
    os.makedirs("tiles", exist_ok=True)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            f = f"tiles/{z}_{x}_{y}.jpg"
            if not os.path.exists(f):
                r = HTTP.get(TILE.format(z=z, x=x, y=y), timeout=30)
                with open(f, "wb") as fh:
                    fh.write(r.content if r.ok else b"")
            try:
                img.paste(Image.open(f), (256 * i, 256 * j))
            except OSError:
                pass
    left, top = xy_lonlat(xs[0], ys[0], z)
    right, bottom = xy_lonlat(xs[-1] + 1, ys[-1] + 1, z)
    return img, (left, right, bottom, top)


def outline(ax, geoms, color, lw):
    for g in geoms:
        for poly in getattr(g, "geoms", [g]):
            if poly.geom_type == "Polygon":
                a = np.asarray(poly.exterior.coords)
                ax.plot(a[:, 0], a[:, 1], color=color, lw=lw)


def draw(parcels, est, buildings, bounds, z, title):
    """図を 1 つ描いて画像で返す"""
    lon0, lat0, lon1, lat1 = bounds
    img, ext = photo(lon0, lat0, lon1, lat1, z)
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(img, extent=ext, interpolation="bilinear")
    box = shapely.box(*bounds)
    if buildings is not None:
        outline(ax, buildings[shapely.intersects(buildings, box)], "#38bdf8", 0.6)
    lw = 1.0 if buildings is not None else 0.3
    shown = shapely.intersects(parcels, box)
    outline(ax, parcels[shown & ~est], "#facc15", lw)
    outline(ax, parcels[shown & est], "#fb923c", lw)
    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    ax.set_aspect(1 / math.cos(math.radians((lat0 + lat1) / 2)))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(CREDIT, fontsize=7)
    out = io.BytesIO()
    fig.savefig(out, dpi=90, bbox_inches="tight")
    plt.close(fig)
    return Image.open(out).convert("RGB")


def tiled(images, columns=3):
    """図を左上から順に並べて 1 枚にする"""
    w, h = (max(i.size[k] for i in images) for k in (0, 1))
    sheet = Image.new("RGB", (w * min(columns, len(images)), h * -(-len(images) // columns)), "white")
    for k, i in enumerate(images):
        sheet.paste(i, (k % columns * w, k // columns * h))
    return sheet


def main():
    city, placed, outdir = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    os.makedirs(outdir, exist_ok=True)
    c = duckdb.connect()
    rows = c.sql(f"select sheet, level, geometry from '{placed}'").fetchall()
    if not rows:  # すべての筆が自治体の地番図にある市区町村など
        print("no parcels"); return
    sheets = np.array([s for s, _, _ in rows])
    est = np.array([lv == "estimate" for _, lv, _ in rows], dtype=bool)
    parcels = np.array([wkb.loads(bytes(g)) for _, _, g in rows], dtype=object)
    buildings = np.array([wkb.loads(bytes(g)) for (g,) in c.sql("select g from 'b.parquet'").fetchall()], dtype=object)
    b = shapely.total_bounds(parcels)
    images = [draw(parcels, est, None, (b[0] - 0.002, b[1] - 0.002, b[2] + 0.002, b[3] + 0.002), 15,
                   f"{city}  {len(parcels):,} parcels")]
    # 収録する筆が 30 以上ある図郭から、乱数の種を固定して選ぶ
    names, counts = np.unique(sheets, return_counts=True)
    pool = sorted(names[counts >= 30])
    pick = np.random.default_rng(0).choice(len(pool), min(n, len(pool)), replace=False)
    for i in sorted(pick):
        m = sheets == pool[i]
        g = parcels[m]
        b = shapely.total_bounds(g)
        d = 25 / 111000
        images.append(draw(g, est[m], buildings, (b[0] - d * 1.2, b[1] - d, b[2] + d * 1.2, b[3] + d), 18,
                           f"{city}  sheet {pool[i].split('#')[1]}  {len(g)} parcels"))
    tiled(images).save(f"{outdir}/{city}.png")


if __name__ == "__main__":
    main()
