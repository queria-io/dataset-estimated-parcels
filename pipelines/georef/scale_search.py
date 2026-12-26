"""町字の面積から大きさを直した図面（scale.py）の倍率を、建物と道路に合わせて細かく決める。

使い方: python scale_search.py <city_code> <出力 .pkl> <並列数>
面積から求めた倍率は 2 割ほどずれる。図面ごとに筆の多い図郭を SHEETS 枚選び、面積から求めた倍率の 0.75〜1.33 倍を
STEPS に分けて 1 周目と同じ合わせ方をする。1 位と次点の差の合計がいちばん大きい倍率を採り、そのとき合った縮尺を図面の倍率にして p.parquet の筆の形を直す。
"""
import pickle, sys
from multiprocessing import Pool
import numpy as np, duckdb, shapely
from shapely import wkb
from core import *
from align2 import SheetField, road_points
import align4, scale

SHEETS = 3
STEPS = 1.12 ** np.arange(-2, 3)  # 1 周目と同じ ±6% の探索が、すき間なく並ぶ間隔
city, out, procs = sys.argv[1], sys.argv[2], int(sys.argv[3])
c = duckdb.connect()
B = np.array([proj(wkb.loads(bytes(g))) for (g,) in c.sql("select g from 'b.parquet'").fetchall()], dtype=object)
RXY = road_points([proj(wkb.loads(bytes(g))) for (g,) in c.sql("select g from 'r.parquet'").fetchall()])
BXY, BOWN = building_samples(B)


def resized(p0, cu, k):
    """初めの置き方 p0 を、k 倍にした図面の置き方にする。図郭の中心の位置は変えない"""
    return np.array([*p0[:2], *(apply(p0, cu[None])[0] - apply((*p0[:2], 0, 0), k * cu[None])[0])])


def fit(job):
    """図郭 1 枚を k 倍にして合わせ、(図面, k, 次点との差, 合った縮尺) を返す。まわりに建物・道路が足りなければ差は 0"""
    file, geoms, pts, p0s, k = job
    geoms = shapely.transform(geoms, lambda a: a * k)
    dom = shapely.convex_hull(shapely.union_all(geoms)).buffer(5)
    uv = shapely.get_coordinates(shapely.centroid(geoms))
    F, cands = SheetField(geoms, dom), []
    for p0 in (resized(p, uv.mean(0) / k, k) for p in p0s):
        reg = shapely.Polygon(apply(p0, np.asarray(dom.exterior.coords))).buffer(180)
        rs, bs = (shapely.contains_xy(reg, a[:, 0], a[:, 1]) for a in (RXY, BXY))
        if bs.sum() < 50 or rs.sum() < 30:
            continue
        bm = np.isin(BOWN, np.unique(BOWN[bs])); _, own = np.unique(BOWN[bm], return_inverse=True)
        cands += align4.align_sheet(F, dom, RXY[rs], BXY[bm], own, p0, uv)
    r = align4.choose(cands, uv, (pts[0] * k, pts[1])) if cands else dict(margin=0.0, p=[SHEET_SCALE])
    return file, k, max(r["margin"], 0.0), float(r["p"][0])


def best(rows):
    """1 つの図面の結果から、面積から求めた倍率に掛ける値を決める。差のついた図郭が無ければ 1"""
    total = {k: sum(m for _, x, m, _ in rows if x == k) for k in STEPS}
    k = max(total, key=total.get)
    return k * sum(m * s for _, x, m, s in rows if x == k) / total[k] / SHEET_SCALE if total[k] > 0 else 1.0


if __name__ == "__main__":
    now = {f: v for f, v in scale.factors(c).items() if v != 1}
    sheets = {}
    for j in sheet_jobs(c, city, load_towns(c, city), set(now)) if now else []:
        if j["p0s"]:
            sheets.setdefault(j["file"], []).append(j)
    jobs = [(f, j["geoms"], j["pts"], j["p0s"], k) for f, js in sheets.items()
            for j in sorted(js, key=lambda j: -len(j["ids"]))[:SHEETS] for k in STEPS]
    print(len(now), "files", len(jobs), "jobs", flush=True)
    with Pool(procs) as pool:
        rows = pool.map(fit, jobs, chunksize=1)
    found = {f: now[f] * best([r for r in rows if r[0] == f]) for f in sheets}
    for f, v in found.items():
        print(f, "%.3f -> %.3f" % (now[f], v), [(round(k, 2), round(m, 3), round(s, 3)) for g, k, m, s in rows if g == f], flush=True)
    scale.rescale(scale.connect(), found)
    pickle.dump(found, open(out, "wb"))
