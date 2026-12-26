"""4 周目のあとに、確信ありの図郭・街区を、道路と隣の筆も使った点数で見直す。

2〜4 周目の点数（建物の割合と位置参照情報の点）に、次の 4 つを足して候補を比べ直す。
  road   道路の中心線の点が、筆のすき間（道・水路）に載る割合
  gap    すき間の中心が、道路の中心線から 3m 以内にある割合
  touch  外形が、すでに置けている隣の図郭の筆と 2m 以内で接する割合
  over   筆の内側の点が、すでに置けている筆に 2m より深く入る割合（引く）
位置参照情報の点から FAR m 以上離れた確信ありの図郭・街区は、5m より離れた候補との差が GAP 未満なら、確信ありから外す。

隣の筆は図面をまたいで見るので、図面で分けた計算（georef.py run --shard）では動かさず、まとめ（merge）で動かす。

使い方: python recheck.py <city_code> <4 周目の筆の結果 .parquet> <出力 .pkl>
"""
import sys, os, pickle, numpy as np, duckdb, shapely
from multiprocessing import Pool
from rasterio import features, transform as rt
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely import wkb
from core import *
from align2 import SheetField, road_points, transform_local
import align3, align4

GAP = 0.12   # 5m より離れた次点との、新しい点数の差の下限
FAR = 40     # 位置参照情報の点とのずれの平均（m）がこれ以上の、確信ありの図郭・街区を見直す
WEIGHT = 0.2  # road・gap・touch・over の重み
TOP = 6      # 手がかりの重み方ごとに、細かく磨く候補の数

city, before, out = sys.argv[1:4]
c = duckdb.connect()
q = lambda sql: c.sql(sql).fetchall()
shape = lambda g: wkb.loads(bytes(g))
B = np.array([proj(shape(g)) for (g,) in q("select g from 'b.parquet'")], dtype=object)
RXY = road_points([proj(shape(g)) for (g,) in q("select g from 'r.parquet'")]); BXY, BOWN = building_samples(B)
res = pickle.load(open(before + '.chk.pkl', 'rb'))['res']
geo = {(f, i): shape(g) for f, i, g in q(f"select file, fude_id, lg from 'p.parquet' where city_code='{city}' and lg is not null")}
# すでに置けている筆と、座標の付いた筆。(図郭, 形)
SURE = "level in ('sheet', 'block', 'adjacent') and not hold"
done = [(s, proj(shape(g))) for s, g in q(f"select sheet, geometry from '{before}' where {SURE} and geometry is not null")] + \
       [('', proj(shape(g))) for (g,) in q("select g from 'p.parquet' where g is not null and not regexp_matches(coalesce(chiban, ''), '^(地区外|別図)')")]
DONE_SHEET = np.array([s for s, _ in done]); DONE = np.array([g for _, g in done], dtype=object); TREE = shapely.STRtree(DONE)
key = lambda sheet, p0: (sheet, np.round(p0, 3).tobytes())
starts_of = lambda f: {key(r['sheet'], x[2]) for r in pickle.load(open(f, 'rb')) for x in r.get('cands', [])}
NEAR = (starts_of('p2.pkl') | starts_of('p3.pkl')) - starts_of('p1.pkl')  # 2・3 周目に足した初めの置き方。探す範囲が狭い


def base(x):
    return x['v'] - align4.W_ISJ * x['isj']


def score(x):
    return base(x) + WEIGHT * (x['road'] + x['gap'] + x['touch'] - x['over'])


def apart(a, b):
    """2 つの置き方が 5m より離れているか"""
    return np.median(np.linalg.norm(a['at'] - b['at'], axis=1)) > 5


def outline(gs):
    """筆の外形の上の、3m おきの点"""
    u = shapely.make_valid(shapely.buffer(shapely.buffer(shapely.union_all(list(gs)), 2), -2))
    rings = [x.exterior for x in getattr(u, 'geoms', [u]) if x.geom_type == 'Polygon']
    return np.vstack([shapely.get_coordinates(shapely.line_interpolate_point(x, np.arange(0, x.length, 3))) for x in rings])


def gap_centers(F):
    """すき間（道・水路）の中心の点。幅が 3〜16m のところだけ"""
    gap = (F.lab == 0) & (F.dom > 0); d = ndimage.distance_transform_edt(gap) * RES
    iy, ix = np.where(gap & (d >= 1.5) & (d <= 8) & (d == ndimage.maximum_filter(d, 5)))
    return np.c_[ix * RES + F.x0, iy * RES + F.y0][::4]


def depth(reg, sheet):
    """reg の中で、ほかの図郭の置けている筆までの距離（筆の中は負）を返す関数"""
    x0, y0, x1, y1 = reg.bounds; H, W = int((y1 - y0) / RES) + 1, int((x1 - x0) / RES) + 1
    k = TREE.query(reg); k = k[DONE_SHEET[k] != sheet]
    tr = rt.from_origin(x0, y0 + H * RES, RES, RES)
    lab = features.rasterize(((g, 1) for g in DONE[k]), out_shape=(H, W), transform=tr, fill=0, dtype='uint8')[::-1] if len(k) else np.zeros((H, W), 'uint8')
    d = (ndimage.distance_transform_edt(lab == 0) - ndimage.distance_transform_edt(lab)) * RES if lab.any() else np.full((H, W), 999.)
    return lambda a: ndimage.map_coordinates(d, [(a[:, 1] - y0) / RES, (a[:, 0] - x0) / RES], order=0, cval=999)


def compare(job):
    """図郭（block が None）か街区 1 つの、いまの置き方と、絞る前の候補の手がかりの値を (いま, 候補の一覧) で返す"""
    n, block = job
    r = res[n]; u = r if block is None else r['blocks'][block]
    gs = np.array([geo[(r['file'], i)] for i in r['ids']], dtype=object)
    if block is not None: gs = gs[u['mask']]
    # 探す範囲は、図郭は 1〜4 周目（align4.align_sheet）、街区は blocks.align_blocks と同じ
    least, thetas = ((50, 30), np.arange(-10.5, 10.6, 1.5)) if block is None else ((30, 10), np.arange(-8, 8.1, 1))
    reach = lambda p0: 50 if block is not None else 60 if key(r['sheet'], p0) in NEAR else 100
    dom = shapely.convex_hull(shapely.union_all(list(gs))).buffer(5); cen = np.array(dom.centroid.coords[0]); F = SheetField(gs, dom)
    centers, inside = shapely.get_coordinates(shapely.centroid(gs)), shapely.get_coordinates(shapely.point_on_surface(gs))
    gaps, edge = gap_centers(F), outline(gs)
    now, found = (np.inf, None), []
    for p0 in {key(r['sheet'], x[2]): x[2] for x in u['cands']}.values():
        reg = shapely.Polygon(apply(p0, np.asarray(dom.exterior.coords))).buffer(120)
        bs, rs = shapely.contains_xy(reg, *BXY.T), shapely.contains_xy(reg, *RXY.T)
        if bs.sum() < least[0] or rs.sum() < least[1]: continue
        bm = np.isin(BOWN, np.unique(BOWN[bs])); _, own = np.unique(BOWN[bm], return_inverse=True)
        rx, xy = RXY[rs], np.vstack([RXY[rs], BXY[bm]]); rb, bb = inverse(p0, rx), inverse(p0, BXY[bm])
        roads, far = cKDTree(rx), depth(reg, r['sheet'])

        def cues(v, p, z):
            """置き方 p の手がかりの値。z は p で図面の座標に戻した道路の点"""
            k = ndimage.map_coordinates(F.dom, F.idx(z), order=0, cval=0) > 0
            at = apply(p, centers)
            return dict(v=float(v), p=p, isj=align4.isj_gap(p, r['pts']), at=at[::max(1, len(at) // 12)],
                        road=float((ndimage.map_coordinates(F.lab, F.idx(z), order=0, cval=0)[k] == 0).mean()) if k.sum() >= 10 else 0.,
                        gap=float((roads.query(apply(p, gaps))[0] <= 3).mean()) if len(gaps) >= 10 else 0.,
                        touch=float((np.abs(far(apply(p, edge))) <= 2).mean()), over=float((far(apply(p, inside)) < -2).mean()))

        def moved(v, t):
            return cues(v, fit_similarity(transform_local(np.vstack([rb, bb]), cen, *t), xy), transform_local(rb, cen, *t))

        # いまの置き方は、いちばん近い初めの置き方のまわりの道路で測る
        d = float(np.linalg.norm(apply(p0, cen[None]) - apply(u['p'], cen[None])))
        if d < now[0]: now = d, cues(u['spr'], u['p'], inverse(u['p'], rx))
        cands = [np.array(x[1:]) for x in align3.candidates(F, dom, rb, bb, cen, np.linspace(0.94, 1.06, 5), np.deg2rad(thetas), maxt=reach(p0), k=30)]
        rough = [(t, moved(v, t)) for v, t in (align4.rough_polish(F, bb, own, cen, x) for x in cands + align4.near_start(F, bb, own, cen))]
        extra = [lambda x: 0, lambda x: .5 * x['road'], lambda x: x['road'], lambda x: .5 * x['gap'], lambda x: .5 * (x['touch'] - x['over']),
                 lambda x: .5 * x['road'] + .5 * (x['touch'] - x['over'])]
        keep = {k for f in extra for k in sorted(range(len(rough)), key=lambda k: -(base(rough[k][1]) + f(rough[k][1])))[:TOP]}
        found += [moved(*align3.polish(F, rb, bb, own, cen, rough[k][0])) for k in sorted(keep)]
    return now[1], found


def lead(now, found):
    """いまの置き方の点数から、5m より離れた候補の最高点を引いた差"""
    return max([score(now)] + [score(x) for x in found if not apart(x, now)]) - max([score(x) for x in found if apart(x, now)], default=-1)


if __name__ == '__main__':
    away = lambda r, p: align4.isj_gap(p, r['pts']) >= FAR
    doubt = [(n, k) for n, r in enumerate(res) for k, u in [(None, r), *enumerate(r['blocks'])] if u['conf'] and away(r, u['p'])]
    with Pool(int(os.environ.get('PROCS', 4))) as pool:
        result = dict(zip(doubt, pool.map(compare, doubt, chunksize=1)))
    for (n, k), (now, found) in result.items():
        if found and lead(now, found) < GAP:
            u = res[n] if k is None else res[n]['blocks'][k]
            u.update(sure=False, margin=lead(now, found))
    print(len(doubt), 'confident units rechecked;', sum(u.get('sure') is False for r in res for u in [r, *r['blocks']]), 'dropped')
    pickle.dump(res, open(out, 'wb'))
