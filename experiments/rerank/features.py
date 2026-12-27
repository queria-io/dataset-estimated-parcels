"""決められない図郭ごとに、置き方の候補の一覧と特徴量を作る。答え（truth.parquet）は読まない。

使い方: 作業ディレクトリで python features.py <city_code>   → cands.pkl（候補 1 つが 1 行の辞書の一覧）
対象は、見直しで選び直しても確信ありにならなかった図郭（found.pkl の unsure）と、見直しで確信ありから外れた図郭。
"""
import os, sys, pickle, numpy as np
from cities import GEOREF
sys.path.insert(0, GEOREF)
city = sys.argv[1]
sys.argv = ['recheck.py', city, 'before.parquet', 'x']
import recheck as R  # 材料の読み込みと、点数・手がかりの計算を元のコードのまま使う
import shapely
from multiprocessing import get_context
from scipy.spatial import cKDTree
from core import TO_LL, TO_XY, apply, inverse, norm_town, load_towns
from align2 import SheetField
from align3 import SPR
from blocks import split_blocks
from align4 import grid

NEAR_SHIFT = grid(4, 2)[np.hypot(*grid(4, 2).T) > 2.5]                         # 2.5〜5.7m のずらし。点数の山がとがっているか
FAR_SHIFT = grid(20, 4)[(np.hypot(*grid(20, 4).T) >= 8) & (np.hypot(*grid(20, 4).T) <= 20)]  # 8〜20m のずらし。偶然に収まる割合
MAX_CANDS = 40
BC = shapely.get_coordinates(shapely.centroid(R.B)); BAREA = shapely.area(R.B)
after = pickle.load(open('p4.parquet.chk.pkl', 'rb'))['res']  # 見直しのあとの図郭
raw = pickle.load(open('found.pkl', 'rb'))
TOWNS = load_towns(R.c, city)
TOWN_OF = {(f, i): norm_town(o, ch or k) for f, i, o, ch, k in R.q(f"select file, fude_id, oaza, chome, koaza from 'p.parquet' where city_code='{city}' and lg is not null")}
MEANS = ('v', 'isj', 'road', 'gap', 'touch', 'over')


def sheet_scale_mates():
    """図面ごとの、いまの方法で置けている図郭・街区の (図郭, 図面の上の中心, 変換)"""
    out = {}
    for r in after:
        gs = np.array([R.geo[(r['file'], i)] for i in r['ids']], dtype=object)
        cen = lambda g: shapely.get_coordinates(shapely.centroid(shapely.union_all(list(g))))[0]
        units = [(gs, r['p'])] if r['conf'] else [(gs[b['mask']], b['p']) for b in r['blocks'] if b['conf']]
        for g, p in units: out.setdefault(r['file'], []).append((r['sheet'], cen(g), p))
    return out


MATES = sheet_scale_mates()


def merged(found):
    """点数の高い順に見て、5m 以内の候補を 1 つにまとめる。まとめた数も返す"""
    out = []
    for x in sorted(found, key=R.score, reverse=True):
        same = next((o for o in out if not R.apart(x, o[0])), None)
        if same: same[1] += 1
        else: out.append([x, 1])
    return out


def true_rotation(p, at):
    """真北からの回転（度）。座標は全国を平面直角 9 系で表すので、西の市ほど北の向きが傾く。その分を引く"""
    lon, lat = TO_LL.transform(*at); a, b = np.array(TO_XY.transform([lon, lon], [lat, lat + .001])).T
    return np.rad2deg(p[1]) - (np.rad2deg(np.arctan2(*(b - a)[::-1])) - 90)


def rates(good, seen):
    return good.sum() / max(seen.sum(), 1)


def fit_cues(F, x, block_of, n_parcels, areas):
    """置き方 x の、建物の収まりの細かい値"""
    p = x['p']
    near = np.flatnonzero(shapely.contains_xy(x['hull'], *BC.T))
    if len(near) < 5: return dict(nb=len(near))
    m = np.isin(R.BOWN, near); pts = inverse(p, R.BXY[m]); own = np.unique(R.BOWN[m], return_inverse=True)[1]
    spr = SPR(own); u = lambda s: spr.many(F, pts, s / p[0])
    v0, side, chance = u(np.zeros((1, 2)))[0], u(NEAR_SHIFT), u(FAR_SHIFT)
    iy, ix = np.rint(F.idx(pts)).astype(int); H, W = F.lab.shape
    ok = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
    lab = np.where(ok, F.lab[np.clip(iy, 0, H - 1), np.clip(ix, 0, W - 1)], -1); dom = np.where(ok, F.dom[np.clip(iy, 0, H - 1), np.clip(ix, 0, W - 1)], 0)
    n = own.max() + 1
    lo = np.full(n, 10 ** 9); hi = np.full(n, -2); inside = np.ones(n)
    np.minimum.at(lo, own, lab); np.maximum.at(hi, own, lab); np.minimum.at(inside, own, dom)
    seen = inside > 0; good = seen & (lo == hi) & (lo > 0)
    area = BAREA[near]; big = area >= 30
    used = np.unique(lo[good]) - 1
    b = np.where(hi > 0, block_of[np.clip(hi - 1, 0, n_parcels - 1)], -1)
    per = np.array([rates(good & (b == k), seen & (b == k)) for k in np.unique(b[seen & (b >= 0)]) if (seen & (b == k)).sum() >= 5])
    fill = area[good] / np.maximum(areas[lo[good] - 1] * p[0] ** 2, 1)
    return dict(nb=int(seen.sum()), v0=v0, v_big=rates(good & big, seen & big), v_area=area[good].sum() / max(area[seen].sum(), 1),
                sharp=v0 - side.mean(), peak=v0 - side.max(), z=(v0 - chance.mean()) / max(chance.std(), .01), lift=v0 - chance.mean(), chance_max=v0 - chance.max(),
                in_gap=float((lab[dom > 0] == 0).mean()) if (dom > 0).any() else 0.,
                used=len(used) / n_parcels, used_area=areas[used].sum() / areas.sum(), one_each=len(used) / max(good.sum(), 1),
                fill=float(np.median(fill)) if len(fill) else 0., fill_iqr=float(np.subtract(*np.percentile(fill, [75, 25]))) if len(fill) else 0.,
                block_n=len(per), block_min=per.min() if len(per) else v0, block_sd=per.std() if len(per) else 0., block_mean=per.mean() if len(per) else v0)


def mate_cues(r, uv, cen, p, tag=''):
    """同じ図面で置けている図郭と、縮尺・回転・位置がそろっているか。無いときは NaN"""
    mates = [m for m in MATES.get(r['file'], []) if m[0] != r['sheet']]
    if not mates: return dict(mates=0, mate_ds=np.nan, mate_dth=np.nan, mate_off=np.nan, mate_near=np.nan, file_ds=np.nan)
    at = apply(p, uv).mean(0)
    offs = [np.linalg.norm(apply(m[2], uv).mean(0) - at) for m in mates]
    near = min(mates, key=lambda m: np.linalg.norm(m[1] - cen))
    k = int(np.argmin(np.linalg.norm([m[1] - cen for m in mates], axis=1)))
    return dict(mates=len(mates), mate_ds=abs(p[0] - near[2][0]), mate_dth=abs(np.rad2deg(p[1] - near[2][1])), mate_off=min(offs[k], 500.),
                mate_near=min(min(offs), 500.), file_ds=abs(p[0] - np.median([m[2][0] for m in mates])))


def run(job):
    r, found = job
    ids = r['ids']; gs = np.array([R.geo[(r['file'], i)] for i in ids], dtype=object)
    dom = shapely.convex_hull(shapely.union_all(list(gs))).buffer(5); F = SheetField(gs, dom)
    uv = shapely.get_coordinates(shapely.centroid(gs)); cen = np.array(dom.centroid.coords[0]); areas = np.maximum(shapely.area(gs), 1)
    lab, keep = split_blocks(gs, 5)
    names = [TOWN_OF[(r['file'], i)] for i in ids]; town = max(set(names), key=names.count); shape = TOWNS.get(town)
    in_town = np.array([n == town for n in names]); size = float(np.hypot(*np.ptp(uv, axis=0)))
    hull = shapely.convex_hull(shapely.union_all(list(gs)))
    groups = merged(found); total = len(found); rows = []
    for k, (x, count) in enumerate(groups[:MAX_CANDS]):
        p = x['p']; x['hull'] = shapely.transform(hull, lambda a: apply(p, a)); at = apply(p, uv)
        tw = dict(town_in=np.nan, town_d=np.nan)
        if shape is not None:
            pts = shapely.points(at[in_town]); d = shapely.distance(shape, pts)
            tw = dict(town_in=float((d == 0).mean()), town_d=float(min(np.median(d), 1000)))
        rows.append(dict(city=city, file=r['file'], sheet=r['sheet'], k=k, p=p, p0=x['p0'], **{m: x[m] for m in MEANS}, base=R.base(x), score=R.score(x),
                         count=count, count_share=count / total, n_groups=len(groups), n_parcels=len(ids), n_points=len(r['pts'][0]),
                         move=float(np.linalg.norm(apply(p, cen[None]) - apply(x['p0'], cen[None]))), scale=p[0], ds=abs(p[0] - 1.02), rot=abs(true_rotation(p, at.mean(0))),
                         size=size, parcel_area=float(np.median(areas)), blocks=len(keep), near25=int(shapely.contains_xy(x['hull'], *BC.T).sum()),
                         margin0=float(r['margin']), isj_best=min(y['isj'] for y in found), **tw, **mate_cues(r, uv, cen, p), **fit_cues(F, x, lab, len(ids), areas)))
    return rows


def targets():
    """(図郭, 候補の一覧)。見直しで足した図郭は除く"""
    byname = {(r['file'], r['sheet']): r for r in after}
    out = []
    for (n, k), (_, found) in zip(raw['jobs'], raw['result']):
        r = byname[(R.res[n]['file'], R.res[n]['sheet'])]
        if k is None and found and r['reason'] == 'low_margin' and 'join' not in r: out.append((r, found))
    return out


if __name__ == '__main__':
    jobs = targets()
    with get_context('fork').Pool(int(os.environ.get('PROCS', 1))) as pool:
        rows = [x for rs in pool.imap(run, jobs) for x in rs]
    pickle.dump(rows, open('cands.pkl', 'wb'))
    print(city, len(jobs), 'sheets', len(rows), 'candidates')
