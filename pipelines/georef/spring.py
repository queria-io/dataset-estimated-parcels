"""見直し（recheck.py）のあとも決められない図郭を、街区ごとの候補と街区どうしの相対位置の整合で合わせ直す。

図郭全体では歪みや街区間のずれで決まらない図郭に対し、次の順で処理する。
  1. 未解決の街区（8 筆以上）ごとに、図郭の初めの置き方（p0）と上位候補から独立に相似変換の候補を探す
  2. 2 街区以上で、どの 2 つの街区も、相対位置のずれ 15m 以内・回転差 6 度以内・縮尺比 6% 以内で、重ならない組み合わせを選ぶ。
     同じ図郭にすでに確信ありの街区があれば、その街区とも同じ条件で比べる。
     見直しで外した置き方は選ばない（次点との差には数える）
  3. 選んだ街区に仮のアフィン仕上げ（adjust.solve）を当て、建物の面積収まり・バネずれ・既存筆との重なり等から
     spring_model.json（experiments/spring で学習した線形モデル）で正しい確率を出す
  4. 確率が閾値以上で既存筆と重ならない図郭の街区だけを、確信あり（sure=True, spring=True）として足す

使い方: python spring.py <city_code> <4 周目の筆の結果 .parquet> <見直し結果 .pkl> <出力 .pkl>
"""
import json, math, os, pickle, sys
from multiprocessing import get_context
import duckdb
import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely import wkb
from core import apply, building_samples, proj
from align2 import SheetField, road_points
import adjust, align4, blocks, fit

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = json.load(open(os.path.join(HERE, 'spring_model.json')))
SCALE = (0.97, 1.06)
D_MAX = 15.0        # 街区ペアの対称相対位置ずれの上限（m）
DTH_MAX = 6.0       # 街区ペアの回転角差の上限（度）
DS_MAX = 0.06       # 街区ペアの縮尺比（log）の上限
HULL_OVER = 0.15    # 街区ペアの外形が、図面の上より余分に重なってよい割合（小さいほうの面積に対して）
APART = 5.0         # 置き方がこれ（m）以下しか離れていなければ、同じ置き方とみなす
LAM = 0.008         # 相対位置ずれ 1m あたりの減点
MIN_BLOCK_N = 8     # 対象にする街区の最小筆数
MIN_TOT_BUILD = 25  # 整合した街区群の最小建物数
SHEET_OVER = 0.02   # 置き終わった筆と 20% 超重なる筆の割合の上限

city, before, inp, out = sys.argv[1:5]
c = duckdb.connect()
q = lambda sql: c.sql(sql).fetchall()
shape = lambda g: wkb.loads(bytes(g))

B_ALL = np.array([proj(shape(g)) for (g,) in q("select g from 'b.parquet'")], dtype=object)
RXY = road_points([proj(shape(g)) for (g,) in q("select g from 'r.parquet'")])
BXY, BOWN = building_samples(B_ALL)
BC = shapely.get_coordinates(shapely.centroid(B_ALL)) if len(B_ALL) else np.zeros((0, 2))
B = shapely.make_valid(B_ALL[shapely.area(B_ALL) >= adjust.MIN_AREA]) if len(B_ALL) else np.array([], dtype=object)
BTREE = shapely.STRtree(B) if len(B) else None
BAREA = shapely.area(B) if len(B) else np.zeros(0)
RTREE = cKDTree(RXY) if len(RXY) else None

res = pickle.load(open(inp, 'rb'))
geo = {(f, i): shape(g) for f, i, g in q(f"select file, fude_id, lg from 'p.parquet' where city_code='{city}' and lg is not null")}

# すでに置けている筆（before.parquet の確信あり、recheck で足された図郭、公共座標の筆）
SURE = "level in ('sheet', 'block', 'adjacent') and not hold"
dropped = {(r['sheet'], k) for r in res for k, u in [(-1, r), *enumerate(r.get('blocks', []))] if u.get('sure') is False}
done = [(s, proj(shape(g))) for s, b, g in q(f"select sheet, block, geometry from '{before}' where {SURE} and geometry is not null")
        if (s, b % 1000 - 1) not in dropped]
for r in res:
    if r.get('sure') is True and r.get('ok'):
        for i in r['ids']:
            g = geo.get((r['file'], i))
            if g is not None:
                done.append((r['sheet'], shapely.make_valid(shapely.transform(g, lambda a, p=r['p']: apply(p, a)))))
done += [('', proj(shape(g))) for (g,) in q("select g from 'p.parquet' where g is not null and not regexp_matches(coalesce(chiban, ''), '^(地区外|別図)')")]
DONE_SHEET = np.array([s for s, _ in done])
DONE = np.array([g for _, g in done], dtype=object)
DONE_TREE = shapely.STRtree(DONE) if len(DONE) else None


def area_only(gs):
    out_g = []
    for g in gs:
        if g.geom_type in ('Polygon', 'MultiPolygon'):
            out_g.append(g)
        elif g.geom_type == 'GeometryCollection':
            out_g.append(shapely.union_all([x for x in g.geoms if x.geom_type in ('Polygon', 'MultiPolygon')]))
        else:
            out_g.append(shapely.Polygon())
    return np.array(out_g, dtype=object)


def nbuild(p, gs):
    if not len(BC):
        return 0
    hull = shapely.transform(shapely.convex_hull(shapely.union_all(list(gs))), lambda a: apply(p, a))
    x0, y0, x1, y1 = hull.bounds
    m = (BC[:, 0] >= x0) & (BC[:, 0] <= x1) & (BC[:, 1] >= y0) & (BC[:, 1] <= y1)
    if not m.any():
        return 0
    return int(shapely.contains_xy(hull, BC[m, 0], BC[m, 1]).sum())


def dedup_ps(ps, uv=None, min_dist=25.0):
    """近すぎる起点を間引く。uv を渡したときは、位置の差が min_dist m 以内かつ回転差 3 度以内の起点をまとめる"""
    out_p, out_pos = [], []
    for p in ps:
        if uv is None:
            if all(np.max(np.abs(p - q)) > 1e-3 for q in out_p):
                out_p.append(p)
        else:
            pos = apply(p, uv)
            if all(np.median(np.linalg.norm(pos - o, axis=1)) > min_dist or abs(math.degrees(p[1] - q[1])) > 3.0
                   for q, o in zip(out_p, out_pos)):
                out_p.append(p)
                out_pos.append(pos)
    return out_p


def same_place(p, o, uv):
    return np.median(np.linalg.norm(apply(p, uv) - apply(o, uv), axis=1)) <= APART


def block_candidates(g, p0s, pts, rejected, maxt=50, top_k=15):
    """街区 1 つの置き方の候補。rejected は見直しで外した置き方。同じ所の候補には allowed=False を付ける"""
    dom = shapely.convex_hull(shapely.union_all(list(g))).buffer(5)
    F = SheetField(g, dom, pad=maxt + 20)
    uv = np.array([[x.centroid.x, x.centroid.y] for x in g])
    raw = []
    scales = np.array([0.97, 1.00, 1.03, 1.06])
    thetas = np.deg2rad(np.arange(-8, 8.1, 2))
    for p in dedup_ps(p0s, uv=uv):
        reg = shapely.Polygon(apply(p, np.asarray(dom.exterior.coords))).buffer(maxt + 60)
        x0, y0, x1, y1 = reg.bounds
        rm = (RXY[:, 0] >= x0) & (RXY[:, 0] <= x1) & (RXY[:, 1] >= y0) & (RXY[:, 1] <= y1) if len(RXY) else np.zeros(0, bool)
        bm0 = (BXY[:, 0] >= x0) & (BXY[:, 0] <= x1) & (BXY[:, 1] >= y0) & (BXY[:, 1] <= y1) if len(BXY) else np.zeros(0, bool)
        if bm0.sum() < 20 or rm.sum() < 8:
            continue
        r_idx = np.flatnonzero(rm)
        b_idx = np.flatnonzero(bm0)
        rs = r_idx[shapely.contains_xy(reg, RXY[r_idx, 0], RXY[r_idx, 1])]
        bs = b_idx[shapely.contains_xy(reg, BXY[b_idx, 0], BXY[b_idx, 1])]
        if len(bs) < 20 or len(rs) < 8:
            continue
        bm = np.isin(BOWN, np.unique(BOWN[bs]))
        _, own = np.unique(BOWN[bm], return_inverse=True)
        raw += align4.align_sheet(F, dom, RXY[rs], BXY[bm], own, p, uv, scales=scales, thetas=thetas, maxt=maxt)
    if not raw:
        return []
    scored = sorted(((v - align4.W_ISJ * align4.isj_gap(p, pts), float(v), p) for v, p, _ in raw), key=lambda x: -x[0])
    out_c = []
    for sc, v, p in scored:
        if not (SCALE[0] <= p[0] <= SCALE[1]):
            continue
        pos = apply(p, uv)
        if all(np.median(np.linalg.norm(pos - apply(o['p'], uv), axis=1)) > 3.0 for o in out_c):
            allowed = not any(same_place(p, o, uv) for o in rejected)
            out_c.append(dict(score=float(sc), spr=v, p=p, nbuild=nbuild(p, g), allowed=allowed))
            if len(out_c) >= top_k:
                break
    return out_c


def rel_err(pa, ca, pb, cb):
    xa, xb = apply(pa, np.array([ca, cb])), apply(pb, np.array([ca, cb]))
    d = 0.5 * (np.linalg.norm(xa[1] - xb[1]) + np.linalg.norm(xa[0] - xb[0]))
    dth = abs(math.degrees(pa[1] - pb[1]))
    dth = min(dth, 360.0 - dth)
    ds = abs(math.log(max(pa[0], 1e-6) / max(pb[0], 1e-6)))
    return float(d), float(dth), float(ds)


def place(p, hull, cen):
    """置いた街区。ほかの街区と比べるための、変換・図面の上の重心・置いた外形・図面の上の外形"""
    return p, cen, shapely.transform(hull, lambda a: apply(p, a)), hull


def agree(a, b):
    """置いた街区 a・b の相対位置が図面と合い、重ならないか。入り組んだ街区は図面の上でも凸包が重なるので、その分は引く"""
    d, dth, ds = rel_err(*a[:2], *b[:2])
    over = lambda k: a[k].intersection(b[k]).area / min(a[k].area, b[k].area)
    return d <= D_MAX and dth <= DTH_MAX and ds <= DS_MAX and over(2) - over(3) <= HULL_OVER


def next_gap(c, cands, cen):
    """候補 c の点数から、APART m より離れた候補の最高点を引いた差"""
    at = lambda x: apply(x['p'], cen[None])[0]
    others = [x['score'] for x in cands if np.linalg.norm(at(x) - at(c)) > APART]
    return c['score'] - max(others) if others else 1.0


def extra_features(sh, placed_polys):
    valid_p = area_only(placed_polys)
    valid_p = valid_p[~shapely.is_empty(valid_p)]
    if not len(valid_p):
        return None
    p_area = shapely.area(valid_p)
    u = shapely.union_all(valid_p)
    hull = shapely.convex_hull(u).buffer(5)

    over_rate, touch_rate = 0.0, 0.0
    if DONE_TREE is not None:
        cand_idx = DONE_TREE.query(hull.buffer(5), predicate='intersects')
        cand_idx = cand_idx[DONE_SHEET[cand_idx] != sh]
        if len(cand_idx):
            others = DONE[cand_idx]
            otree = shapely.STRtree(others)
            inner = shapely.buffer(valid_p, -1.0)
            a_i, b_i = otree.query(inner, predicate='intersects')
            ov = np.zeros(len(valid_p))
            if len(a_i):
                np.add.at(ov, a_i, shapely.area(shapely.intersection(inner[a_i], others[b_i])))
            over_rate = float((ov / np.maximum(p_area, 1.0) > 0.2).mean())
            outer = shapely.make_valid(shapely.buffer(shapely.buffer(u, 2), -2))
            rings = [x.exterior for x in getattr(outer, 'geoms', [outer]) if x.geom_type == 'Polygon']
            if rings:
                pts = [shapely.line_interpolate_point(ring, d) for ring in rings for d in np.arange(0, ring.length, 4.0)]
                if pts:
                    pts_arr = np.array(pts, dtype=object)
                    hit = np.unique(otree.query(shapely.buffer(pts_arr, 3.0), predicate='intersects')[0])
                    touch_rate = float(len(hit) / len(pts_arr))

    road_rate = 0.0
    if RTREE is not None:
        x0, y0, x1, y1 = hull.bounds
        rm = (RXY[:, 0] >= x0) & (RXY[:, 0] <= x1) & (RXY[:, 1] >= y0) & (RXY[:, 1] <= y1)
        r_idx = np.flatnonzero(rm)
        r_sub = RXY[r_idx[shapely.contains_xy(hull, RXY[r_idx, 0], RXY[r_idx, 1])]] if len(r_idx) else np.zeros((0, 2))
        if len(r_sub) >= 10:
            ptree = shapely.STRtree(valid_p)
            in_p = np.unique(ptree.query(shapely.points(r_sub), predicate='intersects')[0])
            road_rate = float(1.0 - len(in_p) / len(r_sub))

    fill_med, fill_iqr, used_rate, v_area = 0.0, 1.0, 0.0, 0.0
    if BTREE is not None:
        b_idx = BTREE.query(hull, predicate='intersects')
        if len(b_idx) >= 5:
            bs, ba = B[b_idx], BAREA[b_idx]
            ptree = shapely.STRtree(valid_p)
            bi, pi = ptree.query(bs, predicate='intersects')
            if len(bi):
                inter = shapely.area(shapely.intersection(bs[bi], valid_p[pi]))
                frac = inter / np.maximum(ba[bi], 1.0)
                best_frac, best_p = np.zeros(len(bs)), np.full(len(bs), -1)
                for k in range(len(bi)):
                    if frac[k] > best_frac[bi[k]]:
                        best_frac[bi[k]] = frac[k]
                        best_p[bi[k]] = pi[k]
                some = np.bincount(bi, frac, len(bs)) > 0.3
                good = some & (best_frac >= 0.85)
                if some.sum() >= 5:
                    v_area = float(ba[good].sum() / max(ba[some].sum(), 1.0))
                if good.sum() >= 3:
                    fills = ba[good] / np.maximum(p_area[best_p[good]], 1.0)
                    fill_med = float(np.median(fills))
                    fill_iqr = float(np.subtract(*np.percentile(fills, [75, 25])))
                    used_rate = float(len(np.unique(best_p[good])) / len(valid_p))

    return dict(over=over_rate, touch=touch_rate, road=road_rate,
                fill=fill_med, fill_iqr=fill_iqr, used=used_rate, v_area=v_area)


def predict_prob(feat_dict):
    x = np.array([feat_dict[f] for f in MODEL['features']], dtype=float)
    z = (x - np.array(MODEL['mean'])) / np.array(MODEL['std'])
    logit = float(MODEL['intercept'] + np.dot(z, np.array(MODEL['weights'])))
    return float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit)))))


def best_fit(n):
    """図郭 1 枚の、いちばん良い街区の組み合わせ。特徴量（feats）、足す街区（blocks）、仮のアフィン仕上げのあとの筆（parcels）を返す。
    組み合わせが無ければ None"""
    r = res[n]
    geoms = np.array([geo[(r['file'], i)] for i in r['ids']], dtype=object)
    kept = [b for b in r.get('blocks', []) if b.get('conf') and b.get('sure') is not False]
    already = np.any([b['mask'] for b in kept], axis=0) if kept else np.zeros(len(r['ids']), dtype=bool)
    rejected = [u['p'] for u in [r, *r.get('blocks', [])] if u.get('sure') is False]
    center = lambda hull: np.array(hull.centroid.coords[0])
    hull_of = lambda msk: shapely.convex_hull(shapely.union_all(list(geoms[msk])))
    fixed = [place(b['p'], h, center(h)) for b in kept for h in [hull_of(b['mask'])]]

    lab, keep = blocks.split_blocks(geoms, min_n=MIN_BLOCK_N)
    blk_masks = [lab == k for k in keep if not ((lab == k) & already).any()]
    if len(blk_masks) < 2:
        return None

    starts = dedup_ps(list(r.get('near', [])) + [x[2] for x in r.get('cands', [])])
    if not starts:
        return None
    binfo = []
    for msk in blk_masks:
        g = geoms[msk]
        cands = block_candidates(g, starts, r['pts'], rejected)
        if not any(x['allowed'] for x in cands):
            continue
        hull = hull_of(msk)
        cen = center(hull)
        for x in cands:
            x['at'] = place(x['p'], hull, cen)
            x['allowed'] = x['allowed'] and all(agree(x['at'], o) for o in fixed)
        binfo.append(dict(msk=msk, n=int(msk.sum()), cen=cen, cands=cands))
    if len(binfo) < 2:
        return None

    hyps = []
    for k, bk in enumerate(binfo):
        for ci, ck in enumerate(bk['cands']):
            if not ck['allowed']:
                continue
            chosen, spring_errs, set_blocks = {k: ci}, [], [ck['at']]
            for l, bl in enumerate(binfo):
                if l == k:
                    continue
                fits = [(cl['score'] - LAM * d, -cj, d) for cj, cl in enumerate(bl['cands'])
                        if cl['allowed'] and all(agree(o, cl['at']) for o in set_blocks)
                        for d in [rel_err(ck['p'], bk['cen'], cl['p'], bl['cen'])[0]]]
                if fits:
                    _, j, d = max(fits)
                    chosen[l] = -j
                    spring_errs.append(d)
                    set_blocks.append(bl['cands'][-j]['at'])
            if len(chosen) < 2:
                continue
            tot_nb = sum(binfo[idx]['cands'][j]['nbuild'] for idx, j in chosen.items())
            if tot_nb < MIN_TOT_BUILD:
                continue
            w_sc = sum(binfo[idx]['cands'][j]['score'] * max(binfo[idx]['cands'][j]['nbuild'], 1) for idx, j in chosen.items()) / max(tot_nb, 1)
            mean_d = float(np.mean(spring_errs))
            ref_pts = {idx: apply(binfo[idx]['cands'][j]['p'], binfo[idx]['cen'][None])[0] for idx, j in chosen.items()}
            sum_sc = sum((binfo[idx]['cands'][j]['score'] - LAM * (0.0 if idx == k else rel_err(ck['p'], bk['cen'], binfo[idx]['cands'][j]['p'], binfo[idx]['cen'])[0]))
                         * max(binfo[idx]['cands'][j]['nbuild'], 1) for idx, j in chosen.items())
            hyps.append(dict(chosen=chosen, n_blocks=len(chosen), tot_nb=tot_nb,
                             w_sc=float(w_sc), mean_d=mean_d, obj=float(w_sc - LAM * mean_d),
                             sum_sc=float(sum_sc), ref_pts=ref_pts))
    if not hyps:
        return None
    hyps.sort(key=lambda h: -h['sum_sc'])
    best = hyps[0]

    def hyp_apart(h1, h2):
        common = set(h1['ref_pts']) & set(h2['ref_pts'])
        return True if not common else np.median([np.linalg.norm(h1['ref_pts'][i] - h2['ref_pts'][i]) for i in common]) > 5.0

    other_hyps = [h for h in hyps[1:] if hyp_apart(best, h)]
    alt_num = 0.0
    for idx, j in best['chosen'].items():
        p1, c1 = binfo[idx]['cands'][j]['p'], binfo[idx]['cen']
        x1 = apply(p1, c1[None])[0]
        alt_sc = max((cc['score'] for cc in binfo[idx]['cands'] if np.linalg.norm(apply(cc['p'], c1[None])[0] - x1) > 5.0), default=0.0)
        alt_num += alt_sc * max(binfo[idx]['cands'][j]['nbuild'], 1)
    alt_w_sc = alt_num / max(best['tot_nb'], 1)
    best_other_obj = max((h['obj'] for h in other_hyps), default=alt_w_sc - LAM * 10.0)
    margin_hyp = float(best['obj'] - max(best_other_obj, alt_w_sc - LAM * 10.0))

    # 仮アフィン仕上げ後の特徴量を計算
    parcels = {}
    chosen_blocks = []
    for idx, j in best['chosen'].items():
        p = binfo[idx]['cands'][j]['p']
        idxs = np.flatnonzero(binfo[idx]['msk'])
        placed = shapely.make_valid(np.array([shapely.transform(geoms[pi], lambda a, p=p: apply(p, a)) for pi in idxs], dtype=object))
        valid_p = area_only(placed)
        non_empty = ~shapely.is_empty(valid_p)
        near_b = B[np.unique(BTREE.query(valid_p[non_empty], predicate='intersects')[1])] if (BTREE is not None and non_empty.any()) else np.array([], dtype=object)
        shift = adjust.solve(valid_p[non_empty], near_b) if len(near_b) >= adjust.MIN_BUILDINGS else None
        parcels.update(zip((r['ids'][pi] for pi in idxs), shapely.transform(placed, shift) if shift is not None else placed))
        cand = binfo[idx]['cands'][j]
        chosen_blocks.append((binfo[idx]['msk'], p, cand['spr'], next_gap(cand, binfo[idx]['cands'], binfo[idx]['cen'])))

    ef = extra_features(r['sheet'], np.array(list(parcels.values()), dtype=object))
    if ef is None:
        return None
    has_isj = 1.0 if len(r['pts'][0]) >= align4.MIN_ISJ else 0.0
    tot_p = sum(binfo[idx]['n'] for idx in best['chosen'])
    isj_gap = sum(align4.isj_gap(binfo[idx]['cands'][j]['p'], r['pts']) * binfo[idx]['n'] for idx, j in best['chosen'].items()) / max(tot_p, 1)
    feats = dict(w_sc=best['w_sc'], mean_d=best['mean_d'], margin_hyp=margin_hyp,
                 margin_indep=float(best['w_sc'] - alt_w_sc), n_blocks=best['n_blocks'],
                 isj_gap=float(isj_gap), has_isj=has_isj, **ef)
    return dict(idx=n, feats=feats, blocks=chosen_blocks, parcels=parcels)


def solve_one(n):
    """正しい確率が下限以上なら、足す街区を返す"""
    x = best_fit(n)
    if x is None:
        return None
    prob = predict_prob(x['feats'])
    if prob < MODEL['threshold'] or x['feats']['over'] > MODEL['max_over']:
        return None
    return dict(idx=n, prob=prob, blocks=x['blocks'])


def targets():
    """見直しのあとも決められない図郭"""
    return [n for n, r in enumerate(res)
            if r.get('ok') and r.get('reason') in ('low_margin', 'scale')
            and 'join' not in r and r.get('sure') is not True]


def add_results(found):
    """確率の高い図郭から順に、置き終わった筆と重ならないものだけを街区として足す"""
    placed = []
    added_sheets, added_blocks = 0, 0
    for item in sorted(found, key=lambda x: -x['prob']):
        r = res[item['idx']]
        geoms = np.array([geo[(r['file'], i)] for i in r['ids']], dtype=object)
        blk_gs = [shapely.make_valid(shapely.transform(geoms[msk], lambda a, p=p: apply(p, a))) for msk, p, *_ in item['blocks']]
        gs_arr = np.array([g for gs in blk_gs for g in gs], dtype=object)
        near = []
        if DONE_TREE is not None:
            k = DONE_TREE.query(shapely.box(*shapely.total_bounds(gs_arr)))
            k = k[DONE_SHEET[k] != r['sheet']]
            near = list(DONE[k])
        others = shapely.make_valid(np.array([*near, *placed], dtype=object))
        if len(others):
            a, f = fit.share(gs_arr, others, 'parcel')
            if (np.bincount(a, f, len(gs_arr)) > 0.2).sum() > SHEET_OVER * max(len(gs_arr), 1):
                continue
        # 同じ図郭内で足す街区どうしの重なりも防ぐ
        self_over = 0
        for bi, gs in enumerate(blk_gs):
            peers = [g for bj, bgs in enumerate(blk_gs) if bj != bi for g in bgs]
            if peers:
                a, f = fit.share(gs, np.array(peers, dtype=object), 'parcel')
                self_over += int((np.bincount(a, f, len(gs)) > 0.2).sum())
        if self_over > SHEET_OVER * max(len(gs_arr), 1):
            continue
        for msk, p, spr, margin in item['blocks']:
            r['blocks'].append(dict(mask=msk, p=p, spr=spr, margin=margin, prob=item['prob'], n=int(msk.sum()), n_isj=0, sure=True, spring=True))
            added_blocks += 1
        placed += list(gs_arr)
        added_sheets += 1
    return added_sheets, added_blocks


if __name__ == '__main__':
    todo = targets()
    found = []
    if todo:
        with get_context('fork').Pool(int(os.environ.get('PROCS', 4))) as pool:
            found = [x for x in pool.map(solve_one, todo, chunksize=1) if x is not None]
    added_sheets, added_blocks = add_results(found)
    print(len(todo), 'unsure sheets checked by spring;', added_sheets, 'sheets', added_blocks, 'blocks added')
    pickle.dump(res, open(out, 'wb'))
