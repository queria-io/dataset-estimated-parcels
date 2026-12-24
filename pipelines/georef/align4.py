"""図郭 1 枚を合わせ、信頼度（別の位置の次点との差）も返す。"""
import numpy as np
from core import fit_similarity, inverse, apply
from align2 import transform_local
import align3

W_ISJ = 0.003  # 位置参照情報の点とのずれ 1m を、建物の割合のいくつ分に数えるか
MIN_ISJ = 3  # 図郭にこれだけ点があるときだけ使う


def align_sheet(F, frame, rxy, bxy, bown, p0, uv_check, scales=np.linspace(0.94, 1.06, 5), thetas=np.deg2rad(np.arange(-10.5, 10.6, 1.5)), maxt=100):
    """p0 から探した候補（建物が 1 つの筆に収まる割合, 変換, 初めの置き方）を返す。"""
    rb, bb = inverse(p0, rxy), inverse(p0, bxy)
    cen = np.array(frame.centroid.coords[0])
    cs = align3.candidates(F, frame, rb, bb, cen, scales, thetas, maxt=maxt, k=8)
    spr = align3.SPR(bown)
    out = []
    for c in cs[:5]:
        v, q = align3.polish(F, rb, bb, bown, cen, np.array(c[1:]))
        out.append((v, fit_similarity(transform_local(np.vstack([rb, bb]), cen, *q), np.vstack([rxy, bxy])), p0))
    return out


def isj_gap(p, pts):
    """p で置いたときの、親番ごとの筆の重心と位置参照情報の点のずれの平均。点は粗いので 150m で頭打ちにする"""
    uv, xy = pts
    return float(np.minimum(np.linalg.norm(apply(p, uv) - xy, axis=1), 150).mean()) if len(uv) >= MIN_ISJ else 0.0


def choose(cands, uv_check, pts):
    """候補から 1 位を選ぶ。点数は、建物の割合から位置参照情報の点とのずれを引いたもの。
    似た街区が並ぶ所では、別の場所でも建物の割合が高くなる。点は粗いが、離れた候補を外せる。
    margin は、位置が 5m より離れた次点との点数の差"""
    scored = sorted(((v - W_ISJ * isj_gap(p, pts), v, p, p0) for v, p, p0 in cands), key=lambda x: -x[0])
    best_s, best_v, best_p, p0 = scored[0]
    pos = apply(best_p, uv_check)
    others = [s for s, _, p, _ in scored[1:] if np.median(np.linalg.norm(apply(p, uv_check) - pos, axis=1)) > 5]
    margin = best_s - max(others) if others else best_v
    near = []  # 1 位と、点数の近い別の位置の候補
    for s, _, p, _ in scored:
        if s > best_s - 0.15 and len(near) < 3 and all(np.median(np.linalg.norm(apply(p, uv_check) - apply(o, uv_check), axis=1)) > 5 for o in near):
            near.append(p)
    return dict(p=best_p, p0=p0, spr=best_v, margin=margin, n_isj=len(pts[0]), near=near, cands=cands)
