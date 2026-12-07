"""図郭 1 枚を合わせ、信頼度（別の位置の次点との差）も返す。"""
import numpy as np
from core import fit_similarity, inverse, apply
from align2 import transform_local
import align3

def align_sheet(F, frame, rxy, bxy, bown, p0, uv_check, scales=np.linspace(0.94, 1.06, 5), thetas=np.deg2rad(np.arange(-10.5, 10.6, 1.5)), maxt=100):
    rb, bb = inverse(p0, rxy), inverse(p0, bxy)
    cen = np.array(frame.centroid.coords[0])
    cs = align3.candidates(F, frame, rb, bb, cen, scales, thetas, maxt=maxt, k=8)
    spr = align3.SPR(bown)
    # 候補ごとに建物の割合で磨き、位置の違う候補どうしで比べる
    res = []
    for c in cs[:5]:
        v, q = align3.polish(F, rb, bb, bown, cen, np.array(c[1:]))
        p = fit_similarity(transform_local(np.vstack([rb, bb]), cen, *q), np.vstack([rxy, bxy]))
        res.append((v, p))
    if not res:
        return dict(p=p0, spr=0.0, second=0.0, margin=0.0, n_cand=0)
    res.sort(key=lambda x: -x[0])
    best_v, best_p = res[0]
    pos = apply(best_p, uv_check)
    others = [v for v, p in res[1:] if np.median(np.linalg.norm(apply(p, uv_check) - pos, axis=1)) > 5]
    second = max(others) if others else 0.0
    return dict(p=best_p, spr=best_v, second=second, margin=best_v - second, n_cand=len(res))
