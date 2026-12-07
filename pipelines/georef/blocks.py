"""図郭を街区（つながった筆のかたまり）に分け、かたまりごとに合わせる。"""
import numpy as np, shapely
from core import apply
from align2 import SheetField
import align4

def split_blocks(geoms, min_n=12):
    u = shapely.union_all([g.buffer(0.3) for g in geoms])
    parts = list(getattr(u, 'geoms', [u]))
    cen = np.array([g.representative_point() for g in geoms], dtype=object)
    lab = np.full(len(geoms), -1)
    for k, part in enumerate(parts):
        lab[shapely.contains(part, cen)] = k
    keep = [k for k in range(len(parts)) if (lab == k).sum() >= min_n]
    return lab, keep

def align_blocks(geoms, p_sheet, RXY, BXY, BOWN, maxt=50):
    lab, keep = split_blocks(geoms)
    out = []
    for k in keep:
        msk = lab == k
        g = geoms[msk]
        dom = shapely.convex_hull(shapely.union_all(g)).buffer(5)
        F = SheetField(g, dom, pad=maxt + 20)
        reg = shapely.Polygon(apply(p_sheet, np.asarray(dom.exterior.coords))).buffer(maxt + 60)
        rs = shapely.contains_xy(reg, RXY[:, 0], RXY[:, 1]); bs = shapely.contains_xy(reg, BXY[:, 0], BXY[:, 1])
        if bs.sum() < 30 or rs.sum() < 10:
            continue
        bm = np.isin(BOWN, np.unique(BOWN[bs])); _, own = np.unique(BOWN[bm], return_inverse=True)
        uv = np.array([[x.centroid.x, x.centroid.y] for x in g])
        r = align4.align_sheet(F, dom, RXY[rs], BXY[bm], own, p_sheet, uv, thetas=np.deg2rad(np.arange(-8, 8.1, 1)), maxt=maxt)
        r.update(mask=msk, n=int(msk.sum()))
        out.append(r)
    return out
