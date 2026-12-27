"""大きく外れた図郭の内訳を見る。選んだ置き方のずれと、答えに最もよく合う 1 つの置き方（相似変換）でも残るずれを比べる。

使い方: python misses.py <図郭の枚数> <決められない図郭の CSV>
"""
import sys, csv, pickle, numpy as np, shapely, duckdb
from shapely import wkb
from cities import workdir
from label import answers
from core import apply
from blocks import split_blocks
import model as M


def similarity(a, b, keep):
    """b ≈ 縮尺・回転・ずらし × a の最小二乗。keep の点だけで合わせる"""
    x, y = a[keep] @ [1, 1j], b[keep] @ [1, 1j]; mx, my = x.mean(), y.mean()
    z = np.vdot(x - mx, y - my) / np.vdot(x - mx, x - mx); r = z * (a @ [1, 1j] - mx) + my
    return abs(z), np.angle(z), np.c_[r.real, r.imag]


if __name__ == '__main__':
    n, src = sys.argv[1:]
    R = [r for r in csv.DictReader(open(src)) if r['selected'] == '1' and r['n_true']]
    R = [r for r in R if int(r['over30']) >= 2 or int(r['within5']) < .75 * int(r['n_true'])]
    for r in R:
        w = workdir(r['city'], n); ans, geo = answers(w)
        ids = {(x['file'], x['sheet']): x['ids'] for x in pickle.load(open(f'{w}/p4.parquet.chk.pkl', 'rb'))['res']}[(r['file'], r['sheet'])]
        s = next(s for s in M.load([r['city']], n) if (s['file'], s['sheet']) == (r['file'], r['sheet'])); p = s['rows'][int(r['k'])]['p']
        lg = dict(duckdb.sql(f"select fude_id, lg from '{w}/p.parquet' where file = '{r['file']}' and lg is not null").fetchall())
        lab, keep = split_blocks(np.array([wkb.loads(bytes(lg[i])) for i in ids], dtype=object), 5)
        ks = [k for k, i in enumerate(ids) if (r['file'], i) in ans]; a = np.array([geo[(r['file'], ids[k])] for k in ks]); b = np.array([ans[(r['file'], ids[k])] for k in ks])
        e = np.linalg.norm(apply(p, a) - b, axis=1); ok = e < 30
        for _ in range(5):
            z, th, fit = similarity(a, b, ok); d = np.linalg.norm(fit - b, axis=1); ok = d < max(3 * np.median(d), 3)
        far = np.flatnonzero(e > 30); bl = np.asarray(lab)[ks]; off = (b - apply(p, a))[far]
        print(r['city'], r['sheet'][-14:], '筆', len(ks), '中央値', r['median_error'], '5m以内', r['within5'], '30m超', len(far), '| 縮尺 選んだ %.4f 最良 %.4f' % (p[0], z), '回転の差 %.2f 度' % np.rad2deg(p[1] - th),
              '最良でも5m以内', int((d <= 5).sum()), '最良でも30m超', int((d > 30).sum()), '| 30m超の街区', dict(zip(*map(lambda v: v.tolist(), np.unique(bl[far], return_counts=True)))), '街区の筆', {int(k): int((bl == k).sum()) for k in np.unique(bl[far])}, 'ずれ', np.round(off[:4]).astype(int).tolist())
