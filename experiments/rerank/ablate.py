"""特徴量のまとまりを 1 つずつ外して、1 市ずつ外す評価をやり直す（役に立った特徴量を見るため。方法の選択には使わない）。

使い方: python ablate.py <図郭の枚数>
"""
import sys, re, numpy as np
from multiprocessing import get_context
from cities import DEV
from dev import data, oof, picks, summary
import model as M

GROUPS = {'なし': r'$^', '建物の収まり': r'^(v|v_big|v_area|sharp|peak|z|lift|chance_max|used|used_area|one_each|fill|fill_iqr|nb)(_rel|_lead)?$',
          '街区ごとのばらつき': r'^block_', '道路': r'^(road|gap|in_gap)(_rel)?$', '置けた隣との重なり・接し': r'^(touch|over)(_rel)?$', '位置参照情報の点': r'^(isj|n_points)(_rel)?$',
          '同じ図面の置けた図郭との縮尺・回転・位置': r'^(mate.*|file_ds)$', '縮尺と回転の偏り': r'^(scale|ds|rot)(_rel)?$', '町丁目の範囲': r'^town_', '候補の中の順位・差': r'(_rel|_lead|^rank)$',
          'いまの点数': r'^(score|base|margin0|rank)(_rel|_lead)?$', '動いた距離': r'^move'}


def one(g):
    off = [i for i, n in enumerate(M.NAMES) if re.search(GROUPS[g], n)]
    T = [dict(s, X=np.where(np.isin(np.arange(s['X'].shape[1]), off), 0., s['X'])) for s in S]
    P = picks(T, [(a + b) / 2 for a, b in zip(oof(T, M.Linear), oof(T, M.Boost))]); P.sort(key=lambda x: -x['prob'])
    y, q = np.array([x['ok'] for x in P], float), np.clip([x['prob'] for x in P], 1e-6, 1 - 1e-6)
    return g, len(off), sum(x['ok'] for x in P), -float(np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))), summary(P[:120])


if __name__ == '__main__':
    S, _ = data(DEV, int(sys.argv[1]))
    print('外したまとまり,列数,選んだ候補が正しい図郭,対数損失,上位120図郭の正しい割合,上位120図郭の5m以内,同30m超')
    with get_context('fork').Pool(4) as pool:
        for g, n, ok, ll, r in pool.imap(one, GROUPS): print(f"{g},{n},{ok},{ll:.4f},{r['sheet_ok']:.3f},{r['within5']:.3f},{r['over30']:.4f}", flush=True)
