"""features.csv から pipelines/georef/spring_model.json を作る。

使い方: python train.py          1 市ずつ外した評価の表を出す
        python train.py --write  そのうえで、全部の市で学習したモデルを書く

正解は、答えと比べた筆のうち 5m 以内が 80% 以上、30m 超が 1% 以下の図郭。答えと比べた筆が 5 未満の図郭は、正解かどうか分からないので使わない。
下限（threshold）は、1 市ずつ外した評価で、足す筆の 5m 以内が 90% 以上、30m 超が 1% 以下になる下限（0.50〜0.80 を 0.05 刻み）の真ん中。
"""
import csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', '..', 'pipelines', 'georef', 'spring_model.json')
FEATURES = ['w_sc', 'mean_d', 'margin_hyp', 'margin_indep', 'over', 'touch', 'road', 'fill', 'fill_iqr', 'used', 'v_area', 'n_blocks', 'isj_gap', 'has_isj']
L2, MAX_OVER, MIN_CHECKED = 2.0, 0.1, 5
CUTS = [round(0.5 + 0.05 * k, 2) for k in range(7)]

sigmoid = lambda z: 1 / (1 + np.exp(-np.clip(z, -20, 20)))
design = lambda X, mean, std: np.column_stack([np.ones(len(X)), (X - mean) / std])


def fit(X, y):
    mean, std = X.mean(0), np.maximum(X.std(0), 1e-6)
    A, w, ridge = design(X, mean, std), np.zeros(X.shape[1] + 1), np.diag([0.0] + [L2] * X.shape[1])
    for _ in range(20):
        p = sigmoid(A @ w)
        w = w - np.linalg.solve(A.T @ (A * (p * (1 - p))[:, None]) + ridge, A.T @ (p - y) + ridge @ w)
    return mean, std, w


def main():
    rows = [r for r in csv.DictReader(open(os.path.join(HERE, 'features.csv'))) if int(r['checked']) >= MIN_CHECKED]
    col = lambda k: np.array([float(r[k]) for r in rows])
    X, city = np.column_stack([col(k) for k in FEATURES]), np.array([r['city'] for r in rows])
    n, near, far = col('checked'), col('within5'), col('over30')
    y = ((near / n >= 0.8) & (far / n <= 0.01)).astype(float)
    prob = np.zeros(len(rows))
    for c in np.unique(city):
        mean, std, w = fit(X[city != c], y[city != c])
        prob[city == c] = sigmoid(design(X[city == c], mean, std) @ w)
    print(f'{len(rows)} 図郭、正解 {int(y.sum())}、{len(np.unique(city))} 市\n下限 図郭 正解 筆 5m以内 30m超')
    good = []
    for cut in CUTS:
        k = (prob >= cut) & (col('over') <= MAX_OVER)
        if not k.any(): continue
        a, b = near[k].sum() / n[k].sum(), far[k].sum() / n[k].sum()
        good += [cut] if a >= 0.9 and b <= 0.01 else []
        print(f'{cut:.2f} {k.sum()} {int(y[k].sum())} {int(col("parcels")[k].sum())} {a:.1%} {b:.2%}')
    print('条件を満たす下限', good)
    if '--write' in sys.argv and good:
        mean, std, w = fit(X, y)
        r6 = lambda v: [round(float(x), 6) for x in v]
        json.dump(dict(features=FEATURES, mean=r6(mean), std=r6(std), intercept=r6(w)[0], weights=r6(w)[1:], threshold=good[len(good) // 2],
                       max_over=MAX_OVER, trained_on=sorted(set(city.tolist())), n_samples=len(rows), n_positive=int(y.sum())), open(OUT, 'w'), indent=2)


main()
