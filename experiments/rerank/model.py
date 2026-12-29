"""特徴量の表と、候補を選び直すモデル 2 つ（線形・勾配ブースティング）。どちらも、候補ごとの「正しい確率」を返す。"""
import pickle, os, numpy as np, lightgbm as lgb
from scipy.optimize import minimize
from cities import workdir

CUES = ['v', 'isj', 'road', 'gap', 'touch', 'over', 'base', 'score', 'count_share', 'move', 'scale', 'ds', 'rot', 'near25', 'town_in', 'town_d',
        'mate_ds', 'mate_dth', 'mate_off', 'mate_near', 'file_ds', 'nb', 'v_big', 'v_area', 'sharp', 'peak', 'z', 'lift', 'chance_max', 'in_gap',
        'used', 'used_area', 'one_each', 'fill', 'fill_iqr', 'block_min', 'block_sd', 'block_mean']
SHEET = ['n_groups', 'n_parcels', 'n_points', 'size', 'parcel_area', 'blocks', 'margin0', 'mates', 'block_n']
# 図郭の中の最大（over・isj などは最小）との差をとる手がかり
HIGH = ['v', 'road', 'gap', 'touch', 'base', 'score', 'count_share', 'town_in', 'v_big', 'v_area', 'sharp', 'peak', 'z', 'lift', 'used', 'used_area', 'block_mean', 'block_min']
LOW = ['isj', 'over', 'move', 'ds', 'rot', 'town_d', 'mate_off', 'mate_ds', 'mate_dth', 'in_gap']
NAMES = CUES + SHEET + [f'{c}_rel' for c in HIGH + LOW] + [f'{c}_lead' for c in ('score', 'v', 'z', 'lift')] + ['rank']
MINB, SCALE = 25, (0.97, 1.06)   # analyze.py と同じ。これを外れる候補は、選んでも確信ありにならない


def load(cities, sheets):
    """市ごとの候補の表を、図郭ごとの一覧にする"""
    out = []
    for c in cities:
        rows = pickle.load(open(os.path.join(workdir(c, sheets), 'cands.pkl'), 'rb')); by = {}
        for i, x in enumerate(rows): by.setdefault((x['file'], str(x['sheet'])), []).append((i, x))
        out += [dict(city=c, file=f, sheet=s, index=[i for i, _ in v], rows=[x for _, x in v]) for (f, s), v in by.items()]
    return out


def matrix(rows):
    """図郭 1 枚の候補の特徴量。市区町村コード・緯度経度・ファイル名・置き方そのもの（ずらし）は入れない"""
    col = lambda c: np.array([x.get(c, np.nan) for x in rows], float)
    raw = {c: col(c) for c in CUES}; n = len(rows)
    best = lambda f, a: f(a) if np.isfinite(a).any() else np.nan
    rel = [raw[c] - best(np.nanmax, raw[c]) for c in HIGH] + [raw[c] - best(np.nanmin, raw[c]) for c in LOW]

    def lead(a):
        """ほかの候補の最高との差。候補が 1 つなら 1"""
        if n < 2: return np.ones(1)
        return np.array([a[i] - (best(np.nanmax, np.delete(a, i))) for i in range(n)])
    return np.column_stack([*raw.values(), *(np.full(n, float(rows[0].get(c, np.nan))) for c in SHEET), *rel,
                            *(lead(raw[c]) for c in ('score', 'v', 'z', 'lift')), np.arange(n)])


def adoptable(rows):
    return np.array([x['near25'] >= MINB and SCALE[0] <= x['scale'] <= SCALE[1] for x in rows])


class Linear:
    """候補と「どれも正しくない」の中から 1 つを選ぶ確率を、特徴量の重み付きの和の softmax で表す"""
    COLS = ['v', 'isj', 'road', 'gap', 'touch', 'over', 'z', 'lift', 'sharp', 'v_big', 'used', 'ds', 'rot', 'move', 'town_in', 'town_d', 'in_gap',
            'mate_ds', 'mate_dth', 'mate_off', 'mates', 'n_points', 'n_parcels', 'nb', 'block_sd', 'count_share', 'score_lead', 'lift_lead', 'score_rel', 'lift_rel']

    def __init__(self, l2=3.0): self.l2 = l2

    def prep(self, X):
        X = X[:, [NAMES.index(c) for c in self.COLS]].copy()
        for k, c in enumerate(self.COLS):
            if c in ('isj', 'move', 'town_d', 'mate_off', 'mates', 'n_points', 'n_parcels', 'nb'): X[:, k] = np.log1p(np.maximum(X[:, k], 0))
        return X

    def fit(self, Xs, ys):
        A = [self.prep(X) for X in Xs]; Z = np.vstack(A)
        self.fill = np.nan_to_num(np.nanmedian(Z, 0)); Z = np.where(np.isnan(Z), self.fill, Z); self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-9
        Z = np.c_[(Z - self.mu) / self.sd, np.ones(len(Z))]
        g = np.repeat(np.arange(len(Xs)), [len(x) for x in Xs]); y = np.concatenate(ys).astype(float); m = len(Xs); none = np.bincount(g, y, m) == 0

        def f(w):
            u = Z @ w; top = np.maximum(np.full(m, 0.), np.maximum.reduceat(u, np.r_[0, np.flatnonzero(np.diff(g)) + 1]))
            e = np.exp(u - top[g]); s = np.bincount(g, e, m) + np.exp(-top); p = e / s[g]
            hit = np.where(none, np.exp(-top), np.bincount(g, e * y, m)); q = np.where(none[g], 0, e * y / np.maximum(hit[g], 1e-300))
            r = np.r_[w[:-1], 0] * self.l2
            return -np.log(np.maximum(hit, 1e-300) / s).sum() + .5 * r @ w, Z.T @ (p - q) + r
        self.w = minimize(f, np.zeros(Z.shape[1]), jac=True, method='L-BFGS-B', options=dict(maxiter=500)).x
        return self

    def predict(self, X):
        Z = self.prep(X); Z = (np.where(np.isnan(Z), self.fill, Z) - self.mu) / self.sd
        u = np.r_[np.c_[Z, np.ones(len(Z))] @ self.w, 0]; e = np.exp(u - u.max())
        return (e / e.sum())[:-1]


class Boost:
    """候補ごとに、正しいかどうかを当てる勾配ブースティング。種を変えた 5 個の平均"""
    P = dict(objective='binary', learning_rate=.03, num_leaves=7, min_data_in_leaf=20, feature_fraction=.5, bagging_fraction=.7, bagging_freq=1,
             lambda_l2=5., verbose=-1, num_threads=1, deterministic=True)

    def __init__(self, rounds=250, seeds=5): self.rounds, self.seeds = rounds, seeds

    def fit(self, Xs, ys):
        X, y = np.vstack(Xs), np.concatenate(ys).astype(int)
        self.m = [lgb.train({**self.P, 'seed': s}, lgb.Dataset(X, y, feature_name=NAMES), self.rounds) for s in range(self.seeds)]
        return self

    def predict(self, X): return np.mean([m.predict(X) for m in self.m], 0)


class Share(Boost):
    """候補ごとに、5m 以内に入る筆の割合を当てる勾配ブースティング。図郭の置き方は正しくても、図面のゆがみで外れる筆の多さを見る"""
    P = {**Boost.P, 'objective': 'cross_entropy'}

    def fit(self, Xs, ys):
        X, y = np.vstack(Xs), np.concatenate(ys).astype(float)
        self.m = [lgb.train({**self.P, 'seed': s}, lgb.Dataset(X, y, feature_name=NAMES), self.rounds) for s in range(self.seeds)]
        return self


def choose(prob, rows):
    """いちばん確率の高い候補の番号と、その確率。確信ありにできない候補が 1 位なら確率 0"""
    k = int(np.argmax(prob))
    return k, float(prob[k]) if adoptable(rows)[k] else 0.
