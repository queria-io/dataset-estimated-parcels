"""開発用の市で、1 市ずつ外して学習し、外した市で測る。

使い方: python dev.py <図郭の枚数>   → oof<枚数>.pkl（図郭ごとの、外した市での確率）と、下限ごとの表
"""
import sys, pickle, numpy as np
from cities import DEV, workdir
from label import labels, OK
import model as M


def data(cities, sheets):
    """答えのある図郭と、答えの足りない図郭（確率だけを出す）"""
    lab = {c: labels(workdir(c, sheets)) for c in cities}
    S = [dict(s, lab=[lab[s['city']][i] for i in s['index']]) for s in M.load(cities, sheets)]
    for s in S: s['X'] = M.matrix(s['rows']); s['new'] = s['rows'][0]['n_parcels']
    rest = [s for s in S if not s['lab'][0]]; S = [s for s in S if s['lab'][0]]
    for s in S:
        s['y'] = np.array([l['err'] <= OK for l in s['lab']]); s['share'] = np.array([l['within5'] / l['n_true'] for l in s['lab']])
    return S, rest


def oof(S, make, target='y', rest=()):
    """市ごとに外して学習し、その市の図郭の候補ごとの確率（target が share なら 5m 以内の割合）を返す"""
    A = [*S, *rest]; out = [None] * len(A)
    for c in sorted({s['city'] for s in S}):
        tr = [s for s in S if s['city'] != c]; m = make().fit([s['X'] for s in tr], [s[target] for s in tr])
        for i, s in enumerate(A):
            if s['city'] == c: out[i] = m.predict(s['X'])
    return out


def picks(S, probs):
    """図郭ごとの、選んだ候補と確率と、答えとの差"""
    out = []
    for s, p in zip(S, probs):
        k, q = M.choose(p, s['rows']); l = s['lab'][k]
        out.append(dict(city=s['city'], file=s['file'], sheet=s['sheet'], k=k, prob=q, ok=bool(s['y'][k]), first_ok=bool(s['y'][0]), any_ok=bool(s['y'].any()), parcels=s['new'], **l))
    return out


def summary(P):
    n = sum(x['n_true'] for x in P)
    return dict(sheets=len(P), parcels=sum(x['parcels'] for x in P), sheet_ok=sum(x['ok'] for x in P) / max(len(P), 1),
                within5=sum(x['within5'] for x in P) / max(n, 1), over30=sum(x['over30'] for x in P) / max(n, 1))


def table(P, cuts):
    for t in cuts:
        r = summary([x for x in P if x['prob'] >= t]); print(f"  >= {t:.2f}: 図郭 {r['sheets']:4d} 筆 {r['parcels']:6d} 正しい図郭 {r['sheet_ok']:.3f} 5m以内 {r['within5']:.3f} 30m超 {r['over30']:.3f}")


def baseline(S):
    """点数の 1 位をそのまま選び、次点との差（score_lead）で並べる"""
    i = M.NAMES.index('score_lead')
    return [np.r_[max(s['X'][0, i], 0), np.zeros(len(s['X']) - 1)] for s in S]


if __name__ == '__main__':
    n = int(sys.argv[1]); cities = [c for c in DEV if __import__('os').path.exists(workdir(c, n) + '/cands.pkl')]
    S, rest = data(cities, n)
    print(len(cities), '市', len(S), '図郭', sum(s['new'] for s in S), '筆; 1 位が正しい', sum(s['y'][0] for s in S), '; 候補に正解', sum(s['y'].any() for s in S))
    lin, boost, share = oof(S, M.Linear, rest=rest), oof(S, M.Boost, rest=rest), oof(S, M.Share, 'share', rest)
    both = [(a + b) / 2 for a, b in zip(lin, boost)]
    res = {'点数の差': baseline(S), '線形': lin, '勾配ブースティング': boost, '2 つの平均': both}
    res = {k: picks(S, v) for k, v in res.items()}
    for P in res.values():
        for x, q in zip(P, share): x['share'] = float(q[x['k']])
    for name, P in res.items():
        print(name, '選んだ候補が正しい図郭', sum(x['ok'] for x in P))
        table(P, [.02, .04, .06, .08, .1] if name == '点数の差' else [.3, .5, .6, .7, .8, .85, .9, .95])
    for t in (.6, .7, .75, .8, .85):
        print('2 つの平均で 5m 以内の割合の見込みも', t, '以上'); table([x for x in res['2 つの平均'] if x['share'] >= t], [.5, .7, .8, .9])
    # 答えの足りない図郭の、2 つの平均での選び方（通しの評価で足す）
    res['答えなし'] = [dict(city=s['city'], file=s['file'], sheet=s['sheet'], k=k, prob=q, share=float(h[k])) for s, p, h in zip(rest, both[len(S):], share[len(S):]) for k, q in [M.choose(p, s['rows'])]]
    pickle.dump(res, open(f'/home/user/work/oof{n}.pkl', 'wb'))
