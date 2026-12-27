"""開発用の市で、1 市ずつ外して学習し、外した市で測る。

使い方: python dev.py <図郭の枚数>   → oof.pkl（図郭ごとの、外した市での確率）と、下限ごとの表
"""
import sys, pickle, numpy as np
from cities import DEV, workdir
from label import labels, OK
import model as M


def data(cities, sheets):
    lab = {c: labels(workdir(c, sheets)) for c in cities}
    S = [dict(s, lab=[lab[s['city']][i] for i in s['index']]) for s in M.load(cities, sheets)]
    S = [s for s in S if s['lab'][0]]
    for s in S:
        s['X'] = M.matrix(s['rows']); s['y'] = np.array([l['err'] <= OK for l in s['lab']]); s['new'] = s['rows'][0]['n_parcels']
    return S


def oof(S, make):
    """市ごとに外して学習し、その市の図郭の候補ごとの確率を返す"""
    out = [None] * len(S)
    for c in sorted({s['city'] for s in S}):
        tr = [s for s in S if s['city'] != c]; m = make().fit([s['X'] for s in tr], [s['y'] for s in tr])
        for i, s in enumerate(S):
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
    S = data(cities, n)
    print(len(cities), '市', len(S), '図郭', sum(s['new'] for s in S), '筆; 1 位が正しい', sum(s['y'][0] for s in S), '; 候補に正解', sum(s['y'].any() for s in S))
    res = {}
    for name, f in [('点数の差', lambda: baseline(S)), ('線形', lambda: oof(S, M.Linear)), ('勾配ブースティング', lambda: oof(S, M.Boost))]:
        res[name] = picks(S, f()); print(name, '選んだ候補が正しい図郭', sum(x['ok'] for x in res[name]))
        table(res[name], [.02, .04, .06, .08, .1] if name == '点数の差' else [.3, .5, .6, .7, .8, .85, .9, .95])
    pickle.dump(res, open('/home/user/work/oof.pkl', 'wb'))
