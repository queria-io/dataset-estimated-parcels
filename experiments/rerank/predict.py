"""保存したモデルと config.json の下限で、図郭を選ぶ。答えは読まない。

使い方: python predict.py <図郭の枚数> <出力 .pkl> <city_code>...   → 選んだ図郭（apply_all.py に渡す）と、全部の図郭の確率（<出力>.all.pkl）
"""
import sys, os, json, glob, pickle, numpy as np, lightgbm as lgb
from cities import HERE, CONFIG
import model as M


def saved():
    d = json.load(open(f'{HERE}/models/linear.json')); lin, boost = M.Linear(), M.Boost()
    assert d['cols'] == lin.COLS
    for k in ('w', 'mu', 'sd', 'fill'): setattr(lin, k, np.array(d[k]))
    boost.m = [lgb.Booster(model_file=f) for f in sorted(glob.glob(f'{HERE}/models/boost*.txt'))]
    return lambda X: (lin.predict(X) + boost.predict(X)) / 2


def select(cities, sheets, prob):
    return [dict(city=s['city'], file=s['file'], sheet=s['sheet'], k=k, prob=q)
            for s in M.load(cities, sheets) for k, q in [M.choose(prob(M.matrix(s['rows'])), s['rows'])]]


if __name__ == '__main__':
    sheets, out, *cities = sys.argv[1:]
    P = select(cities, int(sheets), saved()); cut = json.load(open(CONFIG))['cut']
    pickle.dump(P, open(out.replace('.pkl', '.all.pkl'), 'wb')); pickle.dump([x for x in P if x['prob'] >= cut], open(out, 'wb'))
    print(len(P), '図郭のうち', sum(x['prob'] >= cut for x in P), '図郭を選んだ')
