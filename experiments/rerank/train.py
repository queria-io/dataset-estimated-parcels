"""開発用の市すべてで学習し、モデルを models/ に保存する。使い方: python train.py <図郭の枚数>"""
import sys, os, json, numpy as np
from cities import DEV, HERE
from dev import data
import model as M

if __name__ == '__main__':
    S, _ = data(DEV, int(sys.argv[1])); X, y = [s['X'] for s in S], [s['y'] for s in S]
    out = os.path.join(HERE, 'models'); os.makedirs(out, exist_ok=True)
    lin, boost = M.Linear().fit(X, y), M.Boost().fit(X, y)
    json.dump(dict(cols=lin.COLS, **{k: getattr(lin, k).tolist() for k in ('w', 'mu', 'sd', 'fill')}), open(f'{out}/linear.json', 'w'), indent=1)
    for i, m in enumerate(boost.m): m.save_model(f'{out}/boost{i}.txt')
    print(len(S), '図郭', sum(map(len, y)), '候補で学習')
