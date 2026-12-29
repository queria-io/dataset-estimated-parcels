"""下限の決め方の入れ子の確認。1 市を外し、残りの市だけで「4 つの条件を満たす下限の範囲の真ん中」を決め、外した市に当てる。

使い方: python nested.py <図郭の枚数>   （先に cuts.sh で dev<枚数>-cut<下限>.csv を作る）
"""
import sys, csv, numpy as np
from cities import WORK
from evaluate import COLS, numbers

CUTS = ['0.7', '0.75', '0.8', '0.85', '0.9', '0.95']


def passes(rows):
    s = {c: sum(r[c] for r in rows) for c in COLS[3:]}
    return (s['new'] >= 1.1 * s['old'], s['added_5'] >= .9 * s['added_n'], s['added_30'] <= .01 * s['added_n'],
            s['new_5'] / s['new_n'] - s['old_5'] / s['old_n'] >= -.01)


def middle(ok):
    return ok[len(ok) // 2] if ok else None


if __name__ == '__main__':
    T = {t: [{k: v if k in COLS[:3] else int(v) for k, v in r.items()} for r in csv.DictReader(open(f'{WORK}/dev{sys.argv[1]}-cut{t}.csv'))] for t in CUTS}
    for t in CUTS: print(t, passes(T[t]))
    good = lambda skip=None: [t for t in CUTS if all(passes([r for r in T[t] if r['city'] != skip]))]
    print('全市で決めた下限', middle(good()))
    picked = {c: middle(good(c)) for c in sorted({r['city'] for r in T[CUTS[0]]})}; print('1 市を外して決めた下限', picked)
    rows = [r for c, t in picked.items() for r in T[t or '0.95'] if r['city'] == c]
    print('外した市での合計', passes(rows), numbers(rows))
