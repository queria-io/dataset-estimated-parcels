"""選んだ図郭の一覧を市ごとに分け、apply_model.py に渡す。

使い方: python apply_all.py <図郭の枚数> <選んだ図郭 .pkl> <名前> <city_code>...
選んだ図郭は [dict(city, file, sheet, k, prob)]。k は cands.pkl の、その図郭の中の候補の番号。
"""
import sys, os, pickle, subprocess
from multiprocessing.pool import ThreadPool
from cities import HERE, workdir
import model as M


def one(city, sheets, picks, name):
    w = workdir(city, sheets); rows = {(s['file'], s['sheet']): s['rows'] for s in M.load([city], sheets)}
    chosen = [dict(file=x['file'], sheet=x['sheet'], prob=x['prob'], **{c: rows[(x['file'], x['sheet'])][x['k']][c] for c in ('p', 'p0')}) for x in picks]
    pickle.dump(chosen, open(f'{w}/{name}.chosen.pkl', 'wb'))
    r = subprocess.run([sys.executable, f'{HERE}/apply_model.py', city, f'{name}.chosen.pkl', name], cwd=w, capture_output=True, text=True)
    if r.returncode: raise RuntimeError(f'{city}: {r.stderr[-2000:]}')


if __name__ == '__main__':
    sheets, src, name, *cities = sys.argv[1:]
    P = pickle.load(open(src, 'rb'))
    with ThreadPool(int(os.environ.get('PROCS', 4))) as pool:
        pool.starmap(one, [(c, int(sheets), [x for x in P if x['city'] == c], name) for c in cities])
