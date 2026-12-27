"""選んだ図郭を、いまの方法の結果に足して、筆の結果を作り直す（公開の検査・位置の直しは元の analyze.py のまま）。

使い方: 作業ディレクトリで python apply_model.py <city_code> <選んだ図郭 .pkl> <名前>   → <名前>.parquet
選んだ図郭は [dict(file, sheet, p, p0, prob)]。すでに置いた筆と重なる図郭は、recheck.py の add と同じ条件で除く。
"""
import os, sys, pickle, subprocess
from cities import GEOREF
sys.path.insert(0, GEOREF)
city, chosen, name = sys.argv[1:4]
sys.argv = ['recheck.py', city, 'p4.parquet', 'x']
import recheck as R

if __name__ == '__main__':
    pick = {(x['file'], x['sheet']): x for x in pickle.load(open(chosen, 'rb'))}
    was = R.published()
    for r in R.res: r['was'] = {i for i in r['ids'] if (r['file'], i) in was}
    add = [(x['prob'], r, dict(p=x['p'], p0=x['p0'])) for r in R.res if (x := pick.get((r['file'], r['sheet'])))]
    R.add(add, {k: v[2] for k, v in was.items()})
    pickle.dump(R.res, open(f'{name}.pkl', 'wb'))
    subprocess.run([sys.executable, os.path.join(GEOREF, 'analyze.py'), f'{name}.pkl', city, f'{name}.parquet', 'town', 'adjust', 'part'], check=True)
