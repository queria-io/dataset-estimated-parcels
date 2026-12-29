"""標本を、いまの方法で最後まで回す。見直し（recheck.py）は元のコードのまま動かし、途中の候補の一覧（compare の結果）を found.pkl に残す。

使い方: python sample.py <city_code> <図郭の枚数> [並列数]
答え合わせの数字は report.json に書くだけで、画面に出さない。
"""
import glob, os, sys, pickle, time, types, subprocess
from cities import GEOREF, WORK, workdir

city, sheets, procs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1


def recheck():
    """作業ディレクトリの中で recheck.py を動かし、Pool.map の入力と結果を found.pkl に残す"""
    import multiprocessing, runpy
    real = multiprocessing.get_context

    class Pool:
        def __init__(self, n): self.pool = real('fork').Pool(n)
        def __enter__(self): return self
        def __exit__(self, *a): self.pool.terminate()
        def map(self, f, jobs, chunksize=1):
            out = self.pool.map(f, jobs, chunksize=chunksize)
            pickle.dump(dict(jobs=jobs, result=out), open('found.pkl', 'wb'))
            return out

    multiprocessing.get_context = lambda m: types.SimpleNamespace(Pool=Pool)
    sys.path.insert(0, GEOREF)
    sys.argv = ['recheck.py', city, 'before.parquet', 'recheck.pkl']
    runpy.run_path(os.path.join(GEOREF, 'recheck.py'), run_name='__main__')


def seed(w):
    """枚数の少ない標本で済んだ図郭の計算を使い回す。どの周も図面ごとに独立で、少ない標本の図面は多い標本に必ず入る"""
    for small in glob.glob(os.path.join(WORK, f'{city}-s*')):
        if int(small.rsplit('-s', 1)[1]) >= sheets or not os.path.exists(os.path.join(small, 'p4.pkl')): continue
        for d in glob.glob(os.path.join(small, 'p*.pkl.d')):
            to = os.path.join(w, os.path.basename(d)); os.makedirs(to, exist_ok=True)
            for f in os.listdir(d):
                if not os.path.exists(os.path.join(to, f)): os.link(os.path.join(d, f), os.path.join(to, f))


if __name__ == '__main__':
    if os.environ.get('RECHECK_ONLY'):
        recheck(); sys.exit()
    sys.path.insert(0, GEOREF)
    os.environ['WORK'] = WORK
    import georef as G
    base, w = os.path.join(WORK, city), workdir(city, sheets)
    a = types.SimpleNamespace(city=city, sheets=sheets, work=WORK, dir=None, out=None, procs=procs)
    G.subset_dir(base, w, G.pick(base, sheets))
    seed(w)
    t0 = time.time()
    G.advance(a, w, 'before.parquet')
    t1 = time.time()
    if not os.path.exists(os.path.join(w, 'found.pkl')):
        with open(os.path.join(w, 'recheck.pkl.log'), 'w') as log:
            subprocess.run([sys.executable, os.path.abspath(__file__), city, str(sheets)], cwd=w, check=True, stdout=log, stderr=log,
                           env={**os.environ, 'RECHECK_ONLY': '1', 'PROCS': str(procs)})
    t2 = time.time()
    G.advance(a, w)
    if not os.path.exists(os.path.join(w, 'seconds')):
        open(os.path.join(w, 'seconds'), 'w').write(str(int(time.time() - t0)))
        open(os.path.join(w, 'seconds.csv'), 'w').write(f'{t1 - t0:.0f},{t2 - t1:.0f},{time.time() - t2:.0f}\n')
    G.report(a)
    print(city, sheets, 'done', int(time.time() - t0), 's', flush=True)
