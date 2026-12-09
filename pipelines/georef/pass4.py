"""4 周目: 図郭の並びの縮尺も含めて置き直した図面全体の変換（coarse2）から、確信の無い図郭を始め直す。
図郭そのものの縮尺は 1.04 前後（公図は実際より小さく描かれている）なので、図郭の中心だけ図面全体の変換で決める。"""
import sys, os, hashlib, pickle, numpy as np, shapely
from multiprocessing import Pool
from core import *
import pass2 as P2
city, chk, out, init = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
PF = {f: v[0] for f, v in pickle.load(open(init, 'rb')).items()}
res = pickle.load(open(chk, 'rb'))['res']
jobs = []
for r in res:
    if r['conf'] or r.get('estimate') or any(b['conf'] for b in r['blocks']) or r['file'] not in PF: continue
    gs = np.array([P2.geo[(r['file'], i)] for i in r['ids']], dtype=object)
    cu = np.array(shapely.union_all(list(gs)).centroid.coords[0])
    pf = PF[r['file']]
    p0 = np.array([1.04, pf[1], 0, 0.0]); p0[2:] = apply(pf, cu[None])[0] - apply(p0, cu[None])[0]
    if np.linalg.norm(apply(p0, cu[None]) - apply(r['p'], cu[None])) < 15: continue
    jobs.append((r['file'], r['sheet'], [p0], r['ids'], gs))
if __name__ == '__main__':
    d = out + '.d'; os.makedirs(d, exist_ok=True)
    key = lambda s: os.path.join(d, hashlib.md5(s.encode()).hexdigest() + '.pkl')
    todo = [j for j in jobs if not os.path.exists(key(j[1]))]
    print(len(jobs), 'sheets;', len(todo), 'todo', flush=True)
    with Pool(int(os.environ.get('PROCS', 4))) as pool:
        for r in pool.imap_unordered(P2.run, todo, chunksize=1):
            pickle.dump(r, open(key(r['sheet']), 'wb'))
    new = {j[1]: pickle.load(open(key(j[1]), 'rb')) for j in jobs}
    merged = [new[r['sheet']] if r['sheet'] in new and new[r['sheet']].get('ok') else r for r in res]
    pickle.dump(merged, open(out, 'wb'))
