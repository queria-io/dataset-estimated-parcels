"""3 周目: 地価公示の地番つきの地点を手がかりに、確信の無い図郭を置き直す。
地点を含むはずの筆の重心を地点に置いた変換から始め、小さい範囲で探す。"""
import sys, os, re, json, hashlib, pickle, numpy as np, duckdb, shapely
from multiprocessing import Pool
from shapely import wkb
from core import *; import pass2 as P2
city, chk, out = sys.argv[1], sys.argv[2], sys.argv[3]
c = duckdb.connect()
K = '〇一二三四五六七八九'
z2h = lambda s: s.translate(str.maketrans('０１２３４５６７８９', '0123456789'))
def parse(loc):
    m = re.match(r'(.+?)([０-９]+|[一二三四五六七八九])丁目([０-９]+)番([０-９]+)', loc) or re.match(r'(.+?)()([０-９]+)番([０-９]+)', loc)
    if not m: return None
    o, ch, b, g = m.groups()
    return re.sub(r'^大字', '', o).replace('ヶ', 'ケ'), str(K.index(ch)) if ch and ch in K else z2h(ch), f'{int(z2h(b))}-{int(z2h(g))}'
anc = {}
for cc, loc, lng, lat in json.load(open('anchors.json')):
    k = parse(loc)
    if k and cc == city[:5]: anc[k] = proj(shapely.Point(lng, lat))
key2id = {}
for f, i, o, ch, cb in c.sql(f"select file, fude_id, oaza, chome, chiban from 'p.parquet' where city_code='{city}'").fetchall():
    k = (re.sub(r'^大字', '', o or '').replace('ヶ', 'ケ'), z2h((ch or '').replace('丁目', '')), cb)
    if k in anc: key2id[(f, i)] = anc[k]
res = pickle.load(open(chk, 'rb'))['res']
geo = P2.geo if P2.city == city else None
jobs = []
for r in res:
    if r['conf'] or r.get('estimate') or any(b['conf'] for b in r['blocks']): continue
    hits = [(i, key2id[(r['file'], i)]) for i in r['ids'] if (r['file'], i) in key2id]
    if not hits: continue
    gs = np.array([geo.get((r['file'], i), shapely.Point(0,0)) for i in r['ids']], dtype=object)
    p0s = []
    for i, pt in hits:
        cu = np.array(geo[(r['file'], i)].centroid.coords[0])
        s, th, _, _ = r['p']; x0 = apply((s, th, 0, 0), cu[None])[0]
        p0s.append(np.array([s, th, pt.x - x0[0], pt.y - x0[1]]))
    jobs.append((r['file'], r['sheet'], p0s, r['ids'], gs))

if __name__ == '__main__':
    d = out + '.d'; os.makedirs(d, exist_ok=True)
    key = lambda s: os.path.join(d, hashlib.md5(s.encode()).hexdigest() + '.pkl')
    todo = [j for j in jobs if not os.path.exists(key(j[1]))]
    print(len(key2id), 'anchor parcels;', len(jobs), 'sheets;', len(todo), 'todo', flush=True)
    with Pool(int(os.environ.get('PROCS', 4))) as pool:
        for r in pool.imap_unordered(P2.run, todo, chunksize=1):
            pickle.dump(r, open(key(r['sheet']), 'wb'))
    new = {j[1]: pickle.load(open(key(j[1]), 'rb')) for j in jobs}
    merged = [new[r['sheet']] if r['sheet'] in new and new[r['sheet']].get('ok') else r for r in res]
    pickle.dump(merged, open(out, 'wb'))
