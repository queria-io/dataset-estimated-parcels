"""いまの方法（p4.parquet）と新しい方法（<名前>.parquet）の、公開する確信ありの筆を、同じ標本で比べる。

使い方: python evaluate.py <図郭の枚数> <名前> <出力 .csv> <city_code>...
出力は図郭ごとの CSV と、市ごと・全体の数字（JSON）。割合の幅は、図郭を単位にしたブートストラップの 95% 区間。
"""
import sys, os, csv, json, subprocess, collections, numpy as np, duckdb
from shapely import wkb
from cities import GEOREF, workdir
from label import answers
from core import proj

SURE = "level in ('sheet', 'block', 'adjacent') and not hold"
COLS = ['city', 'file', 'sheet', 'parcels', 'old', 'new', 'added', 'lost'] + [f'{a}_{b}' for a in ('old', 'new', 'added') for b in ('n', '5', '30')]


def published(w, city, name):
    """公開する確信ありの筆 → (図郭, 平面座標の重心)。georef.py の truth と同じ範囲"""
    r = subprocess.run([sys.executable, os.path.join(GEOREF, 'evaluate.py'), city, f'{name}.parquet'], cwd=w, capture_output=True, text=True, check=True)
    far = json.loads(r.stdout)['anchors_far_blocks']
    return {(f, i): (s, proj(wkb.loads(bytes(g)).centroid).coords[0]) for f, i, s, g in
            duckdb.sql(f"select file, fude_id, sheet, geometry from '{w}/{name}.parquet' where {SURE} and geometry is not null and not list_contains({far}, block)").fetchall()}


def city_rows(city, sheets, name):
    w = workdir(city, sheets); ans, _ = answers(w)
    old, new = published(w, city, 'p4'), published(w, city, name)
    rows = collections.defaultdict(collections.Counter)
    for (f, i), s in ((k, s) for *k, s in duckdb.sql(f"select p.file, p.fude_id, coalesce(s.sheet, 'none') from '{w}/p.parquet' p left join '{w}/sheet_fude.parquet' s using (file, fude_id) where p.lg is not null").fetchall()):
        rows[(f, s)]['parcels'] += 1
    for tag, keys, src in [('old', old, old), ('new', new, new), ('added', new.keys() - old.keys(), new)]:
        for k in keys:
            r = rows[(k[0], src[k][0])]; r[tag] += 1
            if k in ans:
                e = np.hypot(*(np.array(src[k][1]) - ans[k])); r[f'{tag}_n'] += 1; r[f'{tag}_5'] += e <= 5; r[f'{tag}_30'] += e > 30
    for k in old.keys() - new.keys(): rows[(k[0], old[k][0])]['lost'] += 1
    return [dict(city=city, file=f, sheet=s, **{c: int(r[c]) for c in COLS[3:]}) for (f, s), r in sorted(rows.items())]


def numbers(rows, reps=2000):
    A = {c: np.array([r[c] for r in rows], float) for c in COLS[3:]}; n = len(rows)
    W = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), reps)

    def stat(f):
        x = f({k: v.sum() for k, v in A.items()}); b = f({k: W @ v for k, v in A.items()}); b = np.asarray(b, float)
        return dict(value=None if not np.isfinite(x) else round(float(x), 4), ci=[round(float(q), 4) for q in np.nanpercentile(b, [2.5, 97.5])] if np.isfinite(b).any() else None)
    with np.errstate(all='ignore'):
        rates = {f'{t}_{k}': stat(lambda s, t=t, k=k: s[f'{t}_{k}'] / s[f'{t}_n']) for t in ('old', 'new', 'added') for k in ('5', '30')}
        gain = stat(lambda s: (s['new'] - s['old']) / s['old'])
        diff = stat(lambda s: s['new_5'] / s['new_n'] - s['old_5'] / s['old_n'])
    return dict(**{k: int(v.sum()) for k, v in A.items()}, sheets=n, added_sheets=int((A['added'] > 0).sum()), added_sheets_checked=int((A['added_n'] > 0).sum()), gain=gain, diff5=diff, **{f'rate_{k}': v for k, v in rates.items()})


if __name__ == '__main__':
    sheets, name, out, *cities = sys.argv[1:]
    from multiprocessing import Pool
    with Pool(int(os.environ.get('PROCS', 4))) as pool:
        rows = [r for rs in pool.starmap(city_rows, [(c, int(sheets), name) for c in cities]) for r in rs]
    with open(out, 'w', newline='') as f:
        o = csv.DictWriter(f, COLS); o.writeheader(); o.writerows(rows)
    d = dict(all=numbers(rows), cities={c: numbers([r for r in rows if r['city'] == c]) for c in cities})
    json.dump(d, open(out.replace('.csv', '.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(d['all'], ensure_ascii=False))
