"""候補に、答えとの差を付ける。特徴量（cands.pkl）には足さず、別の表（labels）で返す。答えを読むのは、このファイルと evaluate.py だけ。"""
import os, pickle, functools, numpy as np, duckdb
from shapely import wkb
from cities import GEOREF, allow_truth
import sys
sys.path.insert(0, GEOREF)
from core import TO_XY, apply

MIN_TRUTH = 5   # 答えのある筆がこれより少ない図郭は使わない
OK = 5          # 筆の重心と答えとの差の中央値（m）がこれ以下なら正解


@functools.lru_cache(maxsize=2)
def answers(w):
    allow_truth(os.path.basename(w).split('-')[0])
    q = lambda sql: duckdb.sql(sql).fetchall()
    a = q(f"select file, fude_id, lng, lat from '{w}/truth.parquet'")
    ans = {(f, i): xy for (f, i, _, _), xy in zip(a, np.column_stack(TO_XY.transform([x[2] for x in a], [x[3] for x in a])))} if a else {}
    geo = {(f, i): wkb.loads(bytes(g)).centroid.coords[0] for f, i, g in q(f"select file, fude_id, lg from '{w}/p.parquet' where lg is not null") if (f, i) in ans}
    return ans, geo


def labels(w):
    """候補ごとの dict（n_true・err・within5・over30）。答えの足りない図郭は None"""
    ans, geo = answers(w)
    ids = {(r['file'], r['sheet']): r['ids'] for r in pickle.load(open(f'{w}/p4.parquet.chk.pkl', 'rb'))['res']}

    def one(x):
        keys = [(x['file'], i) for i in ids[(x['file'], x['sheet'])] if (x['file'], i) in ans]
        if len(keys) < MIN_TRUTH: return None
        e = np.linalg.norm(apply(x['p'], np.array([geo[k] for k in keys])) - np.array([ans[k] for k in keys]), axis=1)
        return dict(n_true=len(keys), err=float(np.median(e)), within5=int((e <= 5).sum()), over30=int((e > 30).sum()))
    return [one(x) for x in pickle.load(open(f'{w}/cands.pkl', 'rb'))]
