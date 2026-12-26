"""図面が実際と違う大きさで描かれているとき、筆の形を実際の大きさに直す。

登記所備付地図の任意座標系の図面には、実際の 2 倍や 0.6 倍の大きさのものがある。1 周目が探す縮尺は ±6% なので、
そのままでは正しい位置が候補に入らない。町字の面積を、公図の筆の面積の合計で割って、図面を何倍にすればよいかを決める。
図面（XML ファイル）の中では縮尺がほぼそろっているので、倍率は図面ごとに 1 つにする。ここで決まるのは 2 割ほどの幅を持つ
目安で、このあと scale_search.py が建物と道路に合わせて細かく決める。

使い方: python scale.py <city_code>（prepare.py のあとに、材料のあるディレクトリで実行する）
        python scale.py <city_code> <倍率の .pkl>（分けて計算した scale_search.py の結果を p.parquet に入れる）
p.parquet の lg を図面のままの大きさの factor 倍に直し、factor の列に倍率を残す
"""
import os, pickle, sys
import numpy as np, duckdb, shapely
from duckdb_extensions import import_extension
from core import load_towns, norm_town, proj

KEEP = (0.8, 1.25)  # 倍率がこの中の図面は直さない。面積から求めた倍率は 2 割ほどずれるので、1 倍の図面は図面のメートルを信じる


def town_ratio(town, area, known, real):
    """町字ごとの倍率 √((町字の面積 − 座標の付いた筆の面積) ÷ 任意座標系の筆の面積)。
    town・area は任意座標系の筆の町字と面積、known は町字ごとの座標の付いた筆の面積、real は町字の面積"""
    names, k = np.unique(town, return_inverse=True)
    drawn = np.bincount(k, area)
    left = np.array([real.get(t, 0) - known.get(t, 0) for t in names])
    # 座標の付いた筆でほぼ埋まる町字は、残りの面積の誤差が大きいので使わない
    ok = (left > 0.1 * np.array([real.get(t, np.inf) for t in names])) & (drawn > 0)
    return {t: float(np.sqrt(a / b)) for t, a, b, o in zip(names, left, drawn, ok) if o}


def file_factor(file, town, area, ratio):
    """図面ごとの倍率。筆の町字の倍率を、筆の面積で重みを付けて平均する（対数で）"""
    r = np.array([ratio.get(t, np.nan) for t in town])
    use = np.isfinite(r) & (area > 0)
    names, k = np.unique(file[use], return_inverse=True)
    f = np.exp(np.bincount(k, np.log(r[use]) * area[use]) / np.bincount(k, area[use]))
    return {n: 1.0 if KEEP[0] <= x <= KEEP[1] else float(x) for n, x in zip(names, f)}


def connect():
    c = duckdb.connect(config={"extension_directory": ".duckdb_extensions"})
    import_extension("spatial", con=c); c.load_extension("spatial")
    return c


def factors(c):
    """p.parquet に入っている図面ごとの倍率。まだ直していなければ空"""
    if "factor" not in [r[0] for r in c.sql("describe select * from 'p.parquet'").fetchall()]:
        return {}
    return dict(c.sql("select file, any_value(factor) from 'p.parquet' where lg is not null group by 1").fetchall())


def rescale(c, target):
    """筆の形を、図面のままの大きさの target 倍にする。何度実行しても同じ結果になる"""
    now = factors(c)
    c.sql("create or replace temp table f(file varchar, factor double, step double)")
    c.executemany("insert into f values (?, ?, ?)", [(k, v, v / now.get(k, 1.0)) for k, v in target.items()] or [("", 1.0, 1.0)])
    old = "coalesce(p.factor, 1)" if now else "1.0"
    c.sql(f"""copy (select p.* {'exclude (factor)' if now else ''} replace (case when p.lg is null or f.step is null or f.step = 1 then p.lg
          else st_aswkb(st_scale(st_geomfromwkb(p.lg), f.step, f.step)) end as lg), coalesce(f.factor, {old}) as factor
        from 'p.parquet' p left join f using (file)) to 'p.scaled.parquet'""")
    os.replace("p.scaled.parquet", "p.parquet")


def by_area(c, city):
    """町字の面積から求めた、図面ごとの倍率"""
    file, oaza, chome, lg = zip(*c.sql(f"""select file, oaza, chome, lg from 'p.parquet'
      where city_code = '{city}' and lg is not null""").fetchall())
    town = np.array([norm_town(o, ch) for o, ch in zip(oaza, chome)])
    area = shapely.area(shapely.from_wkb([bytes(g) for g in lg]))
    known = {}
    for o, ch, g in c.sql(f"""select oaza, chome, g from 'p.parquet' where city_code = '{city}' and lg is null and g is not null
        and not regexp_matches(coalesce(chiban, ''), '^(地区外|別図)')""").fetchall():
        t = norm_town(o, ch); known[t] = known.get(t, 0) + proj(shapely.from_wkb(bytes(g))).area
    real = {t: g.area for t, g in load_towns(c, city).items()}
    return file_factor(np.array(file), town, area, town_ratio(town, area, known, real))


if __name__ == "__main__":
    city, done = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None
    c = connect()
    if done or not factors(c):
        target = pickle.load(open(done, "rb")) if done else by_area(c, city)
        rescale(c, target)
        print("rescaled files", {k: round(v, 3) for k, v in target.items() if v != 1}, "of", len(factors(c)))
