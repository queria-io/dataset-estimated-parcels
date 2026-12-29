"""自治体の地番図（municipal_chiban）と、町名・地番で対応を付けて、答え（truth.parquet）を作る。

使い方: 作業ディレクトリ（p.parquet がある所）で python truth_by_name.py <city_code> [出力 .parquet]
公開データセット municipal_chibanzu に対応表がある市では、そちら（georef.py check）を使う。
町名と地番の組が、法務省の図面の側と地番図の側の両方で 1 つだけのときに対応を付ける。形や位置は対応付けに使わない。
"""
import os, re, sys, unicodedata, collections, duckdb, shapely, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'pipelines', 'georef'))
KANJI = {c: i for i, c in enumerate('〇一二三四五六七八九')}


def number(s):
    """漢数字（九十九まで）→ 数"""
    a, ten, b = s.partition('十')
    return (KANJI.get(a, 1) * 10 + KANJI.get(b, 0)) if ten else KANJI[a]


def town(s):
    """町名の表記をそろえる。市・区の名前、「大字」「字」、空白を除き、丁目と条を数字にする"""
    s = re.sub(r'\s', '', unicodedata.normalize('NFKC', s or ''))
    s = re.sub(r'([〇一二三四五六七八九十]+)(丁目|条)', lambda m: f'{number(m[1])}{m[2]}', s)
    s = re.sub(r'大字|小字|(?<=.)字|^字', '', s)
    return s.translate(str.maketrans('ヶケがガヵカノの之ツッ', 'ヶヶヶヶヶヶノノノツツ'))


def lot(s):
    """地番の表記をそろえる（1番2 → 1-2）"""
    s = re.sub(r'\s', '', unicodedata.normalize('NFKC', s or ''))
    return re.sub(r'番地?|の|[‐−–—ー]', '-', s).strip('-')


def once(pairs):
    """1 度だけ現れる名前 → 値"""
    d = collections.defaultdict(list)
    for k, v in pairs: d[k].append(v)
    return {k: v[0] for k, v in d.items() if len(v) == 1}


def municipal(city):
    """地番図の (町字, 地番, 形)。政令市は市のコードで入っているので、区の名前で始まる行だけを使う"""
    from georef import connect
    c = connect()
    c.sql("""ATTACH 'ducklake:https://data.queria.io/municipal_chiban/metadata.db' AS m
      (READ_ONLY, DATA_PATH 'https://data.queria.io/datasets/queria/municipal_chiban/tables/', OVERRIDE_DATA_PATH true)""")
    get = lambda code: c.execute('select 町字, 地番, 形状 from m.ods.parcel_numbers where substr(全国地方公共団体コード, 1, 5) = $1 and 形状 is not null and 地番 is not null', [code]).fetchall()
    return get(city)


def ward_free(rows, ward):
    """政令市の行から、区の行だけを取り出し、市と区の名前を除く。町字に区の名前を書かない市では、全部の行を使う"""
    return [(t.split(ward, 1)[1], n, g) for t, n, g in rows if t and ward in t[:len(ward) + 6]] or rows


def match(p, rows):
    """p: (file, fude_id, 大字, 丁目, 小字, 地番)。小字まで合う組を先に、無ければ大字と丁目で合う組を使う"""
    theirs = once(((town(t), lot(n)), g) for t, n, g in rows)
    full = once(((town(f"{o or ''}{ch or ''}{k or ''}"), lot(n)), (f, i)) for f, i, o, ch, k, n in p)
    short = once(((town(f"{o or ''}{ch or ''}"), lot(n)), (f, i)) for f, i, o, ch, k, n in p)
    out = {full[k]: theirs[k] for k in full.keys() & theirs.keys()}
    return {**{short[k]: theirs[k] for k in short.keys() & theirs.keys() if short[k] not in out}, **out}


def build(city, ward=None, code=None):
    rows = municipal(code or city); rows = ward_free(rows, ward) if ward else rows
    p = duckdb.sql(f"select file, fude_id, oaza, chome, koaza, chiban from 'p.parquet' where city_code = '{city}'").fetchall()
    pairs = match(p, rows); keys = list(pairs); g = shapely.centroid(np.array([shapely.from_wkt(pairs[k], on_invalid='ignore') for k in keys], dtype=object))
    return p, [(f, i, x, y) for (f, i), x, y in zip(keys, shapely.get_x(g), shapely.get_y(g)) if x == x]


if __name__ == '__main__':
    import pyarrow as pa, pyarrow.parquet as pq
    city, out = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'truth.parquet'
    code, ward = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else (None, None)
    p, t = build(city, ward, code)
    pq.write_table(pa.table({k: list(v) for k, v in zip(('file', 'fude_id', 'lng', 'lat'), zip(*t))}), out)
    print(city, '筆', len(p), '対応', len(t))
