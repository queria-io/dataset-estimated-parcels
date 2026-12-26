"""位置合わせを 1 本のコマンドで動かす。どのコマンドも、結果を 1 つの JSON で標準出力に出す。

  georef.py check   <city_code>                 材料を集め、どこまで置けそうかを数える（計算はしない）
  georef.py run     <city_code> [--sheets N]    位置合わせを回す。--sheets を付けると図郭 N 枚ほどの標本だけ
  georef.py run     <city_code> --files <一覧>  1 行に 1 つ書いた図面（XML ファイルの名前）だけを回す。WORK/<city_code>-f に置く
  georef.py status  <city_code> [--sheets N]    回している途中の進み具合
  georef.py report  <city_code> [--sheets N]    結果の数字、置けなかった理由、地番図との答え合わせ、公開の基準
  georef.py compare <変える前の WORK> <変えた後の WORK>   同じ標本の report を比べ、採るかどうかを出す

大きい市区町村は、図面で n 個に分けて別々の機械で計算し、あとで 1 つにまとめられる（どの周も図面ごとに独立している）。
  georef.py run     <city_code> --shard i/n --out <DIR>    n 個に分けた i 番目だけを回し、周ごとの結果を DIR に置く
  georef.py merge   <city_code> --parts <DIR> [--out ..]   n 個の結果をまとめ、分けずに回したときと同じ結果と report を作る
  georef.py plan    [--cities "a b"] [--have '<JSON>']     計算する市区町村と分け方を出す（targets.csv の筆の数から決める）

作業ディレクトリは WORK/<city_code>（標本は WORK/<city_code>-s<N>）。WORK の既定は ~/.cache/estimated-parcels/work。
途中で止まっても、同じコマンドで続きから進む。読み方は README.md（このディレクトリ）にある。
"""
import argparse, csv, glob, hashlib, json, os, pickle, shutil, subprocess, sys, time

from gate import judge

S = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("WORK", os.path.expanduser("~/.cache/estimated-parcels/work"))
MATERIALS = ["p.parquet", "town.parquet", "sa.parquet", "b.parquet", "r.parquet", "isj.parquet",
             "sheet.parquet", "sheet_fude.parquet", "anchors.json"]
PASSES = ["p1", "p2", "p3", "p4"]
MIN_BUILDINGS = 25  # analyze.py の MINB と同じ
TRUTH = "municipal_chibanzu"  # 自治体の地番図と筆 ID で対応が付いた区画（Queria の公開データセット）
CPU_MIN_PER_PARCEL = 0.007  # 目安。国立市 3.6 万筆が 4 並列で 1 時間ほど
SHARD_PARCELS = 60000  # 分けるときの 1 個あたりの筆の数の目安。4 並列で 2 時間ほど
PARTS = ["scale.pkl", "p1.pkl", "p2.pkl", "p3.pkl", "coarse2.pkl", "p4.pkl"]  # 図面ごとに独立している段。残りは市区町村全体でやる


def say(*a):
    print(*a, file=sys.stderr, flush=True)


def emit(d):
    print(json.dumps(d, ensure_ascii=False))
    return d


def py(script, *args, cwd, log=None, env=None, tries=1):
    """このディレクトリのスクリプトを作業ディレクトリで動かす。log があれば出力をそこへ書く。失敗したら 1 分おいて tries 回まで試す"""
    cmd = [sys.executable, os.path.join(S, script), *map(str, args)]
    for k in range(tries):
        out = open(os.path.join(cwd, log), "w") if log else subprocess.PIPE
        r = subprocess.run(cmd, cwd=cwd, env={**os.environ, **(env or {})}, stdout=out, stderr=subprocess.STDOUT, text=True)
        if not r.returncode or k == tries - 1:
            break
        say(f"{script}: failed, retry {k + 1}")
        time.sleep(60)
    if r.returncode:
        tail = open(os.path.join(cwd, log)).read()[-1500:] if log else r.stdout[-1500:]
        emit(dict(error=f"{script} failed", log=log and os.path.join(cwd, log), tail=tail))
        sys.exit(1)
    return r.stdout


def workdir(city, sheets, root=None):
    return os.path.join(root or ROOT, f"{city}-s{sheets}" if sheets else city)


def connect():
    import duckdb
    from duckdb_extensions import import_extension
    c = duckdb.connect(config={"extension_directory": ".duckdb_extensions"})
    for e in ("httpfs", "ducklake", "spatial"):
        import_extension(e, con=c); c.load_extension(e)
    return c


def prepare(city, w):
    os.makedirs(w, exist_ok=True)
    if not all(os.path.exists(os.path.join(w, f)) for f in MATERIALS):
        say(f"{city}: 材料を集める")
        py("prepare.py", city, cwd=w, log="prepare.log", tries=3)  # 配布元が混むと一時的に失敗する
    py("scale.py", city, cwd=w, log="scale.log")
    if not os.path.exists(os.path.join(w, "truth.parquet")):
        cwd = os.getcwd(); os.chdir(w)
        c = connect()
        c.sql(f"""ATTACH 'ducklake:https://data.queria.io/{TRUTH}/metadata.db' AS m
          (READ_ONLY, DATA_PATH 'https://data.queria.io/datasets/queria/{TRUTH}/tables/', OVERRIDE_DATA_PATH true)""")
        c.sql(f"""copy (select m.file, m.fude_id, st_x(st_centroid(p.geometry)) lng, st_y(st_centroid(p.geometry)) lat
          from m.main.parcel_match m join m.main.parcel p using (source_id, source_row) where m.city_code = '{city}')
          to 'truth.parquet'""")
        os.chdir(cwd)


def check(city, w):
    """図郭ごとに、初めの置き方が決まるか、そこに建物が足りるかを数える。check.json に書いて返す"""
    out = os.path.join(w, "check.json")
    if os.path.exists(out):
        return json.load(open(out))
    say(f"{city}: 図郭ごとの見込みを数える")
    os.chdir(w); sys.path.insert(0, S)
    import duckdb, numpy as np, shapely
    from shapely import wkb
    import core
    c = duckdb.connect()
    q = lambda sql: c.sql(sql).fetchall()
    centers = shapely.points([core.proj(wkb.loads(bytes(g))).centroid.coords[0] for (g,) in q("select g from 'b.parquet'")])
    tree = shapely.STRtree(centers)

    def buildings(j):
        hull = shapely.convex_hull(shapely.union_all(list(j["geoms"])))
        return len(tree.query(shapely.transform(hull, lambda a: core.apply(j["p0s"][0], a)), predicate="contains"))

    def row(j):
        start = None if not j["p0s"] else "points" if j["from_points"] else "file_points" if j["from_file"] else "town"
        n = buildings(j) if start else None
        return dict(file=j["file"], sheet=j["sheet"], parcels=j["parcels"], land=len(j["ids"]), points=len(j["pts"][0]),
                    start=start, buildings=n, state="small" if j["p0s"] is None else "no_start" if not start
                    else "few_buildings" if n < MIN_BUILDINGS else "ready")

    sheets = [row(j) for j in core.sheet_jobs(c, city, core.load_towns(c, city))]
    local = q(f"select count(*), count(distinct file) from 'p.parquet' where city_code = '{city}' and lg is not null")[0]
    total = lambda f: dict(sheets=sum(map(f, sheets)), parcels=sum(s["land"] for s in sheets if f(s)))
    by = lambda key: {k: total(lambda s: s[key] == k) for k in sorted({s[key] for s in sheets} - {None})}
    ready = total(lambda s: s["state"] == "ready")
    d = dict(city=city, local_parcels=local[0], files=local[1], sheets=len(sheets),
             state=by("state"), start=by("start"),
             points_3plus=total(lambda s: s["state"] == "ready" and s["points"] >= 3),
             ceiling=round(ready["parcels"] / max(local[0], 1), 4),
             anchors=len(json.load(open("anchors.json"))),
             truth_parcels=q("select count(*) from 'truth.parquet'")[0][0],
             cpu_minutes=round(ready["parcels"] * CPU_MIN_PER_PARCEL), per_sheet=sheets)
    json.dump(d, open(out, "w"), ensure_ascii=False)
    return d


def pick(base, n):
    """標本にする図面を、乱数の種を固定して選ぶ。見込みのある図郭（check の ready）が n 枚を超えるまで足す。
    図面ごとに選ぶのは、2 周目以降が同じ図面の確信ありの図郭から始め直すため"""
    ready = {}
    for s in json.load(open(os.path.join(base, "check.json")))["per_sheet"]:
        ready[s["file"]] = ready.get(s["file"], 0) + (s["state"] == "ready")
    order = sorted((f for f, k in ready.items() if k), key=lambda f: hashlib.md5(f"seed1:{f}".encode()).hexdigest())
    files, k = [], 0
    for f in order:
        if k >= n:
            break
        files.append(f); k += ready[f]
    return files


def shard(base, i, n):
    """n 個に分けた i 番目の図面。図面の名前のハッシュの順に並べ、n 個おきに取る"""
    import duckdb
    files = [f for (f,) in duckdb.sql(f"select distinct file from '{base}/p.parquet' where lg is not null").fetchall()]
    return sorted(files, key=lambda f: hashlib.md5(f.encode()).hexdigest())[i - 1::n]


def subset_dir(base, w, files):
    """図面の一部だけを回す作業ディレクトリ。材料は市区町村全体のものを指し、筆だけ files の図面に絞る"""
    if os.path.exists(os.path.join(w, "files")):
        return
    import duckdb
    os.makedirs(w, exist_ok=True)
    for f in [m for m in MATERIALS if m != "p.parquet"] + ["truth.parquet", ".duckdb_extensions"]:
        if os.path.exists(os.path.join(base, f)) and not os.path.lexists(os.path.join(w, f)):
            os.symlink(os.path.join(base, f), os.path.join(w, f))
    duckdb.execute(f"copy (select * from '{base}/p.parquet' where lg is null or list_contains($1, file)) to '{w}/p.parquet'", [files])
    full = json.load(open(os.path.join(base, "check.json")))
    keep = [s for s in full["per_sheet"] if s["file"] in files]
    json.dump(dict(full, files=len(files), sheets=len(keep), per_sheet=keep, sample_of=full["local_parcels"]),
              open(os.path.join(w, "check.json"), "w"), ensure_ascii=False)
    open(os.path.join(w, "files"), "w").write("\n".join(files) + "\n")


def stages(city, procs):
    analyze = lambda p: (f"{p}.parquet", ["analyze.py", f"{p}.pkl", city, f"{p}.parquet"], {})
    return [("scale.pkl", ["scale_search.py", city, "scale.pkl", procs], {}),
            ("p1.pkl", ["pass1.py", city, "p1.pkl", "", procs], {}), analyze("p1"),
            ("p2.pkl", ["pass2.py", city, "p1.parquet.chk.pkl", "p2.pkl"], {}), analyze("p2"),
            ("p3.pkl", ["pass3.py", city, "p2.parquet.chk.pkl", "p3.pkl"], {}), analyze("p3"),
            ("coarse2.pkl", ["coarse2_run.py", city], {}),
            ("p4.pkl", ["pass4.py", city, "p3.parquet.chk.pkl", "p4.pkl", "coarse2.pkl"], {"MAXT": "100"}),
            ("before.parquet", ["analyze.py", "p4.pkl", city, "before.parquet", "adjust"], {}),
            ("recheck.pkl", ["recheck.py", city, "before.parquet", "recheck.pkl"], {}),
            ("p4.parquet", ["analyze.py", "recheck.pkl", city, "p4.parquet", "adjust"], {})]


def advance(a, w, last="p4.parquet"):
    """まだ無い段を last まで順に作る。掛かった秒数を返す"""
    t0 = time.time()
    todo = stages(a.city, a.procs)
    for out, cmd, env in todo[:[o for o, _, _ in todo].index(last) + 1]:
        if not os.path.exists(os.path.join(w, out)):
            say(f"{a.city}: {out}")
            py(*cmd, cwd=w, log=out + ".log", env={"PROCS": str(a.procs), **env})
    return int(time.time() - t0)


def run(a):
    base = workdir(a.city, 0, a.work)
    i, n = map(int, a.shard.split("/")) if a.shard else (0, 0)
    w = a.dir or (f"{base}-{i}of{n}" if n else f"{base}-f" if a.files else workdir(a.city, a.sheets, a.work))
    a.dir = w
    if not a.sheets and not n and not a.files:
        base = w
    prepare(a.city, base)
    check(a.city, base)
    if a.sheets or n or a.files:
        subset_dir(base, w, shard(base, i, n) if n else open(a.files).read().split() if a.files else pick(base, a.sheets))
    t = advance(a, w, PARTS[-1] if n else "p4.parquet")
    seconds = os.path.join(w, "seconds")
    if not os.path.exists(seconds):
        open(seconds, "w").write(str(t))
    if not n:
        return report(a)
    os.makedirs(a.out, exist_ok=True)
    for f in PARTS + ["seconds"]:
        shutil.copy(os.path.join(w, f), os.path.join(a.out, f"{a.city}.{i}of{n}.{f}"))
    return dict(city=a.city, shard=a.shard, files=len(open(os.path.join(w, "files")).read().split()),
                seconds=int(open(seconds).read()), parts=a.out)


def merge(a):
    """n 個に分けて回した周ごとの結果を 1 つにまとめる。筆ごとのまとめと検査（analyze.py）と見直し（recheck.py）は市区町村全体でやる"""
    w = a.dir or workdir(a.city, 0, a.work)
    prepare(a.city, w)
    check(a.city, w)
    part = lambda f: sorted(glob.glob(os.path.join(a.parts, f"{a.city}.*of*.{f}")))
    n = {int(os.path.basename(f).split(".")[1].split("of")[1]) for f in part("p4.pkl")}
    if len(n) != 1 or len(part("p4.pkl")) != min(n):
        return dict(error="parts missing", city=a.city, found=[os.path.basename(f) for f in part("p4.pkl")])
    load = lambda f: [pickle.load(open(x, "rb")) for x in part(f)]
    for f in PARTS:
        whole = {k: v for d in load(f) for k, v in d.items()} if f in ("scale.pkl", "coarse2.pkl") else [r for rs in load(f) for r in rs]
        pickle.dump(whole, open(os.path.join(w, f), "wb"))
    py("scale.py", a.city, "scale.pkl", cwd=w)
    open(os.path.join(w, "seconds"), "w").write(str(sum(int(open(x).read()) for x in part("seconds"))))
    advance(a, w)
    return report(a)


def plan(a):
    """計算する市区町村と分け方。targets.csv の任意座標系の筆の数を SHARD_PARCELS で割って分ける。
    have（結果のあるファイル名の一覧）に <city_code>.json がある市区町村は除く。分けた数の合計が limit を超える手前で止める"""
    parcels = {r["city_code"]: int(r["local_parcels"]) for r in csv.DictReader(open(os.path.join(S, "targets.csv")))}
    have = set(json.loads(a.have or "[]"))
    want = [c for c in (a.cities.split() or parcels) if f"{c}.json" not in have]
    shards = lambda c: -(-parcels.get(c, 0) // SHARD_PARCELS) or 1
    cities, total = [], 0
    for c in want:
        if total + shards(c) > a.limit:
            break
        cities.append(c); total += shards(c)
    return dict(cities=cities, left=len(want) - len(cities),
                shards=[dict(city=c, shard=f"{i}/{shards(c)}") for c in cities for i in range(1, shards(c) + 1)])


def metrics(city, w):
    """周ごとの評価の数字（evaluate.py）。metrics.jsonl に 1 行ずつ残す"""
    f = os.path.join(w, "metrics.jsonl")
    if not os.path.exists(f):
        rows = [dict({"pass": p}, metrics=json.loads(py("evaluate.py", city, f"{p}.parquet", cwd=w))) for p in PASSES]
        open(f, "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return [json.loads(l) for l in open(f)]


def reasons(w):
    """筆ごとに、置けたか、置けなかった理由を 1 つ付けて数える。sheets.csv（図郭ごと）も書く"""
    import duckdb
    q = lambda sql: duckdb.sql(sql).fetchall()
    state = {(s["file"], s["sheet"]): s["state"] for s in json.load(open(os.path.join(w, "check.json")))["per_sheet"]}
    res = pickle.load(open(os.path.join(w, "p4.parquet.chk.pkl"), "rb"))["res"]
    why = {(r["file"], r["sheet"]): r["reason"] for r in res}
    # 計算した図郭は理由を、計算しなかった図郭は check の見込みを使う。見込みありなのに結果が無い図郭は、まわりに建物・道路が足りなかった
    sheet_reason = lambda k: why.get(k) or ("no_reference" if state.get(k) in ("ready", "few_buildings") else state.get(k, "no_start"))
    has = duckdb.sql(f"select count(*) from (describe select * from '{w}/p4.parquet') where column_name = 'level'").fetchall()[0][0]
    far = json.loads(open(os.path.join(w, "metrics.jsonl")).read().splitlines()[-1])["metrics"]["anchors_far_blocks"]
    rows = q(f"""select p.file, coalesce(s.sheet, 'none'), {f"case when l.hold or list_contains({far}, l.block) then 'removed' else l.level end" if has else 'null'},
        regexp_matches(coalesce(p.chiban, ''), '^(道|水|長狭物|無地番)') from '{w}/p.parquet' p
      left join '{w}/sheet_fude.parquet' s using (file, fude_id)
      {f"left join '{w}/p4.parquet' l using (file, fude_id)" if has else ''}
      where p.lg is not null""")
    label = lambda f, s, level, road: ("confident" if level in ("sheet", "block", "adjacent") else level if level in ("estimate", "removed")
                                       else "not_land" if road else sheet_reason((f, s)))
    count, per = {}, {}
    for f, s, level, road in rows:
        k = label(f, s, level, road)
        count[k] = count.get(k, 0) + 1
        per.setdefault((f, s), {}).setdefault(k, 0); per[(f, s)][k] += 1
    by = {(r["file"], r["sheet"]): r for r in res}
    cols = ["file", "sheet", "reason", "parcels", "confident", "estimate", "buildings", "margin", "scale", "move_m", "points"]
    with open(os.path.join(w, "sheets.csv"), "w") as o:
        o.write(",".join(cols) + "\n")
        for k, n in sorted(per.items()):
            r = by.get(k, {})
            v = dict(file=k[0], sheet=k[1], reason=sheet_reason(k), parcels=sum(n.values()), confident=n.get("confident", 0),
                     estimate=n.get("estimate", 0), buildings=r.get("nbuild"), margin=r and round(r["margin"], 3),
                     scale=r and round(float(r["p"][0]), 3), move_m=r.get("move") and round(r["move"], 1), points=r.get("n_isj"))
            o.write(",".join("" if v[c] in (None, {}) else str(v[c]) for c in cols) + "\n")
    return dict(sorted(count.items(), key=lambda x: -x[1]))


def truth(w):
    """地番図と筆 ID で 1 対 1 に比べる。確信ありの筆・下の段の筆の誤差と、採否に関係なく図郭の 1 位の置き方が正しいか"""
    sys.path.insert(0, S)
    import duckdb, numpy as np
    from shapely import wkb
    from core import TO_XY, apply, proj
    q = lambda sql: duckdb.sql(sql).fetchall()
    far = json.loads(open(os.path.join(w, "metrics.jsonl")).read().splitlines()[-1])["metrics"]["anchors_far_blocks"]
    answer = {(f, i): TO_XY.transform(x, y) for f, i, x, y in q(f"select file, fude_id, lng, lat from '{w}/truth.parquet'")}
    if not answer:
        return None
    local = {(f, i): wkb.loads(bytes(g)).centroid.coords[0] for f, i, g in q(f"select file, fude_id, lg from '{w}/p.parquet' where lg is not null")}
    placed = [(l, (f, i), proj(wkb.loads(bytes(g)).centroid).coords[0])
              for f, i, l, g in q(f"""select file, fude_id, level, geometry from '{w}/p4.parquet'
                where geometry is not null and not hold and not list_contains({far}, block)""")]
    dist = lambda a, b: np.linalg.norm(np.asarray(a) - np.asarray(b), axis=-1)

    def accuracy(levels):
        e = np.array([dist(xy, answer[k]) for l, k, xy in placed if l in levels and k in answer])
        return dict(checked=len(e), **(dict(median_m=round(float(np.median(e)), 2), within_1m=round(float((e <= 1).mean()), 4),
                                            within_5m=round(float((e <= 5).mean()), 4),
                                            over_30m=round(float((e > 30).mean()), 4)) if len(e) else {}))

    res = pickle.load(open(os.path.join(w, "p4.parquet.chk.pkl"), "rb"))["res"]
    sheets = [(r, [(r["file"], i) for i in r["ids"] if (r["file"], i) in answer]) for r in res]
    sheets = [(r, np.array([local[k] for k in ks]), np.array([answer[k] for k in ks])) for r, ks in sheets if len(ks) >= 5]
    err = lambda p, uv, xy: float(np.median(dist(apply(p, uv), xy)))
    top1 = {}
    for r, uv, xy in sheets:
        t = top1.setdefault(r["reason"], dict(sheets=0, ok=0))
        t["sheets"] += 1; t["ok"] += err(r["p"], uv, xy) <= 5
    return dict(confident=accuracy({"sheet", "block", "adjacent"}), adjacent=accuracy({"adjacent"}), estimate=accuracy({"estimate"}), sheets_checked=len(sheets),
                start_within_100m=sum("p0" in r and err(r["p0"], uv, xy) < 100 for r, uv, xy in sheets), top1_by_reason=top1)


def report(a):
    w = a.dir or workdir(a.city, a.sheets, a.work)
    if not os.path.exists(os.path.join(w, "p4.parquet")):
        return status(a)
    ms = metrics(a.city, w)
    t = truth(w)
    last = ms[-1]["metrics"] | ({f"truth_{k}": t["confident"].get(k) for k in ("checked", "within_5m", "over_30m")} if t else {})
    chk = json.load(open(os.path.join(w, "check.json")))
    d = dict(city=a.city, version=open(os.path.join(S, "VERSION")).read().strip(), sample_sheets=a.sheets or None,
             files=chk["files"], local_parcels=last["local_parcels"], confident=last["confident"], estimate=last["estimate"],
             share=last["share"], overlap=last["overlap"], anchors_hit=last["anchors_hit"], anchors_5m=last["anchors_5m"],
             share_by_pass={m["pass"]: m["metrics"]["share"] for m in ms}, parcels_by_reason=reasons(w),
             adjusted_groups=pickle.load(open(os.path.join(w, "p4.parquet.chk.pkl"), "rb"))["adjusted"], truth=t,
             gate=judge(last), seconds=int(open(os.path.join(w, "seconds")).read()) if os.path.exists(os.path.join(w, "seconds")) else None,
             sheets_csv=os.path.join(w, "sheets.csv"), work=w)
    json.dump(d, open(os.path.join(w, "report.json"), "w"), ensure_ascii=False)
    if a.out:  # 公開する形のファイルと、航空写真に重ねた図
        os.makedirs(a.out, exist_ok=True)
        open(os.path.join(a.out, f"{a.city}.json"), "w").write(
            "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in [*ms[:-1], ms[-1] | {"metrics": last}]))
        py("export.py", a.city, os.path.join(a.out, f"{a.city}.parquet"), cwd=w)
        py("figure.py", a.city, os.path.join(a.out, f"{a.city}.parquet"), a.out, cwd=w, log="figure.log")
    return d


def status(a):
    w = a.dir or workdir(a.city, a.sheets, a.work)
    outs = [o for o, _, _ in stages(a.city, 0)]
    done = [o for o in outs if os.path.exists(os.path.join(w, o))]
    todo = [o for o in outs if o not in done]
    doing = todo[0] if todo and os.path.exists(os.path.join(w, todo[0] + ".log")) else None
    return dict(city=a.city, work=w, materials=all(os.path.exists(os.path.join(w, f)) for f in MATERIALS), done=done,
                running=doing, sheets_done=len(glob.glob(os.path.join(w, f"{doing}.d", "*.pkl"))) if doing else None,
                log=doing and os.path.join(w, doing + ".log"), finished=not todo)


def compare(a):
    """同じ標本を、変える前と後のコードで回した 2 つの WORK を比べる。採る条件: 確信ありの割合が 2 ポイント以上増え、
    地番図との 5m 以内が 96% 以上か変える前以上で、30m 超と重なりが増えない"""
    load = lambda root: {r["city"]: r for r in map(lambda f: json.load(open(f)), glob.glob(os.path.join(root, "*", "report.json")))}
    b, n = load(a.before), load(a.after)
    cities = sorted(set(b) & set(n))

    def total(rs):
        t = [r["truth"]["confident"] for r in rs if r["truth"] and r["truth"]["confident"]["checked"]]
        k = sum(x["checked"] for x in t)
        avg = lambda key: round(sum(x[key] * x["checked"] for x in t) / k, 4) if k else None
        return dict(share=round(sum(r["confident"] for r in rs) / max(sum(r["local_parcels"] for r in rs), 1), 4),
                    confident=sum(r["confident"] for r in rs), truth_checked=k, within_5m=avg("within_5m"),
                    over_30m=avg("over_30m"), overlap_max=max((r["overlap"] for r in rs), default=0))

    tb, tn = total([b[c] for c in cities]), total([n[c] for c in cities])
    fails = ([] if tn["share"] - tb["share"] >= 0.02 else ["share_gain_under_2pt"]) + \
            ([] if tn["overlap_max"] <= max(tb["overlap_max"], 0.02) else ["overlap_increased"])
    if tn["truth_checked"]:
        fails += [] if tn["within_5m"] >= min(0.96, tb["within_5m"] or 0.96) else ["within_5m_dropped"]
        fails += [] if tn["over_30m"] <= (tb["over_30m"] or 0) else ["over_30m_increased"]
    return dict(cities=cities, before=tb, after=tn,
                by_city={c: dict(share=[b[c]["share"], n[c]["share"]], confident=[b[c]["confident"], n[c]["confident"]]) for c in cities},
                verdict="adopt" if cities and not fails else "reject", fails=fails,
                note=None if tn["truth_checked"] else "地番図のある市区町村が無く、精度は確かめていない")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "run", "status", "report", "merge"):
        p = sub.add_parser(name)
        p.add_argument("city")
        p.add_argument("--sheets", type=int, default=0, help="標本にする図郭の数の目安（0 は全部）")
        p.add_argument("--files", help="回す図面の名前を 1 行に 1 つ書いたファイル（run）。方法を変える前と後で、同じ図面を比べるときに使う")
        p.add_argument("--work", help="作業ディレクトリの親（既定は環境変数 WORK）")
        p.add_argument("--dir", help="作業ディレクトリそのもの")
        p.add_argument("--out", help="公開する形の Parquet・評価の JSON・図を書くディレクトリ")
        p.add_argument("--procs", type=int, default=int(os.environ.get("PROCS", 4)))
        p.add_argument("--shard", help="i/n。図面を n 個に分けた i 番目だけを回す（run。--out に周ごとの結果を置く）")
        p.add_argument("--parts", help="分けて回した結果のあるディレクトリ（merge）")
    p = sub.add_parser("plan")
    p.add_argument("--cities", default="", help="市区町村コード（空白区切り）。省略すると targets.csv の全部")
    p.add_argument("--have", help="結果のあるファイル名の JSON 配列")
    p.add_argument("--limit", type=int, default=250, help="分けた数の合計の上限")
    p = sub.add_parser("compare")
    p.add_argument("before"); p.add_argument("after")
    a = ap.parse_args()
    for k in ("work", "dir", "out", "before", "after", "parts", "files"):
        if getattr(a, k, None):
            setattr(a, k, os.path.abspath(getattr(a, k)))
    if a.cmd == "check":
        w = a.dir or workdir(a.city, 0, a.work)
        prepare(a.city, w)
        emit({k: v for k, v in check(a.city, w).items() if k != "per_sheet"})
    else:
        d = emit(dict(run=run, status=status, report=report, compare=compare, merge=merge, plan=plan)[a.cmd](a))
        sys.exit(1 if "error" in d else 0)
