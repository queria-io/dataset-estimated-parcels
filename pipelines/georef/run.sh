#!/usr/bin/env bash
# 市区町村 1 つを最初から最後まで回し、確信ありの筆と評価の数字、航空写真に重ねた図を出す。
# 途中で止まっても、同じコマンドでやり直せば続きから進む。
# 使い方: run.sh <city_code 5 桁> <作業ディレクトリ> <出力ディレクトリ>   環境変数 PROCS（並列数、既定 4）
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd)
C=$1; W=$2; O=$(mkdir -p "$3" && cd "$3" && pwd)
PY=${PY:-python}
mkdir -p "$W"; cd "$W"
$PY "$S/prepare.py" "$C"
LG=$($PY -c "import duckdb; print(tuple(sorted(x for (x,) in duckdb.sql(\"select distinct lg from 'b.parquet' where lg is not null\").fetchall())))")
[ -f p1.pkl ] || $PY "$S/pass1.py" "$C" "$LG" p1.pkl "" "${PROCS:-4}"
[ -f p1.parquet ] || $PY "$S/analyze.py" p1.pkl "$C" p1.parquet
[ -f p2.pkl ] || $PY "$S/pass2.py" "$C" "$LG" p1.parquet.chk.pkl p2.pkl
[ -f p2.parquet ] || $PY "$S/analyze.py" p2.pkl "$C" p2.parquet
[ -f p3.pkl ] || $PY "$S/pass3.py" "$C" "$LG" p2.parquet.chk.pkl p3.pkl
[ -f p3.parquet ] || $PY "$S/analyze.py" p3.pkl "$C" p3.parquet
[ -f coarse2.pkl ] || $PY "$S/coarse2_run.py" "$C"
[ -f p4.pkl ] || MAXT=100 $PY "$S/pass4.py" "$C" "$LG" p3.parquet.chk.pkl p4.pkl coarse2.pkl
[ -f p4.parquet ] || $PY "$S/analyze.py" p4.pkl "$C" p4.parquet
for p in p1 p2 p3 p4; do echo "{\"pass\": \"$p\", \"metrics\": $($PY "$S/evaluate.py" "$C" $p.parquet)}"; done > "$O/$C.json"
$PY "$S/export.py" "$C" "$O/$C.parquet"
$PY "$S/figure.py" "$C" "$O/$C.parquet" "$O"
cat "$O/$C.json"
