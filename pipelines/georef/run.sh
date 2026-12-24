#!/usr/bin/env bash
# 市区町村 1 つを最初から最後まで回し、確信ありの筆と評価の数字、航空写真に重ねた図を出す。
# 途中で止まっても、同じコマンドでやり直せば続きから進む。中身は georef.py run（README.md）。
# 使い方: run.sh <city_code 5 桁> <作業ディレクトリ> <出力ディレクトリ>   環境変数 PROCS（並列数、既定 4）
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd)
${PY:-python} "$S/georef.py" run "$1" --dir "$2" --out "$3" > /dev/null
cat "$3/$1.json"
