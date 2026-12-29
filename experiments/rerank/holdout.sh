#!/bin/bash
# まだ使っていない市で、条件（config.json・models/）を変えずに 1 回だけ評価する。市の一覧は holdout.csv。
# 使い方: holdout.sh material | compute | judge   途中で止まっても、同じコマンドで続きから進む。WORK は作業データの置き場所、JOBS は並べる市の数
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd); export WORK=${WORK:-$HOME/.cache/estimated-parcels/rerank} JOBS=${JOBS:-4} PROCS=${JOBS:-4}; N=200
PY=$H/../../.venv/bin/python; mkdir -p "$WORK"; LIST=$H/holdout.csv
cities() { tail -n +2 "$LIST" | cut -d, -f1; }

material() {  # 材料と答え。配布元に負荷をかけないよう 1 市ずつ
  tail -n +2 "$LIST" | while IFS=, read -r city _ code ward _; do
    [ -s "$WORK/$city/check.json" ] || "$PY" "$H/../../pipelines/georef/georef.py" check "$city" --work "$WORK" < /dev/null >> "$WORK/checks.jsonl"
    [ -s "$WORK/$city/truth.log" ] || (cd "$WORK/$city" && "$PY" "$H/truth_by_name.py" "$city" truth.parquet "$code" "$ward" < /dev/null > truth.tmp && mv truth.tmp truth.log)
    cat "$WORK/$city/truth.log"
  done
}

compute() {  # 標本の計算と候補の特徴量。済んだ市は飛ばす
  for c in $(cities); do [ -s "$WORK/$c/truth.log" ] || { echo "$c の材料が無い。先に material を実行する" >&2; exit 1; }; done
  todo=$(for c in $(cities); do [ -s "$WORK/$c-s$N/cands.pkl" ] || echo "$c"; done)
  [ -z "$todo" ] || "$H/queue.sh" $N $todo
  for c in $(cities); do [ -s "$WORK/$c-s$N/cands.pkl" ] || { echo "$c の計算が終わっていない（$WORK/queue.log・queue.err を見る）" >&2; exit 1; }; done
  echo "全市の計算が終わった"
}

judge() {  # 全市そろってから 1 回だけ
  compute; [ ! -e "$H/results/holdout.json" ] || { echo "results/holdout.json がある。評価は 1 回だけ" >&2; exit 1; }
  cd "$H"; "$PY" predict.py $N "$WORK/holdout.pkl" $(cities); "$PY" apply_all.py $N "$WORK/holdout.pkl" holdout $(cities)
  "$PY" evaluate.py $N holdout results/holdout.csv $(cities)
  "$PY" low_margin.py $N "$WORK/holdout.all.pkl" results/holdout.csv results/holdout-low-margin.csv 0.85 $(cities)
}

"$@"
