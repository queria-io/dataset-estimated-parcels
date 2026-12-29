#!/bin/bash
# 標本を 4 市ずつ並べて回す。使い方: queue.sh <図郭の枚数> <市区町村コード>...
# 材料（georef.py check）がそろうまで待ってから始める。
H=$(cd "$(dirname "$0")" && pwd); export WORK=${WORK:-/home/user/work} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=$H/../../.venv/bin/python; N=$1; shift
one() {
  until [ -s "$WORK/$3/check.json" ]; do sleep 5; done
  "$1" "$2/sample.py" "$3" "$4" 1 >> "$WORK/queue.log" 2>> "$WORK/queue.err" || { echo "$3 $4 sample failed" >> "$WORK/queue.log"; exit 0; }
  cd "$WORK/$3-s$4" && PROCS=1 "$1" "$2/features.py" "$3" > features.log 2>&1 || echo "$3 $4 features failed" >> "$WORK/queue.log"
}
export -f one
printf '%s\n' "$@" | xargs -P "${JOBS:-4}" -I{} bash -c "one $PY $H {} $N"
