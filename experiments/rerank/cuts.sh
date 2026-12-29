#!/bin/bash
# 開発用の市で、下限ごとに公開の検査まで通して測る。使い方: cuts.sh <図郭の枚数> <下限>...   （先に dev.py を回す）
H=$(cd "$(dirname "$0")" && pwd); W=${WORK:-/home/user/work}; PY=$H/../../.venv/bin/python; N=$1; shift
D="13215 28210 $(seq -s' ' 23101 23116) $(seq -s' ' 26101 26111)"; cd "$H"
for t in "$@"; do
  $PY -c "import pickle; r = pickle.load(open('$W/oof$N.pkl', 'rb')); pickle.dump([x for x in r['2 つの平均'] + r['答えなし'] if x['prob'] >= $t], open('$W/cut$t.pkl', 'wb'))"
  $PY apply_all.py $N $W/cut$t.pkl cut$t $D && echo "$t $($PY evaluate.py $N cut$t $W/dev$N-cut$t.csv $D)"
done
