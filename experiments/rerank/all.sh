#!/bin/bash
# 開発用 30 枚が終わるのを待ち、開発用 80 枚・確認用 200 枚の順に回す
H=$(cd "$(dirname "$0")" && pwd); W=${WORK:-/home/user/work}
D="13215 28210 $(seq -s' ' 23101 23116) $(seq -s' ' 26101 26111)"
until [ "$(ls $W/*-s30/cands.pkl | wc -l)" -ge 29 ] || ! pgrep -f "queue.sh 30" > /dev/null; do sleep 20; done
"$H/queue.sh" 80 $D
"$H/queue.sh" 200 11222 22211 26209 27228 29201 34207
