#!/usr/bin/env bash
# cities.yml の全部の市区町村の結果がリリースにそろっていれば、データセットの作り直し（Apply）を呼ぶ。
# リリースは georef-v<VERSION>。cities.yml に version がある市区町村は georef-v<version>。
# 作り直しは結果のある市区町村だけで行うので、足りないまま呼ぶと、その市区町村が公開中のデータから消える。
# 使い方: scripts/apply.sh
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=${GITHUB_REPOSITORY:-queria-io/dataset-estimated-parcels}
WANT=$(awk -v d="$(cat pipelines/georef/VERSION)" -F'"' '
  /^ *- code:/ { if (c) print v, c; c = $2; v = d }
  /^ *version:/ { v = $2 }
  END { if (c) print v, c }' cities.yml)
HAVE=$(cut -d' ' -f1 <<<"$WANT" | sort -u | while read -r V; do
  gh release view "georef-v$V" -R "$REPO" --json assets --jq '.assets[].name' | sed "s|^|georef-v$V/|"
done)
MISSING=$(while read -r V C; do
  for F in "georef-v$V/$C.parquet" "georef-v$V/$C.json"; do
    grep -qx "$F" <<<"$HAVE" || echo "$F"
  done
done <<<"$WANT")
if [ -n "$MISSING" ]; then
  echo "結果の無い市区町村があるので、データセットを作り直しません:" $MISSING >&2
  exit 1
fi
gh workflow run sync.yml -R "$REPO"
