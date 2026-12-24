#!/usr/bin/env bash
# cities.yml の全部の市区町村の結果がリリース（georef-v<VERSION>）にそろっていれば、データセットの作り直し（Apply）を呼ぶ。
# 作り直しは結果のある市区町村だけで行うので、足りないまま呼ぶと、その市区町村が公開中のデータから消える。
# 使い方: scripts/apply.sh
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=${GITHUB_REPOSITORY:-queria-io/dataset-estimated-parcels}
TAG="georef-v$(cat pipelines/georef/VERSION)"
HAVE=$(gh release view "$TAG" -R "$REPO" --json assets --jq '.assets[].name')
MISSING=$(sed -n 's/^ *- code: "\(.*\)"$/\1/p' cities.yml | while read -r C; do
  grep -qx "$C.parquet" <<<"$HAVE" && grep -qx "$C.json" <<<"$HAVE" || echo "$C"
done)
if [ -n "$MISSING" ]; then
  echo "$TAG に結果の無い市区町村があるので、データセットを作り直しません:" $MISSING >&2
  exit 1
fi
gh workflow run sync.yml -R "$REPO"
