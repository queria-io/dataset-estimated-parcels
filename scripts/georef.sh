#!/usr/bin/env bash
# まだ結果の無い市区町村を手元で計算し、公開の基準を満たした結果をリリース（georef-v<VERSION>）に置いて、
# cities.yml の全部の市区町村がそろったらデータセットの作り直し（Apply）を呼ぶ（apply.sh）。途中で止まっても、同じコマンドで続きから進む。
# 使い方: scripts/georef.sh [市区町村コード ...]（省略すると cities.yml のうち、version の指定が無く、結果も無いもの）
# 環境変数: WORK（作業ディレクトリ、既定 ~/.cache/estimated-parcels）、PROCS（並列数、既定は CPU の数）
# gh（このリポジトリへの書き込み権限）と uv が要る
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$(gh repo view --json nameWithOwner --jq .nameWithOwner)
TAG="georef-v$(cat pipelines/georef/VERSION)"
WORK=${WORK:-$HOME/.cache/estimated-parcels}
export PROCS=${PROCS:-$(getconf _NPROCESSORS_ONLN)} PY=python
gh release view "$TAG" -R "$REPO" >/dev/null 2>&1 ||
  gh release create "$TAG" -R "$REPO" --title "$TAG" --notes "位置合わせの方法 v${TAG#georef-v} の市区町村ごとの結果"
gh release view "$TAG-figures" -R "$REPO" >/dev/null 2>&1 ||
  gh release create "$TAG-figures" -R "$REPO" --title "$TAG-figures" --notes "$TAG の結果を航空写真に重ねた図"
HAVE=$(gh release view "$TAG" -R "$REPO" --json assets --jq '.assets[].name')
uv sync --group georef -q
CITIES=("$@")
[ ${#CITIES[@]} -gt 0 ] || CITIES=($(uv run --no-sync python -c "import yaml; print(' '.join(c['code'] for c in yaml.safe_load(open('cities.yml'))['cities'] if 'version' not in c))"))
for C in "${CITIES[@]}"; do
  if grep -qx "$C.parquet" <<<"$HAVE"; then echo "$C: already in $TAG"; continue; fi
  uv run --no-sync pipelines/georef/run.sh "$C" "$WORK/$TAG/$C" "$WORK/$TAG/out"
  if uv run --no-sync python pipelines/georef/gate.py "$WORK/$TAG/out/$C.json"; then
    gh release upload "$TAG" -R "$REPO" "$WORK/$TAG/out/$C".{parquet,json} --clobber
    gh release upload "$TAG-figures" -R "$REPO" "$WORK/$TAG/out/$C.png" --clobber
  fi
done
scripts/apply.sh
