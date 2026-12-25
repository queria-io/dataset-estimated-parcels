"""公開する市区町村の結果を、GitHub のリリースから data/ に取る。

結果は Georef のワークフローが市区町村ごとに計算し、方法のバージョンごとのリリース
（georef-v<VERSION>）に <city_code>.parquet と <city_code>.json として置く。
cities.yml で version を指定した市区町村は、そのバージョンのリリースから取る。
"""

import json
import logging
import os
import urllib.error
import urllib.request
from pathlib import Path

import yaml

logger = logging.getLogger("pipelines")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def version() -> str:
    return (ROOT / "pipelines/georef/VERSION").read_text().strip()


def cities() -> list[dict]:
    return yaml.safe_load((ROOT / "cities.yml").read_text())["cities"]


def download_results(repo: str | None = None) -> None:
    repo = repo or os.environ.get("GITHUB_REPOSITORY") or "queria-io/dataset-estimated-parcels"
    (DATA / "parcel").mkdir(parents=True, exist_ok=True)
    rows = []
    for city in cities():
        code, method = city["code"], city.get("version", version())
        tag = f"georef-v{method}"
        base = f"https://github.com/{repo}/releases/download/{tag}/{code}"
        try:
            urllib.request.urlretrieve(f"{base}.parquet", DATA / "parcel" / f"{code}.parquet")
        except urllib.error.HTTPError as e:
            # 公開の基準を満たさなかった市区町村は、筆が置かれない（評価の数字だけ置かれる）
            logger.warning("%s %s: no result in %s (%s)", code, city["name"], tag, e.code)
            continue
        urllib.request.urlretrieve(f"{base}.json", DATA / f"{code}.json")
        lines = (DATA / f"{code}.json").read_text().splitlines()
        passes = {x["pass"]: x["metrics"] for x in map(json.loads, lines)}
        rows.append(dict(city_code=code, city_name=city["name"], method_version=method,
                         p2=passes["p2"], p4=passes["p4"]))
        logger.info("%s %s: %s", code, city["name"], passes["p4"])
    (DATA / "city.json").write_text(json.dumps(rows, ensure_ascii=False))
