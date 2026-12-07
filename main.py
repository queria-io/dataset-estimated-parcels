"""登記所備付地図の筆の推定位置のデータパイプライン。

1. download: 市区町村ごとの計算結果を GitHub のリリースから取る
2. dbt: dbt ビルド
"""

import logging

from dbt.cli.main import dbtRunner

from pipelines.download import download_results

# dbt を読み込むとルートロガーが先に設定されるので、force で上書きする
logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
logger = logging.getLogger("pipelines")


def dbt_build():
    dbt = dbtRunner()
    for command in (["deps"], ["build"], ["docs", "generate"]):
        if not dbt.invoke(command).success:
            raise SystemExit(f"dbt {' '.join(command)} failed")


def main():
    logger.info("1/2: download (市区町村ごとの計算結果)")
    download_results()

    logger.info("2/2: dbt build")
    dbt_build()


if __name__ == "__main__":
    main()
