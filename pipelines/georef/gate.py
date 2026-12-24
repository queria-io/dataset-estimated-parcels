"""評価の数字が公開の基準を満たすかを見る。満たさなければ終了コード 1。

使い方: python gate.py <city_code>.json（run.sh が書く、周ごとに 1 行の JSON）
基準: 4 周目の確信ありの筆どうしの重なりが 2% 以下、確信ありの筆に当たった地価公示の地点が
5 つ以上あるときは 95% 以上が 5m 以内
"""
import json
import sys


def judge(m):
    """最後の周の評価の数字 m が基準を満たすか。満たさなかった条件の名前も返す"""
    fails = ([] if m["confident"] else ["no_confident_parcels"]) + ([] if m["overlap"] <= 0.02 else ["overlap_over_2pct"])
    if m["anchors_hit"] >= 5 and m["anchors_5m"] / m["anchors_hit"] < 0.95:
        fails.append("anchors_within_5m_under_95pct")
    return dict(ok=not fails, fails=fails)


if __name__ == "__main__":
    m = {r["pass"]: r["metrics"] for r in map(json.loads, open(sys.argv[1]))}["p4"]
    ok = judge(m)["ok"]
    print(json.dumps(m, ensure_ascii=False), "pass" if ok else "fail")
    sys.exit(0 if ok else 1)
