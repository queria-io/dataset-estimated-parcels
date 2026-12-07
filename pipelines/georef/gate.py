"""評価の数字が公開の基準を満たすかを見る。満たさなければ終了コード 1。

使い方: python gate.py <city_code>.json（run.sh が書く、周ごとに 1 行の JSON）
基準: 4 周目の確信ありの筆どうしの重なりが 2% 以下、確信ありの筆に当たった地価公示の地点が
5 つ以上あるときは 95% 以上が 5m 以内
"""
import json
import sys

rows = {r["pass"]: r["metrics"] for r in map(json.loads, open(sys.argv[1]))}
m = rows["p4"]
ok = m["confident"] > 0 and m["overlap"] <= 0.02
if m["anchors_hit"] >= 5:
    ok &= m["anchors_5m"] / m["anchors_hit"] >= 0.95
print(json.dumps(m, ensure_ascii=False), "pass" if ok else "fail")
sys.exit(0 if ok else 1)
