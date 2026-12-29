# 位置合わせの手順

自治体の地番図（`municipal_chibanzu`）がある市区町村は、答え合わせに使います。地番図のほうが正確なので、`cities.yml` には足しません。`export.py` は、`municipal_chiban` にある自治体の地番図の区画に代表点が入る筆も除きます。

任意座標系の図面（主に公図）の筆を、建物と道路に合わせて経緯度に置く計算です。`georef.py` の 5 つのコマンドで、市区町村を足す作業と、方法を変えて確かめる作業を進めます。どのコマンドも結果を 1 つの JSON で標準出力に出すので、数字を読んで次のコマンドを決められます。

求め方と確かさの決め方は、リポジトリの [README](../../README.md) にあります。

## 準備

```bash
uv sync --group georef
G="uv run --no-sync python pipelines/georef/georef.py"
```

材料は Queria の公開データセットから読みます。ログインは要りません。作業ディレクトリは `~/.cache/estimated-parcels/work/<市区町村コード>` です。環境変数 `WORK` か `--work` で変えられます。並列数は `--procs`（既定 4）です。

## 市区町村を足す

市区町村コードは 5 桁で、政令市は区のコードです。

### 1. 置けそうかを数える（数分）

```bash
$G check 23203
```

材料を集め、図郭（図面 1 枚）ごとに、初めの置き方が決まるかと、そこに建物が足りるかを数えます。位置合わせの計算はしません。

| 項目 | 意味 |
| --- | --- |
| `local_parcels` | 任意座標系の筆の数 |
| `state.ready` | 計算できる図郭と、その筆の数 |
| `state.no_start` | 町字の名前が町字の形にも地番の点にも無く、初めの置き方が決まらない図郭 |
| `state.few_buildings` | 初めの置き方の範囲に建物が 25 棟無い図郭 |
| `state.small` | 道・水路を除いた筆が 10 未満の図郭 |
| `start` | 初めの置き方を何から決めたか。`points` は図郭の中の地番の点、`file_points` は図面全体の地番の点、`town` は町字の形 |
| `points_3plus` | 地番の点が 3 つ以上ある図郭。点で候補を選べるので、確信ありになりやすい |
| `ceiling` | `state.ready` の筆の割合。確信ありの割合はこれを超えない |
| `truth_parcels` | 自治体の地番図と筆 ID で対応が付いた筆の数。1 以上なら `report` が誤差を出す |
| `cpu_minutes` | 全部を回す時間の目安（CPU 1 つあたりの分。並列数で割る） |

`no_start` と `few_buildings` の筆は、この方法では置けません。`ceiling` が低い市区町村は、全部を回しても収録できる筆が少なくなります。

### 2. 標本で試す（10〜30 分）

```bash
$G run 23203 --sheets 40
```

乱数の種を固定して図面を選び、`state.ready` の図郭が 40 枚を超えるまで足して、その図面だけを回します。同じ市区町村・同じ枚数なら、いつも同じ図面を選びます。終わると `report` と同じ JSON を出します。途中の進み具合は `$G status 23203 --sheets 40` で見られます。

### 3. 結果を読む

```bash
$G report 23203 --sheets 40
```

| 項目 | 意味 |
| --- | --- |
| `share` | 確信ありの筆の割合（`confident` ÷ `local_parcels`） |
| `share_by_pass` | 1〜4 周目のそれぞれの終わりの `share`。`p4` は見直したあと |
| `overlap` | 確信ありの筆のうち、別の図郭・街区の確信ありの筆と面積の 20% 以上重なる割合 |
| `anchors_hit`・`anchors_5m` | 確信ありの筆に当たった地価公示・地価調査の地点の数と、そのうち筆から 5m 以内の数 |
| `adjusted_groups` | 4 周目のあとに `adjust.py` で位置を直した、図郭・街区のまとまりの数 |
| `parcels_by_reason` | 筆ごとの結果と、置けなかった理由（下の表） |
| `truth` | 地番図との答え合わせ（`truth_parcels` が 1 以上の市区町村だけ） |
| `gate` | 公開の基準を満たすか。`fails` に満たさなかった条件 |
| `sheets_csv` | 図郭ごとの理由・建物の数・次点との差・縮尺・初めの置き方からの移動を書いた CSV |

`parcels_by_reason` の理由:

| 理由 | 意味 | 次にすること |
| --- | --- | --- |
| `confident` | 確信ありで置けた（`level` が `sheet` か `block`） | |
| `estimate` | 下の段で置けた（`level` が `estimate`） | |
| `removed` | 確信ありの条件は満たしたが、README の「公開の基準」（建物・座標の付いた筆・別のまとまりの筆との重なり、地価公示の地点とのずれ、図面に書かれた町丁目との距離、街区だけのずれ）に当たり、公開しない | |
| `low_margin` | 置き方の 1 位と次点の差が下限に届かない。4 周目のあとの見直し（`recheck.py`）で比べ直しても差がつかなかった図郭と、確信ありから外した図郭 | `truth.top1_by_reason.low_margin` を見る。1 位が正しい図郭が多ければ、候補の選び方か下限を変える余地がある |
| `few_buildings` | 置いた範囲に建物が 25 棟無い | 農地・山林です。この方法では置けません |
| `scale` | 次点との差は足りるが、図面の縮尺が 0.97〜1.06 の外 | `sheets_csv` で `scale` を見る。図面が実際と違う大きさで描かれている |
| `no_start` | 初めの置き方が決まらない | 登記の町字の名前と、町字の形・地番の点の名前の書き方の違いを調べる |
| `no_reference` | 初めの置き方のまわり 180m に建物の点が 50、道路の点が 30 無い | 初めの置き方が市街地から外れている |
| `small` | 道・水路を除いた筆が 10 未満の図郭 | |
| `not_land` | 道・水路・長狭物・無地番の筆。合わせる対象にしない | |

`truth` の項目:

| 項目 | 意味 |
| --- | --- |
| `confident`・`estimate` | 段ごとに、地番図と比べた筆の数（`checked`）、中心の誤差の中央値、1m 以内・5m 以内の割合、30m 超の割合 |
| `sheets_checked` | 地番図と比べられる筆が 5 つ以上ある図郭の数 |
| `start_within_100m` | そのうち、初めの置き方が正しい位置から 100m 以内の図郭 |
| `top1_by_reason` | 理由ごとの図郭の数と、採否に関係なく 1 位の置き方が正しい（誤差の中央値が 5m 以内）図郭の数 |

### 4. 全部を回して足す

標本の `gate.ok` が `true` なら、全部を回します。自治体の地番図と比べた確信ありの筆が 200 以上あるときは、5m 以内の割合が 90% を下回るか、30m を超える筆が 1% を超えると `gate.ok` が `false` になります。200 に満たないときは、`truth` の値を見て決めます。`truth` の `confident` は、公開する筆（`removed` を除いた筆）で測ります。

```bash
$G run 23203
```

`gate.ok` が `true` なら、`cities.yml` に市区町村コードと名前を足す PR を出します。PR の本文に `report` の `share`・`overlap`・`anchors_hit`・`anchors_5m`・`truth` を書きます。公開は、マージのあとに `scripts/georef.sh` が行います。

### 大きい市区町村を分けて回す

1〜4 周目は図面（XML ファイル）ごとに独立しているので、図面で n 個に分けて別々の機械で計算できます。4 周目のあとの見直しは、ほかの図面の筆も使うので、`merge` が市区町村全体で行います。まとめた結果は、分けずに回したときと同じになります。

```bash
$G run 23203 --shard 1/3 --out parts     # 3 個に分けた 1 番目。周ごとの結果を parts/ に置く
$G run 23203 --shard 2/3 --out parts
$G run 23203 --shard 3/3 --out parts
$G merge 23203 --parts parts --out out   # まとめて report を出し、公開する形のファイルを out/ に書く
```

GitHub Actions の Georef はこの形で動きます。`city` に市区町村コードを空白区切りで渡すと、`targets.csv` の任意座標系の筆の数から分ける数を決め（1 個あたり筆 6 万ほど）、分けた計算、市区町村ごとのまとめの順に進めます。評価の数字（`<city_code>.json`）はいつもリリースに置き、筆と図は公開の基準を満たした市区町村だけ置きます。`city` に `all` を渡すと、`targets.csv` のうち評価の数字がまだ無い市区町村を、筆の多い順に回します。1 回の実行で回すのは分けた数の合計が 250 までで、もう一度動かすと続きから進みます。`city` を渡したときは、データセットを作り直しません。

図郭の一覧と、図郭と筆の対応は、登記所備付地図の元の ZIP から作ります。ZIP の取得は市区町村ごとに 1 回だけで、作った表をリリース `georef-sheets` に置き、分けた計算とまとめはその表を読みます。表の名前には ZIP の sha256 から作る値が入るので、ZIP が更新されたときだけ作り直します。取得した ZIP の sha256 が `cadastral_maps.source_files` の記録と違うときは使いません。用意できなかった市区町村は、その実行の計算から外してエラーに表示します。

分けた計算の結果は 3 日間残ります。4 周目より後（見直し・筆ごとのまとめ・検査・公開する形）だけを変えたときは、`city` と一緒に `parts_run` へ前の実行の番号を渡すと、計算を飛ばしてまとめだけをやり直します。

`targets.csv` は、位置合わせの候補の市区町村と、任意座標系の筆の数です。

## 方法を変えて確かめる

変える前と後のコードで、同じ標本を別々の `WORK` に回し、`compare` で比べます。標本には、地番図のある市区町村（精度を見る）と無い市区町村（増える筆を見る）の両方を入れます。

```bash
git stash                     # 変える前のコード
for C in 13215 23110 13219 23203; do WORK=/tmp/before $G run $C --sheets 40 > /dev/null; done
git stash pop                 # 変えた後のコード
for C in 13215 23110 13219 23203; do WORK=/tmp/after $G run $C --sheets 40 > /dev/null; done
$G compare /tmp/before /tmp/after
```

`compare` は、両方にある市区町村を合計し、`verdict` に `adopt` か `reject` を出します。`adopt` になる条件は次の 4 つです。満たさなかった条件は `fails` に出ます。

- 確信ありの割合が 2 ポイント以上増える
- 地番図と比べた 5m 以内の割合が 96% 以上、または変える前以上
- 30m 超の割合が増えない
- 重なりの最大が 2% 以下、または変える前以下

`adopt` になった変更は、`VERSION` を 1 つ上げて PR を出します。PR の本文に `compare` の JSON を貼ります。`check` の結果（`check.json`）は方法に依らないので、材料を集め直さずに `/tmp/before` から `/tmp/after` へ市区町村のディレクトリごと写して使えます（写すのは標本でない方の `<市区町村コード>/` だけ）。

## 作業ディレクトリの中身

| ファイル | 中身 |
| --- | --- |
| `p.parquet` ほか | 材料（下の表） |
| `check.json` | `check` の結果。`per_sheet` に図郭ごとの行 |
| `files` | 標本に選んだ図面（標本のときだけ） |
| `p1.pkl`〜`p4.pkl`、`*.pkl.d/` | 周ごとの図郭の置き方。`*.pkl.d/` は図郭 1 枚ごとの途中結果 |
| `before.parquet`・`recheck.pkl`・`spring.pkl` | 見直す前の筆の結果、見直したあとの図郭の置き方、街区どうしの相対位置整合で加えたあとの置き方 |
| `p1.parquet`〜`p4.parquet` | 周ごとの筆の結果（`level`・`margin`・代表点・形）。`p4.parquet` は見直したあとの結果で、確信ありの筆は、アフィン変換で直したあとの位置 |
| `*.log` | 各段の出力。失敗したときは JSON の `tail` に末尾が出る |
| `metrics.jsonl`・`report.json`・`sheets.csv` | 評価の数字、`report` の結果、図郭ごとの表 |

計算をやり直すときは、やり直す段より後のファイル（`p2.pkl` からなら `p2.*`・`p3.*`・`p4.*`・`coarse2.pkl`・`before.*`・`recheck.pkl`・`metrics.jsonl`）を消して `run` を動かします。

## 材料の形

`prepare.py` が作業ディレクトリに作ります。同じ形のファイルを置けば、別の配布元の図面でも `run` が動きます。形（`g`・`lg`）は WKB です。

| ファイル | 列 | 中身 |
| --- | --- | --- |
| `p.parquet` | `city_code`・`file`・`fude_id`・`oaza`・`chome`・`koaza`・`chiban`・`crs`・`g`・`lg` | 筆。`lg` は図面の中の座標（m、x が東、y が北）の形、`g` は公共座標の筆の経緯度の形。大字（`oaza`）だけでは町字の形・小地域・地番の点のどれにも当たらず、字（`koaza`）をつなぐと当たる筆は、つないだ名前を `oaza` に入れて `koaza` を空にする |
| `sheet_fude.parquet` | `file`・`fude_id`・`sheet` | 筆がどの図郭にあるか |
| `sheet.parquet` | `file`・`sheet` ほか | 図郭の一覧 |
| `town.parquet` | `oaza`・`chome`・`koaza`・`shape_method`・`g` | 町字の形（経緯度） |
| `sa.parquet` | `key_code`・`city_code`・`area_name`・`g` | 町丁目の境界（経緯度） |
| `b.parquet`・`r.parquet` | `g` | 建物の外形と道路の中心線（経緯度） |
| `isj.parquet` | `oaza_chome_name`・`koaza`・`block_number`・`lng`・`lat` | 地番（親番）の点 |
| `anchors.json` | `[city_code, 所在, lng, lat]` の配列 | 地価公示・地価調査の地点 |
| `truth.parquet` | `file`・`fude_id`・`lng`・`lat` | 地番図で対応が付いた筆の重心。無い市区町村は 0 行 |

## スクリプト

| スクリプト | 役割 |
| --- | --- |
| `georef.py` | 上のコマンド |
| `calibrate.py` | 確信ありの線（次点との差の下限）を決めるときに、線の引き方ごとの採る筆の数と正しい割合を、地番図で答えの分かる図郭で出す |
| `run.sh` | `georef.py run` を呼び、公開する形の Parquet・評価の JSON・図を出力ディレクトリに書く。`scripts/georef.sh` が使う |
| `prepare.py` | 材料を集める |
| `sheets.py` | 図郭の一覧と、図郭と筆の対応を用意する |
| `pass1.py`〜`pass4.py`・`coarse2_run.py` | 1〜4 周目の計算 |
| `recheck.py` | 4 周目のあとに、確信ありの図郭・街区と、次点と差がつかなかった図郭を、道路と隣の筆も使って見直す |
| `spring.py`・`spring_model.json` | 見直しのあとも決められない図郭を、街区ごとの候補と街区どうしの相対位置の整合（バネ整合）で合わせ直し、線形モデルで確かな街区だけを加える |
| `analyze.py`・`evaluate.py` | 周ごとに筆の結果と評価の数字を作る |
| `fit.py` | 建物と、座標の付いた筆に合わない筆に、公開しない印を付ける |
| `town.py` | 見直しのあとの `analyze.py` で、図面に書かれた町丁目から遠く離れた図郭・街区の筆に、公開しない印を付ける |
| `part.py` | 見直しのあとの `analyze.py` で、図郭・街区の中でそこだけずれている筆のかたまりに、公開しない印を付ける |
| `adjust.py` | 4 周目の `analyze.py` で、公開する確信ありの筆を、まとまりごとのアフィン変換で直す |
| `core.py`・`align2.py`〜`align4.py`・`blocks.py`・`coarse2.py` | 置き方を探す計算 |
| `export.py`・`figure.py`・`gate.py` | 公開する形の Parquet、航空写真に重ねた図、公開の基準 |
