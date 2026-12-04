# 土台（データ・分割・ラベル・評価手順）

担当：土台
日付：2026-12-04

揺らぎ族7現象の独立研究で全担当が共通して使う土台です。
対象は rot_flip、sasa_expose、sasa_bury、ss_form、ss_diss、
pocket_open、pocket_close の7現象で、定義は公開 MolCasta の
Docs/Ramac/phenomena.md 第2節そのままです。予測時点は
1、5、10、30、50、90 ns、時刻0は ATLAS 軌道の origin_frame=10 です。

予測の入力は時刻0の構造から得られる情報だけを使います
（Echizen の指示で、この研究では前段の MD を省略します）。
予測の前段として短い MD を走らせて、その軌道から特徴量を作る
方法は使いません。ATLAS の軌道を使うのは教師ラベルの生成だけで、
これは従来どおりです。土台の特徴量もベースラインも、この前提で
用意しています。

## データ

- ATLAS の解析版軌道30タンパク質（各3レプリカ）を使います。
  KineScope のときにこの仮想マシンへ取得済みだった MiniTopol の
  ワークスペース（g05_atlas_workspace 29件、gam と k75 の
  ワークスペースから各1件）を再利用し、新規の取得はしていません。
- 軌道は 0.1 ns 間隔で、時刻0はフレーム10、予測時点は
  フレーム 20、60、110、310、510、910 に対応します。

## 分割（固定）

- split.json が正式な分割です。タンパク質単位で
  学習用20件、検証用5件、評価用5件に分けました
  （seed 20261204 で並びを決めています）。
- 同じタンパク質が学習と評価に混ざることはありません。
  全担当はこの分割をそのまま使ってください。

## ラベル生成

- gen_labels.py が phenomena.md 第2節の定義どおりにラベルを作ります。
  溶媒露出（Shrake–Rupley、42点、プローブ 1.4 Å）と二次構造
  （Kabsch–Sander の水素結合エネルギーによる判定）の計算は、
  公開リポジトリ Models/Ramac/probe_t4m2_19mode.py の実装と
  同じものを使っています。
- pocket の近傍は、Cα 間距離が 8.0 Å 以下の残基（その残基自身を含む）
  の集合です。候補の条件は phenomena.md の値
  （pocket_open は近傍の平均 rSASA が 0.35 未満、pocket_close は
  0.15 以上、近傍の大きさは3以上）を使っています。公開コードの
  特徴量側の候補条件（0.30）とは違うので、混ぜないでください。
- 候補数（30タンパク質×3レプリカの合計）は、rot_flip 8,850件、
  sasa_expose 4,113件、sasa_bury 6,297件、ss_form 4,245件、
  ss_diss 6,075件、pocket_open 6,902件、pocket_close 9,630件です。
  陽性の割合は現象ごとに 1.9%（pocket_open）から
  23.8%（rot_flip）まで幅があります。
- ラベルのそろい具合は 2026-12-04 に check_labels.py で全件
  点検済みです。30タンパク質すべてで、3レプリカ×7現象のラベルと
  静的特徴量がそろっていました。統括チェックで不足が疑われた
  6o2v_A、6ono_C、7ead_A の3件は、いずれも学習用に入っていて、
  ラベルは欠けていませんでした（候補数はそれぞれ 1,868件、
  983件、1,771件）。

## 評価手順（固定）

- evaluate.py が唯一の評価スクリプトです。

  ```
  python evaluate.py --labels data/labels --split split.json --out results.json
  python evaluate.py --labels data/labels --split split.json --sizes 5,10,15,20
  ```

- 主指標は AUPRC です。AUROC、Brier スコア、ECE（等幅15ビン）も
  記録します。現象ごと・予測時点ごとの値と、全体の平均の両方を
  results.json に残します。モデルの大きさ、学習時間、推論時間、
  メモリ使用量も記録します。
- 学習データの量の効果は、学習用タンパク質を 5、10、15、20 件と
  変えて測ります（入れ子の部分集合で、順序は seed 12345 で固定）。
- 学習と評価は Google Colab の CPU セッションで実行します。
  evaluate.py は numpy と scikit-learn だけで動きます。
