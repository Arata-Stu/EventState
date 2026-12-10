# Semantic共同微調整：クラス重み×履歴方針の4条件

2026-12-10実装。M3ED共通train3／公開val2、seed0。E1 Encoder＋LSTM（h蒸留）・12層後スキップを同じ元checkpoint／h-headから共同微調整する。Stage1を新規に学習する実験ではない。Macではstdlibの契約・集計テストだけを実行し、Torch数値テスト・学習・評価はサーバーで行う。

2026-12-11に全4条件の完了行と全体/Q1〜Q5の66値を受領。[結果は実験台帳の§144](experiment_results.md)。重み付きkeepは通常keep比全体+0.280/Q1+0.461ptだが、履歴効果は全体+0.029/Q1+0.012ptで、推論時の記憶利用強化は未確認。全体/Q1主評価最高は通常CE reset。クラス別CSV・自然ROI値と実予算raw JSONは未受領。元Stage1のRGB/BGR教師入力は別監査待ち。以下は再現手順であり、完了済み学習を再起動する必要はない。

## 一括実行

```bash
cd /home/iASL/Arata_repo/EventState &&
git pull --ff-only &&
bash tools/run_semantic_class_weight.sh --follow --gpus 0,1,2
```

サーバーCPU数値テスト→4条件のsmoke各3更新→元の共通初期値へ戻す→4条件の本学習各1,000更新→公開val2全入力の推論・評価→集計、を順に実行する。空きGPU最大3枚へ1条件ずつ配り、4条件目は空いたGPUで開始する。`--follow` はバックグラウンド実行のログを起動端末に表示する。Ctrl+Cはログ追跡だけを終了し、学習は継続する。

別端末からの進捗確認：

```bash
cd /home/iASL/Arata_repo/EventState
bash tools/run_semantic_class_weight.sh --watch --gpus 0,1,2
```

smokeだけなら `--follow --smoke-only --gpus 0,1,2`。GPUを使わない設定表示は `--plan`、サーバー上の元重み／データ照合だけなら `--preflight`。実行中に別の重いジョブを同じGPUへ強制配置しない。Depthはこの実験に含まれない。

## 固定した4条件

全行、E1 Encoder＋LSTM（h蒸留）・12層後スキップ。

| 条件ID | 損失 | 学習時の履歴方針 |
| --- | --- | --- |
| `E1_b12_skip_semft_ce_keep` 通常CE・履歴保持 | 全11クラス1.0 | clip内BPTT、Streamは隣接clipへ状態値継承／境界detach |
| `E1_b12_skip_semft_ce_reset` 通常CE・毎窓リセット | 全11クラス1.0 | 毎入力窓で状態初期化 |
| `E1_b12_skip_semft_weighted_keep` 重み付きCE・履歴保持 | backgroundとroadを0.5、他を1.0 | 通常CEのkeepと同じ |
| `E1_b12_skip_semft_weighted_reset` 重み付きCE・毎窓リセット | backgroundとroadを0.5、他を1.0 | 通常CEのresetと同じ |

クラス順はbackground／building／fence／person／pole／road／sidewalk／vegetation／car／wall／traffic_sign。重み付きはindex0・5だけ0.5。M3EDのCityscapes skyはbackgroundへ変換済みで、独立したskyクラスはない。ignore255は分子・分母の両方から除く。

損失は `sum(w[target] * CE) / sum(w[target])`。Random／Streamの両clipを合わせた共通分母を先に計算し、逐次backwardする。通常CEも同じ経路で全重み1.0とし、元の有効画素平均CEと一致させる。road／backgroundと他クラスの相対重みは1:2。全クラス一律に重みを変えても目的関数の倍率が変わらない正規化であり、勾配normの同一性を保証するものではない。

## 初期値・予算・分割

- 元モデルは `E1_b12_skip_seq32` の追加10,000更新済みStage1。元h-headとともに完了済み `outputs/sequence_retention_review_20261209` のsource chainからSHA照合して読み込む。既存jointFTの学習済みモデルは初期値に使わない。
- 旧共同微調整と同じT32、Random1＋Stream1、64窓/update。smoke各3更新の状態は本学習へ引き継がず、本学習各1,000成功更新／64,000入力窓、fresh optimizer／状態で固定最終更新を選ぶ。全4条件の実入力・ラベル・スケジュール・元重み／head hashと成功更新数を照合する。
- FP32既定（sig-gpu5のV100向け）、encoder／LSTM／headを更新し、蒸留用projectorは固定。encoder・LSTM学習率1e-5、head1e-4、AdamW weight decay0.01、gradient clip1.0。cuDNNの実LSTM leafだけはdropout0を検査してtrain mode、他はeval modeのまま勾配計算する。
- trainはpenno_big_loop／penno_small_loop／city_hallの3系列。評価はrittenhouse／ucity_small_loopの公開val2。疑似ラベル使用。評価系列で学習・checkpoint選択をしない。CUDA bilinear backward等によりモデル更新のbitwise一致は保証しないが、入力／ラベルの対応と予算は固定する。

## 評価・保存

評価側のクラス重み・クラス集合・活動量群は変更しない。各群の混同行列を合算してから通常のIoUを計算し、union0のクラスは未定義（JSON null／CSV空欄）とする。

- 全4モデル：全体・Q1〜Q5、全11クラスのIoU／precision／recall／支持画素数、車→road誤分類、車の偽陽性。
- keep学習の2モデル：連続推論と同じheadの毎窓resetを両方測定。reset学習の2モデル：毎窓resetを主評価。計6読み出し×6群。
- 損失ごとの履歴効果、keep学習−reset学習、重み付き−通常CE、および履歴効果／学習方針差の差を保存する。クラス再配分の改善と記憶利用の改善を分けて解釈する。
- 既存の同じ自然低活動2区間と固定ROIも評価し、保持／回復時の車precision／recall・偽残存を記録する。固定ROIは同一物体の追跡や退出annotationではない。

既定の出力は `/home/iASL/Arata_repo/EventState/outputs/semantic_class_weight_20261210/`。親ログは同名`.log`。

| ファイル | 内容 |
| --- | --- |
| `plan.json` | 全4条件・重み・元重み／データ／実装SHA・予算 |
| `full/<arm>/attempt-*/train.jsonl` | 各更新のCE・勾配・クラス別画素数／無重みCE総量／重み付きCE総量・共通分母 |
| `full/<arm>/attempt-*/training_summary.json` | 成功更新・実入力数・重み／損失設定・初期値／入力hash |
| `evaluation/<arm>/attempt-*/report.json` | 全群・全クラス・系列別・自然区間／ROI、評価支持hash |
| `summary.json` | 全4条件の検証済み集計と2×2比較 |
| `comparison.txt` | 端末表示用の全体・Q1〜Q5比較 |
| `comparison.csv` | 6読み出し×6群のmIoU／全11クラスIoU／車precision・recall |
| `_SUCCESS` | 全smoke・本学習・評価・予算／支持照合・集計完了 |

```bash
cat /home/iASL/Arata_repo/EventState/outputs/semantic_class_weight_20261210/comparison.txt
```

現在工程の残り時間とJST終了見込みは今回の速度から表示する。4条件目が待機中なら同じkeep/reset方針の実測を使える時だけ推定し、外部GPU待ち・初期照合・最終書出しは除外する。後続工程が未計測なら全体ETAは未確定と表示する。

同じコード／planのまま再実行すると成功済み条件をSHA照合して再利用する。未完了attemptは保存し、新attemptで共通初期値からやり直す。既存の旧2条件の出力には書かない。旧tagの実装SHA固定planを新コードへ付け替えて再利用しない。

## 検証の境界

実装時点ではMacで新4条件18件を含むSemantic系stdlib計63件が成功。Python10ファイルAST、shell構文、4条件のplan-only表示も確認した。重み付きCEと共通分母の勾配一致、欠損ラベル、実encoder／LSTM／head更新、native評価の数値fixtureはサーバーCPUテストへ追加し、一括コマンドの学習前に実行する。2026-12-11の受領で新4条件の全工程完了と表示精度を確認したが、raw成果物・実予算・VRAM・所要時間の直接再照合は未了。
