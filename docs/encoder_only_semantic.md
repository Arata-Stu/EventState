# 学習時LSTM・推論時encoderのみのSemantic再評価

2026-12-06実装。現行の共通Stage 1で学習済みのencoderを固定し、LSTMを実行せず最終zだけを抽出して、新しいSemantic linear headを学習する。Stage 1の再学習はしない。DSEC・M3ED×次の4条件で計8評価ジョブ。

| 条件ID・条件名 | 再利用するStage 1出力 |
| --- | --- |
| `E1` E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM | `outputs/stage1_joined_baseline_full_20261107/{dataset}_E1_w1/` |
| `E1_convlstm` E1 Encoder＋LSTM（h蒸留）・ConvLSTM | `outputs/stage1_temporal_full_20261115/{dataset}_E1_convlstm_w1/` |
| `E2` E2 Encoder＋LSTM（z+h蒸留）・Patchwise LSTM | `outputs/stage1_joined_baseline_full_20261107/{dataset}_E2_w1/` |
| `E1_b12_skip` E1 Encoder＋LSTM（h蒸留）・12層後1個スキップ | `outputs/stage1_final_skip_full_20261128/{dataset}_E1_b12_skip_w1/` |

全てseed 0、99,999更新の最終チェックポイントを使う。共通train35／3の由来・時間モデル・蒸留目的をロード時に確認する。途中LSTMがある構成のzとは異なるので、4段などはこの比較に含めない。

## サーバーで起動する

変更を同期した後、sig-gpu5で実行する。

```bash
cd /home/iASL/Arata_repo/EventState
git pull --ff-only
bash tools/run_encoder_only_semantic.sh --follow 0,1,2
```

空いているGPUを使って独立条件を並列実行する。既存の計算やSemantic workerが割り当てられたGPUは使わず、空きを待つ。起動前にサーバーで小さいtensor／cache provenanceテストを実施する。MacでTorch・学習は実行していない。

起動した端末へログを流し、`outputs/encoder_only_semantic_20261206.log` に保存する。Ctrl+Cはログ表示だけを終了し、別sessionの学習は続く。再表示は次のとおり。

```bash
cd /home/iASL/Arata_repo/EventState
bash tools/run_encoder_only_semantic.sh --watch 0,1,2
```

`--status` は一度だけ進捗を表示する。`--preflight` は実データ・重み・対照を確認し、学習や出力作成はしない。出力先等を変える場合は `env/bin/python tools/run_encoder_only_semantic.py --help` の引数を使う。単なる計画表示は引数なしで実行でき、Torchやデータは不要。

初期の全体所要時間は、近いh用Semanticの過去実測（DSEC約1.08時間／件、M3ED約2.05時間／件）を用いると3 GPUで約5.2時間。これはzの実測ではなく、GPU・容量待ち、起動時の照合は含めない暫定値。同じデータセットのzジョブが完了したら、その壁時計実測の中央値で残りを更新する。使用可能と仮定するGPU数、対象工程、JSTの概算終了時刻を表示する。参考時間を超過したactive jobの全体ETAは再計測待ちとし、tqdmの1区間だけの残り時間と区別する。

## 評価と記録

- DSECは既存の6 train／2 devで50 epochの開発学習を行い、選んだ期間で8 trainへrefitして公式test3系列を評価する。
- M3EDは既存の3 train／公開val2、同じ疑似ラベル・linear CE・50 epochの最良headを評価する。
- 生の最終zを使い、h用headやE1の未学習z projectorを流用しない。正規化・DSEC crop/pad・M3ED native target・FP16保存条件を維持する。
- 全体・活動5群Q1〜Q5を記録し、入力時刻・GT・有効画素・クラス支持数・活動割当のhashを現在の対照と照合する。旧splitの結果は代用しない。
- cache、head設定、評価reportに `feature=z`、`encoder_only=true`、`readout=encoder_only_z` とbackbone hashを記録する。LSTMを実行した従来のz cacheは流用しない。
- 現在のE0／zと各モデルのh評価を照合して再利用し、z−E0とz−自モデルhのポイント差を出す。古い特徴cacheが削除済みでh対照のbackbone hashまで再確認できない場合は `archived_head_only` と明示し、同一backbone確認済みとは扱わない。head/report/support自体の照合は省略しない。
- 成功したworkerが今回作った専用UUID特徴cacheだけを解放する。学習済みbackbone・head・reportは保存し、失敗時のpartial cacheや既存の別実験は削除しない。

出力は `outputs/stage2_encoder_only_semantic_20261206/`。各 `{dataset}_{condition}/verified.json` に検証済みheadとスコア、`summary.json` の `encoder_only_z` に結果、`baseline` にE0、`retained_h` にh対照、`comparisons` に差と対照の検証範囲を保存する。全requested workerの正常終了と照合後だけ親 `_SUCCESS` を作る。同じ入力・出力で再実行すると完了headを検証して再利用し、失敗attemptは残して新しいattemptを作る。

8評価ジョブは、DSECの開発学習＋refitを別々に数えると12回のhead fit。履歴リセットの追加評価や新しいStage 1は今回実行しない。全checkpointをロードしてencoderだけを呼ぶため未使用LSTM重みはGPUに残り、この実行のVRAMをencoder単独配備時のVRAMとして報告しない。

ローカルでの確認はstdlibテスト・構文検査・read-only計画表示。新しい実スコア、実GPUでの完走と実時間はサーバー実行待ち。
