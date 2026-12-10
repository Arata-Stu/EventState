# T512共同RGB蒸留と同予算の対照実験

2026-12-09実装。VRAM探索で逐次＋ViT再計算はT592成功/T608 OOM、T512はallocated25.59/reserved28.16GiBだったため、T512を本学習へ使う。**2026-12-10に全学習・評価の完了ログを受領。2026-12-10に全102値も受領し台帳§139へ保存。** Macでは軽量検証のみ、Torch/CUDAはサーバーで実行する。

## 実行

```bash
cd /home/iASL/Arata_repo/EventState &&
git pull --ff-only &&
bash tools/run_long_sequence.sh --follow --gpus 0,1,2
```

CPU数値テスト→3条件smoke各3更新→同じ元重みへ戻す→本学習各625更新→新しいz/h Semantic head各3条件（計6head）→同じh-headの毎窓リセット評価、まで一括実行する。train3のみ、seed0。空きGPUを最大3枚使い、各独立条件を1 GPUへ配る。Depthは含まない。

ログは `/home/iASL/Arata_repo/EventState/outputs/long_sequence_20261209.log`。起動端末へそのまま流れ、Ctrl+Cは表示だけを終えて学習は継続する。別端末：

```bash
cd /home/iASL/Arata_repo/EventState
bash tools/run_long_sequence.sh --watch
```

集計は `outputs/long_sequence_20261209/summary.json`、Stage1は同`full/summary.json`、Semanticは同`semantic/summary.json`。GPU測定用の旧probeを再実行するコマンドではない。

## 3条件と比較予算

全てE1 Encoder＋LSTM（h蒸留）・12層後スキップ。元は同じ追加10,000更新済みT32重み `outputs/stage1_sequence_length_full_20261208/m3ed_E1_b12_skip_seq32_w1/checkpoints/step_00010000.pt`。完了済みStage1のplan/receipt/元重みと、完了VRAM探索のT512成功trialを再照合する。

| 条件ID・条件名 | T | 勾配蓄積 | T内の時間勾配 | 本学習更新数 | 入力窓数 |
| --- | ---: | ---: | --- | ---: | ---: |
| `E1_b12_skip_long32_a16` E1 Encoder＋LSTM（h蒸留）・T32短系列対照 | 32 | 16 | clip内32窓、clip間detach | 625 | 640,000 |
| `E1_b12_skip_long512_d32` E1 Encoder＋LSTM（h蒸留）・T512/勾配32窓 | 512 | 1 | LSTM内で32窓ごとdetach、状態値は継承 | 625 | 640,000 |
| `E1_b12_skip_long512` E1 Encoder＋LSTM（h蒸留）・T512/全区間勾配 | 512 | 1 | clip内512窓を切らず接続 | 625 | 640,000 |

Random1＋Stream1を順にforward/backwardし、全条件1,024窓/update。T32では16組を蓄積して1回更新する。Stream状態値はclip間で継承し、clip境界ではdetachする。smokeの3更新/3,072窓は本学習に引き継がず、全条件を共通元重みとfresh optimizer/scaler/state/RNGへ戻す。

主比較は**同じT512入力のdetach32対full512**。両者の実イベント/教師tensor hash・時計/系列/開始flagのhash、全3条件の初期モデルtensor hash、成功更新数・試行数・入力数を照合する。T32対512は同じ更新/入力予算だが、Randomの独立clip数・初期化回数・サンプリングも変わるため、勾配長だけを隔離した比較とは呼ばない。旧10,000更新のT32や旧headを対照へ流用しない。

両T512条件でencoderは512窓をまとめて計算する。既存汎用trainerのdetach指定はencoder自体も分割するため、専用trainerで全clip forwardを維持し、実PatchwiseLSTMの内部だけへdetach32を設定する。ViT12blockのactivation checkpointingを全3条件へ適用する。モデルの重みkey・推論構造は変えない。

## 学習・評価の詳細

encoder/LSTM/h-projectorを同時更新する基本RGB h蒸留。教師は既存DINO特徴cache、mask/Cross/z損失は追加しない。元のAdamW/base LR/weight decayを使い、全3条件共通の625更新cosine schedule、warmup6更新（smoke3更新ではwarmup1）を使用する。FP16、GradScaler初期scale128/growth interval10^9。旧probeの動的scaler設定と同一とは扱わず、今回の3条件を同じ設定にそろえる。非有限loss/勾配、AMP skipは黙って入力数を増やさず失敗保存し、厳密な625成功/625試行/640,000窓を要求する。

M3ED共通train3はpenno_big_loop、penno_small_loop、city_hall。公開val2はrittenhouse、ucity_small_loop。Stage1はtrain-only固定最終更新選択、Semanticは既存の共通protocol・11クラス疑似ラベル・活動量群を使う。新しいz/h headを各条件で学習し、全体/Q1〜Q5のz、連続h、同じh-head毎窓reset、h−zと履歴効果を保存する。これは汎用凍結特徴の下流評価で、Semantic CEをencoderへ返すjointFTではない。自然の同一物体保持を直接測るROI診断や動画は今回に含まない。

workerは新attemptへ保存し、成功済みcheckpoint/headだけhash照合して再利用する。元重み・旧probe・旧実験出力は変更しない。未完了partialを消さず、再起動時はその条件を新attemptの共通初期値から実行する。学習中の途中重みからのresumeは行わない。checkpoint、入力trace、loss/cosine/勾配・VRAM・scale・実予算・状態carry・学習前後weight hashを保存する。

Stage1は現在の更新速度から現条件/現工程の残り時間とJST終了見込みを表示する。本学習開始時はT512 probeの成功更新時間を参考値として出し、今回の実測で更新する。Semanticでは表示中のtqdm区間の残り時間とJSTを表示する。全pipelineの終了時刻は未計測の後続工程がある間は未確定とし、GPU/容量待ち・保存/最終照合は分ける。測定前の総所要時間は断定しない。

## 実装時の検証

Macで新規stdlib20件・既存sequence-length9件の計29件、Python8ファイルAST、shell構文とplan/CLI表示を確認した。初期値/実入力/時計/予算照合、成果物保全、並列GPU予約と工程順序を含む。Torch数値テストと実GPU smoke/本学習/新Semantic精度は未実施で、上のサーバーコマンドが自動実行する。
