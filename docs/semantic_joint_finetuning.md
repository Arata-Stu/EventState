# M3ED Semantic共同微調整：履歴保持／毎窓リセット

2026-12-09実装。Semantic CEをencoder＋LSTM＋既存linear headへ返し、時系列部をタスクと一緒に学ぶ比較。**汎用表現の凍結probeとは別のタスク適応実験**として記録する。実データ学習・GPU精度・速度・VRAMはサーバーで確認する。

## 条件と予算

初期値は両条件とも `E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・12層後1個スキップ・T32の追加10,000更新済み重みと、そのモデル自身のh用linear head。既存の `sequence_retention_review_20261209/plan.json` から取得し、Stage 1／Semanticの完了receipt・hash・正式split・prepared data snapshotまで再照合する。元実験の重み・head・レポート・失敗partialは変更しない。

| 条件ID・条件名（共通E1 Encoder＋LSTM〈h蒸留〉・12層後スキップ・Semantic共同微調整） | Random入力 | Stream入力 | 主評価 |
| --- | --- | --- | --- |
| `E1_b12_skip_semft_keep` 履歴保持 | clip開始でreset、32窓BPTT | 同一系列内で状態継承、32窓clip境界でdetach | 系列先頭から連続推論 |
| `E1_b12_skip_semft_reset` 毎窓リセット | 毎窓直前に状態をNone | 毎窓直前に状態をNone | 毎窓リセット推論 |

- M3ED共通train3だけで更新し、公開val2（Rittenhouse／UCity）は評価に使う。参照はInternImage由来11クラス疑似ラベル。旧M3ED train4／val1設定を継承しない。
- seed0。各更新T32×Random1＋Stream1＝64入力窓。Randomは有効ラベルを含むclip、Streamは系列内連続clip。未ラベル窓も必ずforwardして状態を更新する。Streamの系列末32窓未満の端数は利用せず、除外数を記録する。
- 既定smoke各3更新→**初期値へ戻して**本学習各1,000更新＝64,000入力窓。smoke重みは本学習へ引き継がない。両条件とも同一初期重み・head、fresh AdamW、encoder/LSTM LR `1e-5`、head LR `1e-4`、weight decay `0.01`、勾配clip `1.0`、一定LR。
- 損失は2branch合計の有効ラベル画素数で正規化したSemantic CEだけ。RGB蒸留・mask・Crossは加えない。RGB教師はforwardせず、教師特徴cacheも読まない。蒸留projectorは更新対象外。
- augmentationなし。元GEP360×640を行4:356へ明示的crop、元Stage 1統計で正規化。encoder／headはeval mode、実`nn.LSTM`だけcuDNN backwardに必要なtraining modeにし、LSTM dropout=0を検査する。これでdropout/drop-pathを無効にしたままencoder／LSTM／headへ勾配を返す。全体をevalにしたままではcuDNN LSTM backwardを実行できないため、実セルのmodeを個別設定する。
- **既定FP32、GradScalerなし**。引き継ぎのsig-gpu5はTesla V100×3でnative BF16非対応のため、旧BF16既定を訂正した。BF16は対応GPUで明示指定した場合だけ使う。非有限loss／勾配／更新重みでは停止し、入力を飛ばして続けない。実際のschedule・正規化入力tensor・ラベル内容／支持画素・初期値のhashと、成功更新数＝optimizer試行数＝予定更新数・実入力64×更新数が両条件で一致することを親が要求する。CUDA演算のbitwise決定性までは保証しない。
- 最初の更新でencoder／LSTM／headそれぞれに非ゼロ勾配と実際の重み変化を要求する。本学習checkpointは固定最終更新で選び、val-best選択はしない。初期h headは過去に公開valで選択された既存headであり、完全な未使用holdoutではない。

## サーバーで一括実行

変更をサーバーへ同期後、sig-gpu5で実行する。

```bash
cd /home/iASL/Arata_repo/EventState &&
git pull --ff-only &&
bash tools/run_semantic_joint.sh --follow --gpus 0,1,2 \
  --precision fp32 --tag 20261209_fp32
```

既存処理を停止せず、空きGPUに2条件を別々に割り当てる。最大2 GPU並列、空きが1枚なら順次処理。起動時にサーバーCPUの小tensorテストを実行後、両smoke→両本学習→両評価→入力・予算・支持の照合とsummary保存まで実行する。

上のコマンドのログは `outputs/semantic_joint_20261209_fp32.log` に保存し、起動端末へ継続表示する。Ctrl+Cは表示だけを終了し、バックグラウンド処理は継続する。ワーカーが例外終了した場合は末尾60行も親ログへ自動表示する。

```bash
# 別端末で状態・ETAを追跡
cd /home/iASL/Arata_repo/EventState
bash tools/run_semantic_joint.sh --watch --gpus 0,1,2 --tag 20261209_fp32

# 生ログを追跡
tail -n 60 -F outputs/semantic_joint_20261209_fp32.log
```

残り時間とJST終了見込みは、現在工程の実測速度から各workerで更新する。未計測の後工程、GPU待ち、最終照合は分け、未計測なのに全体終了時刻を確定しない。今回の共同微調整は旧凍結head学習と計算量が異なり、旧所要時間をそのまま転用しない。

```bash
# 読み取りだけの計画表示／サーバー入力照合
bash tools/run_semantic_joint.sh --plan
bash tools/run_semantic_joint.sh --preflight

# smokeだけで終了
bash tools/run_semantic_joint.sh --follow --gpus 0,1,2 --smoke-only \
  --precision fp32 --tag 20261209_fp32

# 旧BF16 planのsmoke失敗後も元成果物を残し、FP32の別planへ切り替える
bash tools/run_semantic_joint.sh --follow --gpus 0,1,2 \
  --precision fp32 --tag 20261209_fp32

# 本学習を各10,000更新に変更する場合も別の出力先
bash tools/run_semantic_joint.sh --follow --gpus 0,1,2 \
  --steps 10000 --tag 20261209_u10000
```

同一コマンドの再実行は、成功印・plan SHA・全成果物SHAを照合した完成済み工程を再利用する。未完了attemptは保全して新attemptで初期値から再開する。optimizer／状態の途中resumeは行わない。同じtagで予算・LR・精度・元入力が変わった場合は停止する。

smokeへ進んだ旧 `semantic_joint_20261209/` にはplanが保存されている。精度とLSTM modeの修正後はこれを上書きせず、上記の新tag `20261209_fp32` を使う。元の失敗ログ・partialは保持する。実`PatchwiseLSTM`のCPU／CUDA backwardテストを追加している（CUDAケースはCPU起動前テストでskip、実GPU確認は別）。必要なら空きGPU上で単独確認できる。

```bash
CUDA_VISIBLE_DEVICES=0 env/bin/python -m pytest -q \
  tests/test_semantic_joint_training_server.py::test_real_patchwise_lstm_cuda_cudnn_backward
```

2026-12-09の初回起動は、活動manifestのcanonical内容SHAとファイルSHAの混同でplan保存前に停止した（台帳§129）。この不具合は、内容identityと元Semantic snapshotのraw SHAを区別して両方照合するよう修正済み。このtraceだけなら修正を同期して同じコマンドを再実行でき、既存データや出力を削除する必要はない。修正前後でmanifest本体や元学習済み重みは変更しない。

## 評価と判定

各新checkpointは学習した自身のh headで評価する。公開val2の全native窓を収録先頭から更新し、有効ラベル時刻だけ採点。全体／Q1〜Q5と系列別のpooled confusion、mIoU、car IoU／recall、車→道路を保存する。履歴保持学習モデルは連続／同じheadの毎窓resetを併記し、reset学習モデルは訓練と同じ毎窓resetを主評価とする。

自然低活動の既知2区間はprefix／Q1／recovery・経過秒bin・UCity固定ROIを別集計する。keep学習モデルは連続と開始時1回reset、reset学習モデルは毎窓reset。参照非car画素上のcar偽陽性も保存し、車が動いた後の偽残存を確認できる。固定ROI・選択2区間・疑似GTであり、instance追跡や退出時刻の自動認定ではない。

評価精度は直近retention診断と同じbackbone FP32→特徴FP16丸め→head FP16 AMPで両条件をそろえる。元の全val凍結cache評価はbackboneにもAMPを使っているため、その保存mIoUを同精度の対照とは呼ばない。今回のkeep/reset学習比較は同じ評価経路を使う。

主判定は保持学習の絶対認識精度と、reset学習に対する差。同じkeep-trained headの保持−reset差だけが増えても、reset側の悪化で説明できる場合は保持改善としない。現在zを強めるだけでタスク精度が上がる可能性もあり、自然区間の保持と更新を合わせて確認する。

```text
outputs/semantic_joint_20261209_fp32/
  plan.json
  status.json
  smoke/{keep,reset}/attempt-*/
  full/{keep,reset}/attempt-*/checkpoint.pt
  full/{keep,reset}/attempt-*/training_summary.json
  evaluation/{keep,reset}/attempt-*/report.json
  evaluation/{keep,reset}/attempt-*/frames.csv
  logs/{smoke,full,evaluation}-*/
  summary.json
  _SUCCESS
```

`_SUCCESS` は両学習の入力・ラベル・初期値・更新予算と、3主評価／対照の対象時刻・ラベル・活動群・画素支持を照合した後にだけ生成する。新規動画は今回の一括処理には含めない。
