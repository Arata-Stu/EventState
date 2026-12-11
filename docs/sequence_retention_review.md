# T16／T32：自然低活動で認識が崩れる過程を見る

2026-12-09にサーバー生成済みフォルダーを受領。親と2runの成功・8成果物hash・2,517入力の時計を照合した。[受領解析](sequence_retention_analysis_20261209.md)、[実験台帳§126](experiment_results.md#126-t16t32自然低活動レビュー前方車の出力保持が崩れる2026-12-09受領)を参照。以下は生成時の設計・手順。

2026-12-09実装。学習済みの `E1_b12_skip_seq16` と `E1_b12_skip_seq32`、共通構造はE1 Encoder＋LSTM（h蒸留）・12層後1個スキップ。新しい学習は行わず、検証済みz/h headを使って再推論する。実GPUの動画生成はサーバーで行い、Macでは軽量検証・合成UI確認と受領データの解析を行う。

## 比較と対象区間

3列×3行の同時刻動画を作る。

| 行 | 左 | 中央 | 右 |
| --- | --- | --- | --- |
| 参照 | RGB（学生へ入力しない） | GEPイベント | InternImage疑似ラベル |
| `E1_b12_skip_seq16` E1 Encoder＋LSTM（h蒸留）・12層後スキップ・T16 | z専用head | h履歴保持 | 同じh-head・開始時1回reset |
| `E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・12層後スキップ・T32 | z専用head | h履歴保持 | 同じh-head・開始時1回reset |

対象はM3ED公開valの既知2区間。予測や精度を見て選び直さず、保存済み全画面イベント活動量Q1の最長の内部区間を再利用する。

| 系列 | 物理的なQ1区間（source秒） | 長さ | 表示範囲 |
| --- | --- | ---: | --- |
| `car_urban_day_rittenhouse` | 255.84–285.88 | 30.04秒 | 前後5秒を含む40.04秒・1,001入力 |
| `car_urban_day_ucity_small_loop` | 257.56–308.20 | 50.64秒 | 前後5秒を含む60.64秒・1,516入力 |

低活動区間であり、停止理由や信号現示を自動認定するものではない。全評価系列の統計を置き換える比較でもない。元の選択は `docs/evaluation_records/20261125_semantic_low_activity_intervals.json`、活動量manifestのhash・threshold・全native時計を再照合する。

**状態は切り出し動画の先頭からではなく、収録系列の最初の入力から更新する。** 表示外・ラベルなし入力も飛ばさない。低活動開始の物理時刻直後の最初のイベント窓へ入る直前に、比較枝のh/cだけを一度消去する。その後は両枝の状態を更新し続ける。毎窓resetではない。

元の `outputs/stage2_sequence_length_semantic_20261208/` の4headとcheckpoint、T16再利用元、比較support、config/report/provenanceを再照合する。headは新規学習しない。zはencoderを直接実行してz専用headへ入力し、hとresetは同じh-headを使う。特徴のfloat16保存相当の丸めとheadのfp16を既存評価に合わせる。

## サーバーで実行

sig-gpu5で実行する。

```bash
cd /home/iASL/Arata_repo/EventState &&
git pull --ff-only &&
bash tools/run_sequence_retention_review.sh --follow --gpus 0,1,2
```

2系列を空きGPUへ1ジョブずつ割り当てる。最大2 GPU並列、新規学習は0。起動時のサーバーCPU小tensorテストで読出し・保存・ROI集計を確認してからGPU推論へ進む。他のGPU処理は停止しない。

`--follow` はログを保存して端末へ追跡表示する。Ctrl+Cは表示だけ終了し、推論は継続する。別端末からは次で確認できる。

```bash
cd /home/iASL/Arata_repo/EventState
bash tools/run_sequence_retention_review.sh --watch --gpus 0,1,2
```

warmupと表示・動画生成は処理量が違うため、工程ごとの実測速度から残り時間とJST終了目安を表示する。GPU待ち・初期照合・未計測の最終書出し/照合を含めた全体の終了時刻は未確定として区別する。現時点で実GPU所要時間は未計測。

読み取り専用の計画／実データ事前確認：

```bash
bash tools/run_sequence_retention_review.sh --plan
bash tools/run_sequence_retention_review.sh --preflight
```

既存の完成動画は同じplan・動画/CSV/HDF5/JSON hash・native PTSを照合して再利用する。失敗した `.partial-*` は消さず、新しいrender attemptを作る。異なるモデルや入力を同じ出力先に上書きしない。別試行には `--output outputs/sequence_retention_review_20261209_retry` を指定する。

## 閲覧と出力

Macへフォルダーごと転送して `index.html` を直接開く。HTMLにグラフデータを埋め込み、動画を相対パスで参照するため、閲覧にWebサーバーは不要。

```bash
rsync -av sig-gpu5:/home/iASL/Arata_repo/EventState/outputs/sequence_retention_review_20261209/ ~/Downloads/sequence_retention_review_20261209/
open ~/Downloads/sequence_retention_review_20261209/index.html
```

活動量と認識指標の両グラフをクリック／ドラッグしてシークし、←→でnative入力1コマ、Home/Endで端へ移動できる。車IoU・車recall・車→道路の誤分類率・全クラスframe mIoUを6予測で表示する。GT欠測や分母ゼロはNAとして線を切り、0埋めや時間補間をしない。低活動開始からの経過秒を表示する。動画は1920×1420で、ブラウザー表示時も比率を維持する。

```text
outputs/sequence_retention_review_20261209/index.html
outputs/sequence_retention_review_20261209/plan.json
outputs/sequence_retention_review_20261209/status.json
outputs/sequence_retention_review_20261209/_SUCCESS
outputs/sequence_retention_review_20261209.log
outputs/sequence_retention_review_20261209/runs/<episode_id>/render-*/comparison.mp4
outputs/sequence_retention_review_20261209/runs/<episode_id>/render-*/frames.csv
outputs/sequence_retention_review_20261209/runs/<episode_id>/render-*/metrics.json
outputs/sequence_retention_review_20261209/runs/<episode_id>/render-*/predictions.h5
```

CSVは全2,517表示入力と6予測の指標、活動量・reset有無を記録する。JSONは各区間と低活動開始後1秒ごとの混同行列を合計して指標を計算する。frame IoUの単純平均を区間IoUとは呼ばない。HDF5には6予測と参照ラベルを整数クラスIDのまま無損失保存する。

## 固定ROIの再集計と解釈

予測HDF5からGPUなしでROIを再集計できる。以下は画像全体（640×352）の例。動画で対象を確認した後、座標を変更する。座標は各パネル内の元画像上で、`[x0,x1)×[y0,y1)`。

```bash
env/bin/python tools/summarize_sequence_retention_roi.py \
  --review-root outputs/sequence_retention_review_20261209 \
  --episode m3ed_semantic_ucity_small_loop_sequence_retention \
  --roi 0 0 640 352
```

固定ROIや車クラスの指標は、同一物体の追跡正解ではない。車・カメラが動けば領域と物体の対応も変わる。人がRGB上の同じ車・可視性・移動・退出を確認するための診断であり、自動的に「同じ車を何秒記憶した」とは結論しない。

この比較で、認識がいつ崩れ、過去状態への介入の影響がどれだけ残るかを調べる。潜在状態に意味情報が残るのにheadが読めないのかまで確定するには、別の表現probe等が必要。参照もInternImage疑似ラベルであり、人工の欠測や新規の学習損失を追加した実験ではない。

## 局所イベント活動量でLSTMの更新を抑える比較（2026-12-11）

`E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・12層後スキップと既存h用分類ヘッドを固定し、通常更新と局所活動ゲート推論を比較する。両条件で系列先頭から同じイベント窓を処理し、同じViTトークンと残差係数αを使う。保持係数を `r = 2 ** (-a / a50)` とし、隠れ状態とセル状態をそれぞれ `r × 前の状態 + (1-r) × LSTMの更新候補` にする。残差枝は混合済みの隠れ状態から出力する。無発火時は前の状態を保持し、系列先頭ではゼロ状態から開始する。TESPECの活動量依存の減衰を推論時の状態更新に応用する。[TESPEC 式(7)](https://arxiv.org/html/2508.00913v1#S3.SS3)

`a` はモデルの入力範囲（640×352）を使い、正規化前のGEPで発火が表現された画素の局所比率から求める。既定では同じパッチと周囲1パッチの3×3近傍を平均し、画像端では範囲内のパッチだけを平均する。更新候補の重みが50%になる発火画素率 `a50` の初期値は1%。`--half-occupancy` と `--radius` で変更できる。既存GEPキャッシュには局所別の生イベント数がないため、発火した画素の比率を用いる。各画素の発火回数やイベント極性の違いによる重み付けは含まない。

コードをサーバーへ同期後、sig-gpu5で実行する。

```bash
cd /home/iASL/Arata_repo/EventState
env/bin/python -m tools.eval_sequence_activity_gate --follow --gpus 0,1,2
```

既定の `--source-plan` は `outputs/sequence_retention_review_20261209/plan.json`。同じUCity・Rittenhouse区間の入力時計とT32の重み・headの証跡を再利用する。`--plan` で設定だけ確認できる。起動時にサーバーCPUの小テンソルテストを実行し、2系列を空きGPUへ最大2並列で割り当てる。`--follow` はログを `outputs/sequence_activity_gate_20261211.log` に保存する。別端末では `tail -f outputs/sequence_activity_gate_20261211.log` で追跡できる。系列先頭からの状態更新と評価区間の残り時間・JST終了見込みは、各工程の実測速度で表示する。GPU待ち・モデル読込・最終照合を含む全体所要時間は未計測。

出力は `outputs/sequence_activity_gate_20261211/summary.json` と各系列の `metrics.json`・`frames.csv`。前後を含む区間集計と低活動開始後の1秒ごとの値を保存し、車のIoU・再現率・道路への誤分類率・非車画素に対する車の偽陽性率を記録する。UCityでは既存の固定車体ROIも測る。回復区間の偽陽性は参考指標で、同一物体の退出を自動判定しない。CSVには全表示窓の平均保持率と無発火近傍パッチ率も含める。別パラメータの試行・失敗後の再実行は `--output` に新しいディレクトリを指定する。初回の受領結果は[実験台帳§147](experiment_results.md#147-局所活動ゲートで車iouは上昇しucity前方車の認識改善は限定的2026-12-11)を参照。
