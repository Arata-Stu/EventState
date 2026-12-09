# 同じh用headによるz／再帰枝αuの寄与診断

2026-12-09実装、同日13:10:47 JSTにサーバー処理完了、その完成成果物を受領・照合済み。[解析・画像](sequence_branch_analysis_20261209.md)、[全受領値と監査](evaluation_records/20261209_sequence_branch_attribution_received.json)。対象は `E1_b12_skip_seq16`（T16）／`E1_b12_skip_seq32`（T32）、共通E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM・12層後1個スキップ、seed0。**新規学習0、既存checkpointとh用linear headによる追加推論。** 元retention hとの全8予測系列の不一致0、低精度補正込みの数値再構成も一致。UCityでは失敗時間のzと再帰枝αuがともに道路支持となった。Macでは軽量検証・受領結果解析のみを行った。以下は再現手順。

## サーバーで実行

sig-gpu5の既存retentionレビューが完了していることを前提とする。元動画・CSV・metrics・予測HDF5・plan・モデル/head receiptを照合し、系列・入力窓・重み・headを選び直さない。

```bash
cd /home/iASL/Arata_repo/EventState &&
git pull --ff-only &&
bash tools/run_sequence_branch_attribution.sh --follow --gpus 0,1,2
```

UCity／Rittenhouseの2系列を空きGPUへ割り当て、最大2 GPUで並列。既存GPUジョブは停止しない。起動時にCPUの小tensor・archive・媒体テストを実行してからGPUへ進む。ログは保存して端末へ追跡表示し、Ctrl+Cは表示だけを終了する。

```bash
# 別端末で進捗を確認
cd /home/iASL/Arata_repo/EventState
bash tools/run_sequence_branch_attribution.sh --watch --gpus 0,1,2
```

warmupと表示・動画生成を分けて、現在工程の実測速度から残り時間とJST終了目安を更新する。GPU待ち・事前照合・未計測の後工程を含む全体の終了時刻は未確定と表示する。追加の分解計算があるため、過去の動画生成時間をそのまま新処理の総所要時間とはしない。

```bash
# GPU推論を起動しない計画／実データ事前確認
bash tools/run_sequence_branch_attribution.sh --plan
bash tools/run_sequence_branch_attribution.sh --preflight
```

既定入力は `outputs/sequence_retention_review_20261209/`、新規出力は `outputs/sequence_branch_attribution_20261209/`。入力変更には `--review-root`、別試行には `--output outputs/sequence_branch_attribution_20261209_retry` を指定する。完成済みはhash・native時計・再構成記録を照合して再利用し、失敗partialは保全する。

## 何を分けるか

最終特徴 `h=z+αu` のuを、最終Patchwise LSTMの出力射影直後・残差加算前から取得する。uはDINOへの蒸留用h_projectorの出力でも内部cell cでもなく、現在入力と過去状態の両方を含む。αuを純粋な過去記憶の寄与と呼ばない。

各モデル自身の同じh用headの車−道路logitへ、次の項を分ける。z専用headの分類値との比較ではない。

| CSV／グラフ名 | 意味 |
| --- | --- |
| `z` | biasなしの現在特徴zの寄与 |
| `memory` | biasなしの再帰枝αuの寄与 |
| `bias` | h用headのbiasの車−道路差、一度だけ加算 |
| `total_fp32` | native hを同じheadでFP32評価した基準。z＋memory＋biasとFP32誤差内で一致 |
| `rounding` | 特徴を既存cacheと同じFP16→FP32へ丸めたことによる差 |
| `amp` | 実評価のhead FP16 AMP・補間と、丸め後FP32評価との差 |
| `actual` | 既存評価と同じ精度で得たhの車−道路logit |

native `h=z+αu`、全11クラスのFP32分解を検証する。丸め・AMP補正も含めて実評価logitsを再構成し、実予測とargmaxが一致することを要求する。FP32成分和だけのnear-tie差は別記録する。グラフの平均値はfloat32保存などの微小誤差を含むため、等式は数値許容差内で扱う。

正は「車が道路より高い」、負は「道路が車より高い」。確率ではなく、他クラスが最大なら正でも車予測にはならない。T16／T32はそれぞれ別の学習済みh headなので、モデル間のlogitの絶対的な大きさだけで記憶能力を順位付けしない。

元レビューのh予測との不一致率も記録し、完了時に入力ごとの最大値を表示する。これは参照値であり、元予測とのbitwise一致を無条件に保証する完了印ではない。一方、新しいactualと数値再構成の一致は検証対象である。

## 対象区間と画面

元レビューのUCity50.64秒／Rittenhouse30.04秒の自然Q1区間と前後5秒、計2,517表示入力をそのまま使う。収録先頭から表示外・ラベルなしを含め全入力で状態を更新する。比較枝は物理的な低活動開始直後の最初の窓の前にh/cを一度だけ消し、その後は両枝を更新する。

動画は3列×3行、1920×1420。

| 行 | 左 | 中央 | 右 |
| --- | --- | --- | --- |
| 参照 | RGB（学生には入力しない） | GEP | InternImage疑似ラベル |
| `E1_b12_skip_seq16` E1 Encoder＋LSTM（h蒸留）・T16 | z寄与map | αu寄与map | h保持の実Semantic予測 |
| `E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・T32 | z寄与map | αu寄与map | h保持の実Semantic予測 |

mapの色は全モデル共通の±8 logit、青=車支持、橙=道路支持、白=0。範囲外は飽和表示し、その画素数を保存する。数値はclipしない。`--heatmap-limit`で共通範囲を変更した場合は別plan／別出力先になる。

ブラウザーではモデル・keep／開始1回reset・領域を選び、7項を表示切替する。活動量と寄与の両グラフからシーク・nativeコマ送りできる。

領域は全有効参照画素、参照car画素、固定ROI内有効画素、固定ROI内car画素を分ける。UCity ROIは既知のposthoc `[330,390)×[245,305)`（元640×352上）で、Rittenhouseには設定しない。分母0／GT欠測はNAとして線を切る。各区間・1秒binは画素の寄与を合算して総支持数で割り、frame平均の単純平均にはしない。疑似GT・固定ROIは同一物体の追跡正解ではない。

## 閲覧・出力

```bash
# Macで転送・閲覧
rsync -av sig-gpu5:/home/iASL/Arata_repo/EventState/outputs/sequence_branch_attribution_20261209/ ~/Downloads/sequence_branch_attribution_20261209/
open ~/Downloads/sequence_branch_attribution_20261209/index.html
```

```text
outputs/sequence_branch_attribution_20261209/index.html
outputs/sequence_branch_attribution_20261209/plan.json
outputs/sequence_branch_attribution_20261209/status.json
outputs/sequence_branch_attribution_20261209/_SUCCESS
outputs/sequence_branch_attribution_20261209.log
outputs/sequence_branch_attribution_20261209/runs/<episode_id>/render-*/comparison.mp4
outputs/sequence_branch_attribution_20261209/runs/<episode_id>/render-*/frames.csv
outputs/sequence_branch_attribution_20261209/runs/<episode_id>/render-*/metrics.json
outputs/sequence_branch_attribution_20261209/runs/<episode_id>/render-*/attribution.h5
```

HDF5にはnative22×40格子の7項float32、4系列の実予測uint8、参照と時計を保存する。大きなdense feature cacheは作らない。token格子のAMP値だけから、FP16補間を含むdense actualを完全再生できるとは主張しない。denseの補正・再構成誤差と領域平均はCSV／JSONへ保存する。

この診断は現在特徴と再帰枝の読み出し寄与を調べるもので、内部h/cの意味情報消失を証明する検査ではない。学習・モデル重み・headの更新はしない。
