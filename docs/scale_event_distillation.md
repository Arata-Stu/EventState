# ScaleEvent に合わせた z/h 蒸留

## 同じh用headのz／αu寄与診断を実装（2026-12-09、サーバー実行待ち）

`E1_b12_skip_seq16`／`E1_b12_skip_seq32`、共通E1 Encoder＋LSTM（h蒸留）・12層後スキップを固定し、完了済みretentionレビューの2区間・全native入力・head/checkpoint receiptを再利用する。車−道路logitの現在z、再帰枝αu、bias、FP32基準、特徴FP16丸め補正、head AMP補正、実h評価を同じh用linear headで分ける。uはPatchwiseLSTM出力射影後で、現在入力と過去の両方を含み、蒸留用projectorや内部cell cではない。keep／開始1回resetと4領域をsigned graph・動画・CSV・支持画素加重JSON・native token float32 archiveで確認する。全11クラスの数値再構成を検証し、丸め差を記憶寄与へ混ぜない。元h予測との差は別報告でbitwise一致を無条件に主張しない。サーバー同期後 `bash tools/run_sequence_branch_attribution.sh --follow --gpus 0,1,2`、最大2 GPU、学習0。出力 `outputs/sequence_branch_attribution_20261209/index.html`。手順・式・精度・未計測工程は [診断手順](sequence_branch_attribution.md)。Macは軽量検証と合成UI確認のみ、16件のCPU数値/媒体テストをサーバー起動時に実行し、その後GPUへ進む。実データの新数値・新動画は未生成。


## 自然低活動のT16/T32レビューを実装（2026-12-09、GPU実行待ち）

学習済み `E1_b12_skip_seq16`／`E1_b12_skip_seq32`、全行E1 Encoder＋LSTM（h蒸留）・12層後1個スキップのz/h headを再利用する。UCity50.64秒／Rittenhouse30.04秒の保存済みQ1区間＋前後5秒で、z/h保持/開始時1回resetを3×3動画とCSV・1秒confusion集計・無損失予測HDF5へ記録する。表示外・unlabeledも収録先頭から更新し、resetは最初のQ1入力直前の一度だけ。2系列GPU並列・新規学習0。`bash tools/run_sequence_retention_review.sh --follow --gpus 0,1,2`。[操作・出力・解釈](sequence_retention_review.md)。Macは軽量・合成UIの実ブラウザ確認のみで、新動画・自然区間の数値はまだ生成していない。画素クラス/固定ROIは同一物体の追跡正解ではなく、潜在表現に意味情報が残るかの確定には別probeが必要。

## 16/32窓と勾配範囲の比較を実装（2026-12-08）

`E1_b12_skip_seq16` E1 Encoder＋LSTM（h蒸留）・12層後1個スキップ・16窓対照、`E1_b12_skip_seq32_d16` 同32窓・16窓ごとdetach、`E1_b12_skip_seq32` 同32窓・途中detachなしを実装。M3ED、各64窓/update、同じ元99,999更新重みから各追加10,000更新、encoder＋LSTM共同RGB蒸留、mask/Crossなし。旧mem_baseのStage 1と下流は照合後に参照元付きで再利用する。サーバー同期後 `bash tools/run_sequence_length.sh --follow --gpus 0,1,2` でsmoke→Stage 1追加学習→z/h Semantic→h毎窓resetまで実行する。[条件・予算・再利用・進捗・範囲](sequence_length_study.md)。実GPU・新精度は未測定、学習未起動。現在の条件と実行手順は上記の専用ドキュメントを正本とする。

## 観測後mask × Crossの4条件を実装（2026-12-07）

ユーザー依頼により、下記の4条件比較を実装した。既定はM3EDで同じ既存E1_b12_skipの99,999更新重みから追加10,000更新、smoke99・z/h Semantic・同一h-head毎窓resetまで一括実行する。基本のcosine＋正規化MSEの重みを保ち、mask領域だけの追加重みは導入しない。局所maskはprefixでイベントがあったpatchだけを候補とし、suffix4窓を隠して回復1窓を残す。元の教師・入力batch・loss maskは変更しない。サーバー同期後 `bash tools/run_memory_ablation.sh --follow --gpus 0,1,2`。詳細な条件、完了印、保全と再実行、残り時間の範囲は [実行手順](memory_ablation.md)。Macで実GPU学習は実施していない。既存のIntra/Cross全4損失比較とは別出力であり、その完了状況は引き続き未確認。

## 再現の基準

参照論文: [Scaling Dense Event-Stream Pretraining from Visual Foundation Models](https://arxiv.org/html/2603.03969v1)。
参照実装: `reference_repo/ScaleEvent`、commit `92f005b0f2cbb19dfc8391e3019ca042b1a9f587`。
判定は `scale_event/dataset/event_utils.py::prepare_mask`、損失は
`scale_event/pretrain/criterion.py::DistillLoss_With_CrossGram` に合わせた。
参照リポジトリは仕様調査だけに使う。学習・テストとも外部 checkout への依存はなく、
EventState 内の実装で完結する。サーバーへの ScaleEvent clone は不要。

論文とコードは一致していないため、今回の再現基準は **公開コード** とする。

| 項目 | 論文 | 公開コード／今回の基準 |
|---|---|---|
| 活動領域 | パッチ内密度、閾値 64 | 白背景 uint8 イベント画像を OpenCV で W/4,H/4 → W/16,H/16 に２回縮小し、RGB 合計 <765 |
| 関係損失 | 式では L1 | MSE |
| 関係の選択 | 構造の整合 | 負の類似度を 0 にし、teacher 類似度 >0.1 のペアだけ残す |

この実装の「活動あり」は生イベント数の上位群ではない。弱い信号は uint8 化や
縮小で消え、パッチ内にイベントが存在しても非活動になる場合がある。
平均プーリング、単なる非ゼロ判定、分位点による分類には置き換えない。

## データと損失

既存の GEP RGB 表現（白背景、正負のイベントを着色）を使う。RGB と同じ crop を
イベント画像に適用し、`round(255*x)` で uint8 化してから参照通り２回縮小する。
水平反転も RGB と一致させる。入力正規化後の値から活動を推定しない。
参照データの PNG 生成処理は公開コードだけでは同一性を保証できないため、
**同じ uint8 画像に対するマスク演算の再現**と、イベント画像生成の同一性は区別する。
GEP の画像生成、既存の因果的時間窓、入力正規化は従来通りであり、ScaleEvent 全体の完全再現ではない。

活動マスクを M として、z は M、h は 1−M で教師特徴を蒸留する。
これは ScaleEvent を EventState に拡張した部分であり、h の補集合蒸留は原論文の手法ではない。
人工的な event dropout を使う場合は、そのフレームの M を 0 にして h 側に渡す。
デフォルトでは dropout は無効。

主比較の `experiment=activity_dual` は、従来の cosine＋正規化 squared L2 を保つ。
選択 token の重み付き平均という従来の分母も維持する。変更するのは M / 1−M による
枝ごとの選択だけ。空集合の枝は微分可能なゼロにする。teacher は detach する。
h から encoder・過去状態への勾配は通常通り流れる。

別比較の `experiment=scale_event_dual` は公開コードの
`L1 + 10 * intra_MSE + 4 * cross_MSE` を使う。
こちらはマスク後も全 token／全 token ペアを分母とする。関係行列だけ L2 正規化し、
cross は `teacher @ student.T`。フレーム間の関係は計算しない。
これは損失の種類も変わるため、activity だけの効果の主比較とは区別する。

## 従来と同じ分割・学習条件

主実験は **`dataset=dsec_det_train41`、validation 無効、固定最終 step**。
E0〜E4／Hybrid と同じ41系列を使い、下流の分割も変更しない。

| 段階 | train | validation | test |
|---|---|---|---|
| 事前学習 | DSEC-Det 公式41系列 | なし | 不使用 |
| 検出 | 41系列 | 6系列 | 13系列 |
| Semantic 開発 | 6系列 | 2系列 | 不使用 |
| Semantic 最終 head 学習 | 8系列 | 選択済み epoch 数 | 3系列 |

起動時に、事前学習が公式41系列と完全一致し、validation が無効で、検出 val/test・
semantic test と系列が重複しないことを検査する。
semantic 開発 val の `07_a/08_a` は公式 train に属し、ラベルなし事前学習には含める。
これは従来のプロトコルを維持するためであり、公式 test の使用ではない。
`interlaken_00_c…g` も公式検出 train として維持する。

追加した `dsec_joint_clean` は内部 val の入力まで未見にする任意の別条件であり、
主比較には使わない。その条件を使う場合だけ `training.validation_enabled=true` とする。
従来結果を test 漏洩として扱ったり、従来モデルに新分割での再学習を要求したりしない。

`activity_dual` は E2 の `h_distill_lstm_zloss` と同じモデル、cosine/MSE の係数、
optimizer、学習率、batch size、勾配累積、step 数を継承する。
Hybrid や dropout との比較では、その比較相手の sampling/dropout 設定をそのまま使い、
`dataset.activity_mask=true` を追加する。異なる蒸留枝を持つ E0/E1 との差には、
枝数の違いもあることを明記する。

マスクは既存イベント窓 `(window_start,t]` の入力だけから作り、RGB、下流ラベル、
評価集合統計は判定に使わない。教師 cache の幾何整合検査と収録境界の state reset は維持する。

## 前処理と事前学習

### DSEC voxelのチャネル順・保存型（20ch準備）

#### 固定チャネル正規化

新しい `dataset=dsec_det_train41_voxel20` は、入力ごとのvoxel標準化を無効にし、
20chの固定mean/stdを必須とする。統計ファイル未指定では学習開始を拒否する。
既存のGEP RGB設定とlegacy voxel設定は変更しない。

`tools/compute_dsec_event_normalization.py` はリポジトリのDSEC-Det公式split定義から
train41だけを選び、保存済みの未正規化voxel cacheを全フレーム読み込む。
ゼロを含めた全画素について、チャネル別の母平均・母標準偏差をFP64で逐次集計する。
std<1e-6のチャネルはstd=1とし、その番号を記録する。入力ごとの標準化済みcache、
表現・窓・座標系が混在したcache、不完全なframe数・indexは拒否する。
FP16保存なら、実際に学習で読み込むFP16丸め後の値から統計を取る。

```bash
python tools/compute_dsec_event_normalization.py \
  --event-cache-dir /path/to/dsec_voxel20_unnormalized_cache \
  --output /path/to/dsec_voxel20_normalization.json
```

生成JSONには20個のmean/std、チャネル順を含む表現仕様、窓境界、座標系、センサー寸法、
train41系列名、フレーム数、各cache manifestのdigestを記録する。既存JSONは上書きしない。
統計対象は空間crop/resize前の保存カウントで、学習augmentationによる再推定はしない。

学習の指定:

```text
dataset=dsec_det_train41_voxel20
dataset.event_cache_dir=/path/to/dsec_voxel20_unnormalized_cache
dataset.representation.fixed_normalization_file=/path/to/dsec_voxel20_normalization.json
```

train.pyはlogging/checkpoint用configを作る前にJSONを解決し、係数・仕様・ファイルSHA256を
configへ埋め込む。外部ファイルへの参照は解決後nullになり、checkpointを別PCへ移しても
係数は残る。下流の既存feature exporterもcheckpointのnormalize_mean/stdを使用する。
JetPilotではこのnormalize_meanをchannel_mean、normalize_stdをchannel_stddevへ渡す。
正規化はFP32で一度だけ `(counts-mean)/std`。ゼロ画素も処理対象。
時間窓・座標系・センサー寸法・表現仕様・係数不一致はdataloader構築時に拒否する。

このpresetは20ch前処理・固定正規化の経路を提供するもので、JetPilotの補間なし・[start,end)への
完全互換化や20chでのactivity損失対応を完了したものではない。実データでの統計計算・学習は未実行。
統計の生成には全train41 cacheの読み込みが必要だが、新しい全量特徴cacheは作らない。

`prepare_dsec.py --representation voxel_grid --event-bins 10` は20chを生成する。
新しい `--channel-layout polarity_major` は正極性の古い→新しい10bin、その後に
負極性の古い→新しい10binを配置する。既定の `time_major` は従来の負0,正0,負1,正1…を維持。
学習設定も `dataset.representation.channel_layout=polarity_major` に揃える。
順序はrepresentationメタデータに記録し、異なる順序のキャッシュ読み込みを拒否する。

`--event-cache-dtype float16` でDSECイベントテンソルをFP16保存できる（既定float32）。
集計・voxel正規化はFP32のまま、保存直前に変換する。FP16変換で非有限値になった場合は停止。
FP16キャッシュはmanifestに型を記録し、読み込み時に実tensorの型を検査した後FP32へ戻す。
従来FP32のmanifestと既定チャネル順は維持する。既存cacheと同じ場所へ混在させず別ディレクトリを使う。

これはチャネル順と保存型だけの追加であり、JetPilotの20ch生成アルゴリズムの完全互換化ではない。
時間補間は従来のlinear、窓は(start,end]、座標処理も従来通り。
`--voxel-normalization none` で既存の非ゼロ標準化を無効化できるが、JetPilotの
固定mean/stdや時間補間なし・[start,end)への対応は別途必要。RGB用の学習正規化を20chに流用しない。
activityマスクの既存実装はGEP RGB専用であり、この20ch変更で自動対応するものではない。

追加テスト: `tests/test_voxel_layout_storage.py`（順序変換、極性別合計、FP16保存・読み込み、
dtype/順序不一致の拒否）。MacではASTと標準ライブラリのCLI引数検査のみ実施。

既存の **rectified GEP RGB イベントキャッシュ** と、同じ crop・解像度・教師の
DINO cache は再利用できる。活動マスクは読み込み時に生成するため、マスク用の
キャッシュ再生成は不要。voxel cache は使用不可。旧学習済み重みから抽出した
下流特徴キャッシュは、新しい事前学習 checkpoint で作り直す。
イベント窓・画像位置合わせ・解像度を変える場合は、対応する入力／教師キャッシュを再生成する。

以下は学習サーバーで実行する例。パスは実データに合わせて指定する。
OpenCV はこの実験では学習時にも必要。OpenCV と事前テスト用の pytest は
`requirements.txt` に含めている。V100 の学習環境では uv で導入する。

```bash
source env/bin/activate
uv pip install --python "$VIRTUAL_ENV/bin/python" --torch-backend=cu126 -r requirements.txt
```

```bash
python train.py dataset=dsec_det_train41 experiment=activity_dual \
  dataset.root=/data/DSEC \
  dataset.event_cache_dir=/data/cache/dsec_gep_rgb \
  teacher.cache_dir=/data/cache/dsec_dinov3 \
  teacher.checkpoint=/models/dinov3_vits16.pth
```

batch size 8、勾配累積1など、既存設定を変更しない。`active_patch_fraction` と各枝の
損失を記録する。活動率がほぼ1なら h の直接教師信号が弱くなるため、その率を確認する。
閾値を評価集合に合わせて自動調整することはしない。
`scale_event_dual` は token 数の二乗に比例する追加計算が必要。
ユーザー提供のV100 32 GBでの100 step smokeログでは `gpu_memory_mb=20524`、
約8.88 samples/sを記録した。本番全体の所要時間は未確認（詳細は実験結果文書）。

最終 checkpoint は従来通り `checkpoints/step_00100000.pt` を使う（100,000 step の場合）。
事前学習 validation がないため、`best.pt` は作らない。

## 検出・セグメンテーションへの接続

新しい事前学習 checkpoint は既存の z/h 出力契約を維持している。
同じ checkpoint を凍結し、まず z・h・concat を両タスクで比較する。
タスクごとの head 学習と選択は、それぞれの既存 split を用いる。
検出側で fine-tune した backbone を semantic の未見検証用に流用しない。

検出では `cache_dsec_detection_features.py` で train/val/test それぞれの z/h を抽出し、
`prepare_dsec_detection_benchmark_features.py` で公式検出座標へ変換する。
その後 `train_dsec_detection.py --protocol dsec-det --feature h` を用いる
（z/concat も同様）。変換前の rectified 特徴を公式検出座標として扱わない。
test の評価は val で設定を固定した後に `evaluate_dsec_detection.py --role test` で行う。
各ツールの `--help` と既存 README の DSEC-Detection 手順に他の必須パスを記載している。

semantic は既存 runner がキャッシュ・6/2 分割の開発・公式 train での最終 head 学習・
test 評価を実行できる。

```bash
bash tools/run_dsec_semantic_frozen.sh \
  --checkpoint /outputs/activity/checkpoints/step_00100000.pt \
  --event-cache-dir /data/cache/dsec_gep_rgb \
  --labels-root /data/DSEC_semantic \
  --feature-cache-dir /data/cache/scale_event_semantic_h \
  --output-dir /outputs/scale_event_semantic_h \
  --feature h
```

## 下流の活動量による損失変更

Frozen backbone の z/h は固定されているため、そこに蒸留損失を追加しても学習されない。
今回の下流機能は **教師あり損失の空間重み付け**であり、RGB 教師との追加蒸留ではない。
学習中だけ `w = active_weight * M + inactive_weight * (1−M)` を用いる。

- 検出: objectness BCE、分類 BCE、box IoU loss を anchor 中心の活動重みで重み付け。
  assignment と正例数による従来の分母は変えない。
- Semantic: CE を有効画素の重み付き平均にし、CE+Dice では Dice の交差・和にも同じ重みを使う。
  ignore label は従来通り除外する。
- 評価 mAP/mIoU、検証での checkpoint 選択は重み付けしない。
- `--activity-active-weight 1 --activity-inactive-weight 1` がデフォルトで、従来の処理経路を通る。
  head 構造、backbone の凍結方針、augmentation、optimizer は変更しない。
- 重みは checkpoint に保存し、resume と Semantic の開発→最終 fit での変更を拒否する。

対応エントリーポイント:
`train_dsec_detection.py`（Frozen）、`train_dsec_detection_end_to_end.py`（既存 Fine-tuning/Scratch）、
`train_dsec_semantic.py`（Frozen）と `run_dsec_semantic_frozen.sh`。
Semantic の backbone fine-tuning や下流 RGB 追加蒸留は、この変更には含まない。

例えば z の活動領域を重視する試行は `--activity-active-weight 1 --activity-inactive-weight 0.25`、
h の低活動領域を重視する試行は逆の `0.25 / 1` と指定できる。
0 を使えば選択領域だけの損失になる。これらの値は実装例で、検証済み推奨値ではない。
concat では一つの head の損失に重みを掛けるため、z/h を別々に監督する効果はない。

Frozen 特徴の抽出時は次の両ツールに **`--include-activity`** を付ける。

```text
cache_dsec_detection_features.py
cache_dsec_semantic_features.py
```

検出の `prepare_dsec_detection_benchmark_features.py` はマスクも公式座標へ nearest で変換する。
loader の水平反転も特徴・ラベル・マスクに同時適用する。
Semantic のマスクは実イベントの上440行を使い、人工 padding は白（イベントなし）として扱う。
patch mask を元の stride で展開し、440行へ切り詰める。448行を440行へ縮めない。
マスクには `activity_format` を記録し、欠けた古い cache を重み付き学習へ渡すとエラーにする。
従来 cache で重みなし評価は引き続き可能。特徴・入力は変えず、マスク情報だけを追加する。
Semantic runner は非デフォルトの重みを指定すると、必要なマスクも生成する。

公平な比較は次の4条件を同じ seed・head・学習条件で行う。

| 条件 | 事前学習の活動マスク | 下流の活動重み |
|---|---|---|
| baseline | なし | 1 / 1 |
| pretrain のみ | あり | 1 / 1 |
| downstream のみ | なし | 指定値 |
| 両方 | あり | 同じ指定値 |

検出 test／Semantic test の結果を重み選択に使わない。

## 検証状況

### hの領域制限を緩める追加比較

`tools/run_dsec_activity_comparison.sh --suite h-relaxation` で以下を起動する。
既存の3条件は既定の `--suite original` として動作を保つ。

| GPU順 | 出力名 | experiment | z蒸留 | h蒸留 |
|---|---|---|---|---|
| 0 | active_z_only | activity_z_only | activeのみ | 無効 |
| 1 | active_z_h_all | activity_z_h_all | activeのみ | 全領域 |
| 2 | active_z_h_soft | activity_z_h_soft | activeのみ | inactive=1、active=0.5 |

全条件cosine+正規化二乗L2、同じDINO初期値・LSTM構成・seed・optimizer・clip長8・
batch 8・勾配累積1・train41・100,000 stepを用いる。過去checkpointから再開しない。
z-onlyはh目的を無効化し、LSTM/h projectorは更新されない。そのh/concatは下流評価に使わず、
zのみ評価する。モデル構成を揃えるためLSTMは存在するが、時系列学習をしたbaselineではない。

`loss.h_distill.activity_active_weight=alpha`（既定0）により
`w_h = (1-M) + alpha*M` とし、`sum(w_h*d_h)/sum(w_h)`を使う。
inactiveの重みは1固定、alphaは有限な[0,1]。0が旧hard mask、0.5がsoft、1が全領域。
分母も重み和とするため、全要素数で平均するScaleEvent型損失とは区別する。
alpha>0はdense損失かつactivity_mask有効時のみ許可する。
dropout時は観測マスクをinactiveとし、既存のdropout重みと乗算する（今回dropoutなし）。
disabled hのログ値は診断用であり、z-onlyの合計損失や勾配には含めない。

```bash
bash tools/run_dsec_activity_comparison.sh \
  --root /home/iASL/Arata_repo/dataset/DSEC \
  --event-cache-dir /home/iASL/Arata_repo/dataset/DSEC_cache/events/gep_rgb \
  --teacher-cache-dir /home/iASL/Arata_repo/dataset/DSEC_cache/dinov3_vits16 \
  --checkpoint /home/iASL/Arata_repo/models/dinov3/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
  --gpus 0,1,2 --suite h-relaxation --stage smoke
```

smoke成功後、`--stage full`に変更する。同じrevisionのpreflight通過後のみ`--skip-tests`可。
出力は `outputs/dsec_activity_h_relaxation_<smoke|full>_<日時>`。
起動時に保存先を表示し、各条件のログは `logs/<出力名>.log`。
再利用する入力・教師cacheは変更せず、M3EDには触れない。

追加テスト `tests/test_activity_h_relaxation.py` は重み0/0.5/1のルーティング、
dropoutとの合成、手計算による重み和分母、teacher detach、z-onlyのtemporal/h projector勾配なし、
設定の同一性と不正値拒否を検証する。MacではAST・shell構文・両suiteのdry-run・
標準ライブラリだけの設定検査を通過。Torch/Hydraを使うテストはサーバーpreflightで実行する。
比較はまず下流validationで行い、test値をalpha選択に使わない。

### V100 32GB × 3台で開始する

`tools/run_dsec_activity_comparison.sh` は GPU 0/1/2 に、従来の E2、activity のみ、
ScaleEvent の損失全体をそれぞれ割り当てる。事前学習は全条件41系列、同じ seed・LSTM・
batch size・optimizer とし、下流損失の変更はこの最初の比較では使わない。

```bash
bash tools/run_dsec_activity_comparison.sh \
  --root /path/to/DSEC \
  --event-cache-dir /path/to/DSEC_cache/events/gep_rgb \
  --teacher-cache-dir /path/to/DSEC_cache/dinov3_vits16 \
  --checkpoint /path/to/dinov3_vits16.pth \
  --gpus 0,1,2 --stage smoke
```

既定は100 step、warmup 10の試運転。Python の数値テストを CPU で実行し、通過した場合だけ
3条件を起動する。必要な pytest と OpenCV は上記の requirements から導入する。
テストも EventState 内で完結し、ScaleEvent checkout は不要。Mac ではこのランチャーを実行しない。

各条件のログは出力先の `logs/`、checkpoint は条件別の `checkpoints/` に保存する。
活動あり／なしの両方が存在すること、損失・勾配が有限であること、optimizer skip、GPUメモリを確認する。
`--stage full` で100,000 step、warmup 1000の本学習を新規に開始する。
試運転 checkpoint から本学習へは継続せず、全条件を同じ DINO 初期値から開始する。
既存出力先への上書きは拒否する。GPU番号は `--gpus`、全条件共通のbatchは `--batch-size` で変更可能。
ScaleEvent の条件だけメモリ不足になる場合も、比較条件の変更を隠さず、全条件に同じ設定を適用する。

`--dry-run` は Python や学習を実行せず起動コマンドを表示する。
`--skip-tests` は同じ revision を学習ホストで検証済みの場合に限って用いる。

この Mac では、標準ライブラリの分割テスト、Python 構文・シェル構文検査のみ実行する。
依存ライブラリを使う次のテストと実学習は、ユーザーの指示があるまで実行しない。

```bash
python -m pytest tests/test_scale_event.py tests/test_activity_losses.py \
  tests/test_split_guard_stdlib.py tests/test_transforms.py tests/test_dsec.py \
  tests/test_training_runtime.py tests/test_detection.py tests/test_segmentation.py
```

テストには既知の画像でのマスク判定、CrossGram の手計算値・独立したスカラー計算との比較、
有限差分による勾配検証、既存損失との全1マスク時の一致、
空領域、Semantic ignore 画素、検出 assignment の不変性、設定の同一性を含む。
参照リポジトリを import したり、不在を理由にテストを skip したりしない。

## M3EDのbaseline / hard / soft比較（2026-09-27追加）

`tools/run_m3ed_activity_comparison.sh` は既存prepared GEP RGB/教師cacheを使う。
M3EDSequenceDatasetもDSECと同じ変換器から正規化前の二値event_activityを返す。
活動判定ロジックとdense cosine+MSEの重み和分母は変更しない。
GPU 0はz/h全域、GPU 1はactive z/inactive h、GPU 2はactive zとsoft h（inactive1/active0.5）。
全条件Random clip16/batch4/seed0、augmentation・dropoutなし、同じLSTM/DINO初期値。
M3ED既存train4/validation1を設定検証で固定し、testは使用しない。fullは100k step、
validation1000step毎。下流は全条件同じ最終stepで比較する。旧M3ED h-only Randomの結果と
このbaselineを同一条件とは呼ばない（今回はzも蒸留する）。

```bash
bash tools/run_m3ed_activity_comparison.sh \
  --prepared-root /home/iASL/Arata_repo/dataset/m3ed_cache/half_dagr \
  --teacher-cache-dir /home/iASL/Arata_repo/dataset/m3ed_cache/dinov3_vits16_640x352 \
  --checkpoint /home/iASL/Arata_repo/models/dinov3/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
  --gpus 0,1,2 --stage smoke
```

成功後はstage fullに変更。同一revisionのpreflight通過後は--skip-tests可。
正規化統計は既定prepared_root/event_statistics.json（--event-statisticsで変更可）。
train4だけから算出されたGEPの有限mean/正のstdを必須とし、出力先へ由来ごと保存する。
既存入力cacheの上書き・削除は行わない。出力はoutputs/m3ed_activity_<stage>_<日時>、
ログはlogs/<条件>.log。既存出力ディレクトリへの上書きは拒否する。

サーバーpreflightにtests/test_m3ed_activity.pyを追加。白/黒フレームの活動判定が入力正規化に
依存しないこと、mask有無で既存入力が同一なこと、全条件でsplitを検証することを確認する。
MacではML依存テストを実行せず構文・dry-runのみ確認した。実データでの成功は未確認。

既存M3ED統計の系列情報がtrain4と一致しない場合、チェックを無効化せず次で別名再計算する。
raw再処理は不要。train4だけを既存cacheから読み、元のprepare_m3edと同じ中央352x640、
全画素（ゼロを含む）でチャネル別母平均・母標準偏差を集計する。

```bash
python tools/compute_m3ed_event_normalization.py \
  --prepared-root /home/iASL/Arata_repo/dataset/m3ed_cache/half_dagr \
  --output /home/iASL/Arata_repo/dataset/m3ed_cache/half_dagr/event_statistics_train4.json
```

起動スクリプトに`--event-statistics <上記JSON>`をsmoke/fullとも追加する。
旧M3ED結果と正規化係数が変わる可能性があるが、今回のbaseline/hard/softは全て同じ新統計で
新規学習する。旧統計の実際の内容を確認するまでは過去実験の漏洩は断定できない。

### Hybrid追加（2026-09-29）

同じランチャーへ `--sampling hybrid` を指定すると3条件を既存mixed BPTT/TBPTTで学習する。
既定はrandom。batch-sizeは合計clip数で、Hybridは偶数を必須として半分ずつ割り当てる。
既定Random2＋Stream2、等重み、clip16・100k。Streamはclip間で状態を保持しdetachするため、
勾配を遡る範囲は16フレームのまま。損失・split・正規化・augmentation/dropoutは既存比較と同じ。
Random重みから継続せず同じDINO初期値から開始する。旧h-only Hybrid presetは使用しない。
出力prefixは `m3ed_activity_hybrid`、launch.txtへsamplingを保存する。
preflightにstream samplingテストを追加し、M3ED設定・splitテストをrandom/mixedへ拡張。
Macでは構文・4通りのdry-run・不正引数拒否が通過。ML依存テストと実学習は未実施。
下流はRandom/Hybrid × baseline/hard/softを同じ最終stepで比較し、低活動区間の
continuous/reset評価で状態保持の寄与を検証する。

### 蒸留対象の基本比較を補完する4条件（2026-10-01）

activity比較とは別に、全域蒸留のz-only/h-only/z+h表の不足分を
`python tools/run_hybrid_target_ablation.py --stage smoke` で開始できる。
GPU0=DSEC z-only、GPU1=DSEC z+h、GPU2=M3ED z-onlyの後h-only。
全てHybrid、augmentation/dropoutなし、DSEC batch8/clip8、M3ED batch4/clip16、seed0。
GPU数による大batch比較ではなく、各条件1GPU。Stream/Randomは半分ずつ、等重み。
新規preset z_distill_lstmはLSTM構成を保ってh損失だけ無効、activity_mask=false。
h-onlyもz+hも従来の全域損失presetを使い、ScaleEvent/活動マスクは使用しない。
本番は--stage full（100k）、同revisionのpreflight通過後は--skip-testsを付けられる。
1万stepごとのcheckpoint、M3EDのvalidationは1000stepごと。fullはDINO初期値から新規学習。
出力ルートはhybrid_targets_<stage>_<日時>。既存入力・教師cacheは再利用し変更しない。
下流は同じ最終100kでFrozen probeを別途実行する。z-onlyはzのみ、h-only/z+hはz/h/concat。

### Hybrid activity alpha比較（2026-10-08準備、未実行）

`python tools/run_hybrid_target_ablation.py --suite activity-alpha --stage smoke`。
GPU0 DSEC alpha0、GPU1 DSEC alpha0.5、GPU2 DSEC alpha1の後M3ED alpha1。
M3ED alpha0/0.5は既存Hybrid activity_only/active_z_h_soft（台帳§23）を再利用。
全条件active z固定、hはinactive1/active alphaで重み和正規化する。
alpha1はhのみ全域化しzはactiveのままなので、全域z+h baselineとは異なる。
Hybrid、seed0、no augmentation/dropout、DSEC Random4+Stream4/clip8、M3ED2+2/clip16。
smoke100step、成功後`--stage full --skip-tests`でDINOから100k新規学習、保存10k毎。
出力は`outputs/hybrid_activity_alpha_full_<日時>`、各条件は
`dsec_alpha_0/dsec_alpha_05/dsec_alpha_1/m3ed_alpha_1`。

事前学習後は、実際の出力パスを指定して以下を実行する。

```bash
bash tools/run_hybrid_target_downstream.sh \
  --suite activity-alpha \
  --pretrain-root outputs/hybrid_activity_alpha_full_<日時> \
  --output-root outputs/hybrid_activity_alpha_downstream_<日時> \
  --cache-root /home/iASL/Arata_repo/dataset/downstream_scratch/hybrid_activity_alpha_<日時>
```

新規21 head（DSEC Semantic/Detection各alphaでz/h/concat、M3ED alpha1でz/h/concat）。
既存M3ED6 headと合わせ27欄。Frozen seed0/50epoch、validationのみ、test未使用。
新規専用cacheをモデルごとに削除し容量の累積を抑える。実行前df確認、目安空き330G以上。
中断は同一コマンドに`--resume`。今回のsuiteではbaseline/既存M3ED alpha0/0.5は再実行しない。
stdlib9テスト通過、Hydra/Torch検証はサーバーpreflightに追加済みでMacでは未実行。
