# 観測後mask × Cross関係損失の比較

2026-12-07実装。既存の共通Stage 1・最終12層後1個スキップを同じ開始重みとして、4条件を等予算で追加学習する。encoderとLSTMを共同更新し、現在RGB教師へのh蒸留を維持する。既定はM3ED、seed 0。DSECも同じ実装で指定できる。

| 条件ID | 条件名（全行E1 Encoder＋LSTM、h蒸留、12層後スキップ） | 観測後mask | Cross係数 |
| --- | --- | --- | ---: |
| `E1_b12_skip_mem_base` | 通常対照 | なし | 0 |
| `E1_b12_skip_mem_mask` | maskのみ | あり | 0 |
| `E1_b12_skip_mem_cross` | Crossのみ | なし | 4 |
| `E1_b12_skip_mem_mask_cross` | mask＋Cross | あり | 4 |

## 学習条件

- 開始重みは `outputs/stage1_final_skip_full_20261128/{dataset}_E1_b12_skip_w1/checkpoints/step_00099999.pt`。seed・共通train・正規化・モデル・基本蒸留・教師assetとSHA256を検証し、学生の重みだけをstrictにロードする。
- 全4条件でoptimizer・scheduler・RNG・Stream状態は新規開始。通常対照にも同数の追加更新を行う。smokeと本学習も、各々同じ元99,999更新重みから開始し、smokeの重みを本学習へ流用しない。
- smokeは各99更新、本学習は各**追加10,000更新**。保存される本学習checkpointのstepは10,000で、初期化元の99,999更新は別に記録する。これは初期化からの99,999更新本学習ではなく、同予算の継続学習による比較。
- 基本損失はcosine 1＋正規化特徴MSE 1、Intraは0、z直接蒸留は無効。Crossは係数4を候補値として固定する。全条件で全teacher tokenの損失重みを同じにし、mask領域への追加重みは入れない。
- DSECは8窓・Random4＋Stream4、M3EDは16窓・Random2＋Stream2、joined Hybrid・蓄積1・FP16。Streamの値はclip境界を越えて持ち越し、勾配は既存どおり境界でdetachする。encoderを凍結しない。
- 追加学習のLRは既存と同じAdamW基本1e-4・encoder倍率0.1、warmupは最大99更新後cosine減衰。全4条件で同じoptimizer初期化方針とスケジュールを使う。

## maskの意味

各clipを確率0.5で選び、前半のイベント観測があるパッチから、空間格子の25%を目標にパッチを選ぶ。候補が少なければ候補数が上限。パッチは16×16入力画素で、色付きGEP画素がprefixに1画素以上・1窓以上あることを候補の条件とする。これはイベントの観測があった近似であり、同じ物体を観測した保証ではない。

最後の1窓を回復区間として残し、その直前4窓だけ同じ局所領域を隠す。既定ではDSECが前半3窓→欠測4窓→回復1窓、M3EDが前半11窓→欠測4窓→回復1窓。実時間は元timestampによる。置換値はGEPのraw白を元の訓練統計で正規化した無イベント入力であり、単なる数値0ではない。学生入力だけを変更し、教師・元batch・loss maskは変更しない。clip内の状態・勾配をつなぎ、評価時にはmaskを無効にする。

これはTESPECの「最初から全時刻で同じ場所を隠すtube mask」と異なる観測後の欠測課題。各窓独立mask・TESPEC型tube・欠測損失の追加重み・Intraの同時比較は今回の4条件に含めない。通常clipも残し、自然な低活動と活動回復・退出の認識は下流で確認する。

smokeでは全成功更新の有限loss・encoder/temporal/baseの勾配、mask条件で実際のmask適用、Cross条件で実際のCross lossと勾配を検証する。不成立なら本学習へ進まない。目標mask率、実選択率、適格パッチ率、時空間mask率、適用clip率を保存する。

## サーバーで一括実行

sig-gpu5で以下を実行する。最初はM3EDの4条件。変更同期後のコマンドはそのまま使用できる。

```bash
cd /home/iASL/Arata_repo/EventState &&
git pull --ff-only &&
bash tools/run_memory_ablation.sh --follow --gpus 0,1,2
```

実データ・初期化元・教師・正規化を事前照合し、サーバーCPUで小さなTorch/Hydraの数値・勾配テストを実施した後、smoke4件→追加Stage 1が4件→Semantic h/zが8件の順に進む。CPUテストではCUDAを非表示にし、GPUでのFP16・実データ・勾配確認は割り当て済みGPUのsmokeで行う。独立条件を空きGPUへ並列割り当て、実行中の別ジョブが使うGPUは待つ。h workerは学習した同じheadで毎窓reset評価まで行う。起動端末へworkerログと進捗を流し、`outputs/memory_ablation_20261207.log` に保存する。Ctrl+Cはログ表示だけを終了し、学習は継続する。

進捗の再表示と一度だけの確認：

```bash
cd /home/iASL/Arata_repo/EventState
bash tools/run_memory_ablation.sh --watch --gpus 0,1,2
bash tools/run_memory_ablation.sh --status --gpus 0,1,2
```

smokeだけ、または学習を起動しない事前照合：

```bash
bash tools/run_memory_ablation.sh --follow --smoke-only --gpus 0,1,2
bash tools/run_memory_ablation.sh --preflight --gpus 0,1,2
bash tools/run_memory_ablation.sh --plan
```

smoke後に同じ設定で通常コマンドを実行すると、検証済みsmokeを再利用して本学習へ進む。DSECだけを別出力で追加する場合：

```bash
bash tools/run_memory_ablation.sh --follow --gpus 0,1,2 \
  --datasets dsec --tag 20261207_dsec
```

最初から両datasetの8条件を回す場合は、既定のM3ED用出力と混ぜず別tagを指定する：

```bash
bash tools/run_memory_ablation.sh --follow --gpus 0,1,2 \
  --datasets m3ed dsec --tag 20261207_both
```

mask率・Cross係数・追加更新数を変更する場合も別tagを使う。使用可能な引数は `bash tools/run_memory_ablation.sh --help`。設定の違う実験を同じ出力へ上書きしない。

## 評価・保存・再実行

既定の出力先は以下。

- `outputs/stage1_memory_ablation_smoke_20261207/`
- `outputs/stage1_memory_ablation_full_20261207/`
- `outputs/stage2_memory_ablation_semantic_20261207/summary.json`
- 全工程の設定と完了印：`outputs/memory_ablation_20261207/{pipeline.json,_SUCCESS}`

M3EDは従来の3 train／公開val2、InternImage 11クラス疑似ラベル、linear CE・50 epochのval-best head。DSECは6 train／2 devで期間選択後8 trainへrefitし、公式test3系列を評価する。z専用headではLSTMを実際に迂回してencoderだけを実行する。h専用headは連続履歴で学習・採点し、同じheadで毎窓resetも採点する。全体・Q1〜Q5のmIoU、z−E0/z、h−z、履歴保持−毎窓resetを保存する。

`summary.semantic` は各 `{dataset}_{condition}_{feature}` の検証済みreceipt。`summary.comparisons` は各 `{dataset}_{condition}` の `z_minus_E0_pp`、`h_minus_z_pp`、`history_gain_pp`。mIoUは0–1、差はポイント。各receiptに初期化元・新backbone・head・report・cache証明・履歴結果のhashを保存し、sample/GT/活動割当/支持数も従来対照と照合する。hとzは別々に学習したheadであり、その差は履歴だけの因果効果ではない。

完了済みStage 1とheadは設定と現物を再照合して再利用する。Stage 1の未完了ディレクトリは自動上書き・自動resumeせず保全して停止するため、失敗時は原因を修正して新しい `--tag` を使う。途中のSemanticは新UUID attemptで再実行し、失敗cacheは保全、今回の成功workerが作った専用cacheだけ削除する。全requested workerと最終照合が正常終了するまで親の完了印を作らない。

今回の履歴評価は**毎窓reset**であり、自然低活動の開始時1回reset・同一物体の経過時間別評価は別の診断。maskやh−zだけの改善を長期保持の達成と扱わない。

## 残り時間

Stage 1の初期予測は近いE1の過去処理速度で、M3ED追加1万更新4件は3 GPUで約3.3時間。Semantic8件の参考約6.2時間と合わせ、**見積可能分は約9.5時間**。起動・元checkpoint照合、GPU/容量待ち、mask/Cross追加計算、履歴resetの未計測分は別。全工程の終了時刻として9.5時間を保証しない。

開始後は各学習の壁時計更新速度を測り、Stage 1残り時間とJSTの終了目安を表示する。Semanticは今回完了したdataset・h/z別の壁時計実測へ切り替え、hの壁時計には履歴resetまで含める。それが測れるまでは全体終了時刻を未確定と表示する。停止中の表示は「起動・GPU確保後の参考時間」とする。

ローカルMacはstdlibテスト・構文・Torchなし計画表示のみ。実数値・勾配・実GPUの完走・実際の所要時間はサーバー実行待ち。
