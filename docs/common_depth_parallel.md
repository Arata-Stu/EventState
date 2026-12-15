# Common Depthを最大2並列で実行する

2026-11-18の運用方針。独立した条件を各GPUに1本ずつ割り当て、Depthの下流はデータセットを合わせて同時2本までとする。
Common Depth、ConvLSTMの混合ランナー、F³の並列ランナーは同じホスト・ユーザーで実行枠を共有する。以下は他にDepthが走っていないときの例。旧版や個別スクリプトで別途1本実行中なら、ここには空きGPUを1枚だけ指定する。
既存runの完了済みhead・評価を再利用する。Depth headのbatch、loss、seed、epoch数、split、best選択基準は変更しない。
条件名の旧型DDP・新型DDPはStage 1重みの学習方式を表し、今回のDepth headをDDPで学習する意味ではない。

## 優先度S・Aの実行と進捗（2026-12-16）

12月16日00:20 JST、`sig-gpu5` のtmux `depth-sa` で起動。下記の再開手順はジョブが停止した場合に使う。実行コードはサーバーの元の作業ツリーから分けた `/home/iASL/Arata_repo/EventState_depth_sa_20261216`。起動時のコミット `aae6f197` に今回の変更を反映し、元の `EventState` の `outputs`、`weights`、`env`、`docs` をリンクしている。実行中のコードを途中で差し替えない。

| 優先度 | 条件ID・条件名 | 各公開valでの比較 | 新規DPT数 |
|---|---|---|---:|
| S | `E1_b3_6_9_12_skip` 4段スキップ、`E1` 標準、`E1_b12_skip` 12層後スキップ、`E1_convlstm` ConvLSTM（全てE1 Encoder＋LSTM（h蒸留）） | 同じ既存DPTの毎窓リセット − 履歴保持 | 0 |
| A | `E1` Encoder＋LSTM（h蒸留）、`E1_convlstm` E1 Encoder＋LSTM（h蒸留）・ConvLSTM、`E2` Encoder＋LSTM（z+h蒸留）、`E1_b12_skip` E1 Encoder＋LSTM（h蒸留）・12層後スキップ | Encoderのみの専用DPTを元の履歴保持とE0 Encoder（z蒸留）の各DPTに対して比較 | 8 |

S・A各4条件 × DSEC／M3EDの計16件。先頭のSとAを同時に開始し、次に空いた枠を残りのSに優先配分する。すべてStage 1は99,999更新の重みを固定。Sは毎窓同じLSTMを初期状態から適用する。Aは入力窓の時系列順を保ち、LSTMを通さずViTの3・6・9・12層を連結する。Aのキャッシュ・head・報告には `depth_readout=encoder_only` を記録。DPTはVKITTI初期化、seed 0、batch 4、50 epoch、検証画素MAE最良を採用。全体・活動量Q1〜Q5の画素集計／フレーム平均MAE（m）を照合し、今回−対照が負なら改善。共通の公開valを対象とし、視差の別評価やtest提出は行わない。

### Macから進捗を見る

```bash
ssh -t sig-gpu5 'tmux attach -t depth-sa'
```

画面から離れるには Ctrl+B の後に D を押す。tmux内の Ctrl+C は学習も中断する。ログだけを見る場合は次で接続し、こちらは Ctrl+C で閲覧を終えられる。

```bash
ssh sig-gpu5 'tail -n 30 -f /home/iASL/Arata_repo/EventState/outputs/stage2_depth_priorities_20261216.log'
```

親ログの「Depth全体」は起動時・稼働条件変更時・約5分ごとに、処理中と未開始のジョブを最大2並列で見積もる。特徴抽出、学習（毎epochの検証・保存込み）、活動別の採点を含み、GPU・容量待ちと起動時間は含まない。個別行の「このシーケンス」「ヘッド学習」は部分的な残り時間。初期推定は12月11〜13日のスキップ実験のログと更新時刻に基づく。各データセットでヘッドの `config.json` から `_SUCCESS` までの2本平均はDSEC 52,428秒、M3ED 53,215秒。trainとvalの抽出時間は先頭の組の実測経過と30秒ごとの進捗件数から分配した概算。採点時間は同実験の連続推論の評価JSONから活動別評価JSONまでの時刻差。開始後は同一データセットの完了工程とAの実測epoch時間を反映する。

出力は `outputs/stage2_depth_priorities_20261216/`。途中結果は `reports/<ジョブ名>/activity.json` と `parallel_*/completed.json`、Aの重みは `heads/A_<dataset>_<条件>/stages/`、終了時は `summary.json`、`comparison.txt`、`_SUCCESS`。比較には評価窓・GT・有効画素・活動割当・群別対象数の一致を要求する。

### 停止後の再開

サーバーのtmuxで、実行中の同じ親がないことを確認してから以下を使う。既存セッションのシェルが残っていればそのまま使える。終了している場合は `tmux new -s depth-sa` で開始する。

```bash
cd /home/iASL/Arata_repo/EventState_depth_sa_20261216
args=(--depth-priorities SA --gpus 0,1,2 --scratch /var/tmp/iASL/eventstate-depth-sa)
set -o pipefail
env/bin/python -u tools/run_common_depth.py "${args[@]}" --preflight &&
  env/bin/python -u tools/run_common_depth.py "${args[@]}" 2>&1 | tee -a outputs/stage2_depth_priorities_20261216.log
```

同一入力・同一出力先で検証済みの評価を再利用する。Aの学習途中では同じscratchの完了済みキャッシュと `last.pt` を使い、最後に保存したepochから再開する。未完の抽出は退避して当該splitを再抽出する。SかAだけを再実行する場合は `SA` を `S` または `A` に変更できる。個別実行の集計は `S_summary.json` または `A_summary.json`。

## Semanticと比較したDepthの未回収条件（2026-12-15）

選択的Memoryの検証で改善が乏しい場合の候補。以下は[実験台帳](experiment_results.md)と受領済みの表から数えた。1件は1データセット・1条件・1読み出しの結果。DSECとM3EDを合算し、サーバー上での未実行と未回収は区別できない。標準E1は共通条件と配置比較の両方に含まれるため行を合計しない。

| 比較対象 | Semanticの受領件数 | Depthの受領件数 | 台帳 |
| --- | ---: | ---: | --- |
| 共通5条件（E0・E1・E2とE1の旧型／新型DDP） | 10 | 10 | §85 |
| `E1_convlstm` E1 Encoder＋LSTM（h蒸留）・ConvLSTM | 2 | 2 | §94・97・99 |
| E1 Encoder＋LSTM（h蒸留）・Patchwiseの配置と残差接続 | 28 | 8 | §102・110・116・152 |
| 学習済みの4条件から推論時にLSTMを外す比較 | 8 | 0 | §120 |

両データセットで配置の内訳は同じ。スキップなしは8配置中2配置、ありは6配置中2配置のDepth値を受領済み。揃っているのは12層後のみと3・6・9・12層後の4段で、それぞれスキップあり／なし。§152のスキップ4件は数値を受領したが、サーバーの完了印と元のハッシュは未確認。

| 追加する比較 | 1データセットあたりの対象 | 新規DPT数（両データセット） |
| --- | --- | ---: |
| E1 Encoder＋LSTM（h蒸留）・直接接続とスキップの対 | `E1_b3`、`E1_b6`、`E1_b9`、`E1_b3_6_9` の各配置と対応する `_skip` | 16 |
| E1 Encoder＋LSTM（h蒸留）・直接接続のみ | `E1_b9_12`、`E1_b6_9_12` | 4 |
| Encoderの4層の特徴のみを読み出す | `E1`、`E1_convlstm`、`E1_b12_skip`（各E1 Encoder＋LSTM（h蒸留））、`E2` Encoder＋LSTM（z+h蒸留） | 8 |

この2種類の比較を完全に揃える上限は新規DPT **28本**。既存Stage 1を凍結し、E0 Encoder（z蒸留）のDPTを対照として再利用する。M3ED固有のmask・系列長・共同微調整や今回のMemoryはこの本数に含めない。

### GPUを回す場合の優先案

1. **既存DPTを固定して履歴の寄与を分ける。** まず `E1_b3_6_9_12_skip` E1 Encoder＋LSTM（h蒸留）・4段スキップと標準 `E1` E1 Encoder＋LSTM（h蒸留）・12層後について、各モデル内で同じDPTを使って状態保持と毎窓リセットを比べる。次に `E1_b12_skip` と `E1_convlstm` に広げる。既存の連続推論の結果が照合できればリセット側のみ再採点する。M3EDの4段スキップは標準E1比でQ1の画素MAEが0.5467 m低く、全体は0.0100 m高い。ConvLSTMはQ1が4.5637 mと4段スキップの4.5726 mに近く、全体では3.3188 mと4段スキップの3.6881 mより低い（§99・152）。全体とQ1〜Q5で画素集計・フレーム平均、対象数と有効画素を照合する。履歴による差だけでは同一物体の保持は証明できない。
2. **推論時のLSTMを外す。** まずM3EDの標準E1とConvLSTMに対して、Encoderの3・6・9・12層を読むDPTを2本学習し、既存のE0と各モデルの履歴保持時を比べる。DSECでも同じ2条件を優先し、必要なら残り4本を追加する。毎窓リセットではLSTMの変換が残るため別の比較になる。
3. **配置の不足を埋める。** まず `E1_b3_6_9` と `E1_b3_6_9_skip` の対を両データセットで評価すれば、4段から最終層のLSTMだけを外す影響を同じ接続方式で比較できる。残りは上表から選ぶ。

既存の `cache_dense_features.py --four-level --state-policy frame` と `evaluate_dense_probe.py` はリセット特徴抽出と同じheadの採点に対応する。上の優先度S・Aは12月16日に一括実行を追加した。下の `--skip-placement-depth` は既に数値を受領した4件が対象。起動前にサーバー側の重み・成果物・他のDepthジョブを確認し、全体で最大2並列とする。

## LSTM残差スキップのDepth比較

`--skip-placement-depth` は、LSTMの配置を揃えたスキップあり／なしの比較をDSEC・M3EDで行う。各データセットでスキップありのDepth headを2本、合計4本学習し、完了済みのスキップなしのDepth headと評価を照合して再利用する。

| 配置 | 既存のスキップなし対照 | 新規の残差スキップあり |
| --- | --- | --- |
| 12層後 | `E1` E1 Encoder＋LSTM（h蒸留）・12層後 | `E1_b12_skip` E1 Encoder＋LSTM（h蒸留）・12層後スキップ |
| 3・6・9・12層後 | `E1_b3_6_9_12` E1 Encoder＋LSTM（h蒸留）・4段配置 | `E1_b3_6_9_12_skip` E1 Encoder＋LSTM（h蒸留）・4段スキップ |

seed 0で99,999更新まで学習済みのStage 1を凍結し、3・6・9・12層位置の特徴を使う。Depth headは既存対照と同じVKITTI初期化のDPTを50 epoch、batch 4で学習する。既存のtarget indexを使い、DSECはtrain 37系列・公開val 4系列、M3EDはtrain 3系列・公開val 2系列。評価は全体と共通イベント活動Q1〜Q5の画素単位MAE・フレーム平均MAEと、DSEC公開valの視差MAE。比較では対照側と時刻・正解・有効画素・活動群が一致することを確認し、スキップありから対応する対照を引いた誤差差分を出す。負の差分が改善を表す。

サーバーへコードを同期後、`sig-gpu5` のbashで実行する。preflightで対象入力、実行計画、scratch容量を確認する。過去に同じtarget件数で見積もったscratch予約はDSECとM3EDの同時実行で合計約218.8 GiB。GPU 0・1・2は候補で、Depth全体の共有枠は同時2本。別のDepthランナーが共有枠の管理外で1本動いている場合は、`--gpus` に空きGPUを1枚だけ指定する。

```bash
cd /home/iASL/Arata_repo/EventState
args=(--skip-placement-depth --gpus 0,1,2 --scratch "/var/tmp/$USER/eventstate-skip-depth")
env/bin/python -u tools/run_common_depth.py "${args[@]}" --preflight &&
  env/bin/python -u tools/run_common_depth.py "${args[@]}" --follow
```

ログは `outputs/stage2_skip_placement_depth_20261211.log` に保存される。`--follow` の表示をCtrl+Cで閉じた後も処理は続く。集計先は `outputs/stage2_skip_placement_depth_20261211/summary.json`。特徴キャッシュのETAは処理中の系列、学習のETAは完了epochの実測に基づく。いずれも現在工程の残り時間と日本時間の終了見込みを表示し、後工程の時間は別にかかる。

台帳§79では、2本並列で動かしたDSECの同じ学習設定のheadが約12時間47分だった。各epochのvalと重み保存を含み、特徴抽出と最終採点は別。DSEC・M3EDを1本ずつ組ませる2組でDSECのheadが順に進み、過去と同程度の速度なら、DSEC 2本のhead部分は合計約25時間35分が目安。今回のM3ED、特徴抽出、最終採点を含む全工程の時間は未計測。実装時点ではSSH認証が通らず、サーバーでのpreflight・学習は未実施。

## 4段配置のDepth評価

`--four-stage-placement` は `E1_b3_6_9_12` E1 Encoder＋LSTM（h蒸留、3・6・9・12層後）について、DSEC・M3ED各1本のDepth headを学習・評価する。両方ともseed 0、既存の99,999更新のStage 1を凍結し、VKITTI初期化のDPTを50 epoch、batch 4で学習する。対照のE1 Encoder＋LSTM（h蒸留、12層後）もDPTが同じ4位置の特徴を読む。4段配置では4位置すべてがLSTM通過後、対照では最後の位置がLSTM通過後である。

11月10日のCommon Depthと同じtarget indexを使う。DSECはtrain 37系列・公開val 4系列、M3EDはtrain 3系列・公開val 2系列。全体と共通活動Q1〜Q5の画素単位MAE・フレーム平均MAE、およびDSEC公開valの視差MAEを集計する。比較対象は完了済み12層後E1の記録で、公開valのpooled MAEはDSEC 2.445824 m、M3ED 3.678082 m。

変更をMacからpush後、`sig-gpu5` のbashで実行する。過去の同じtarget件数でscratch予約はDSEC約99.6 GiB、M3ED約119.2 GiB、2件合計約218.8 GiB。ここでは以前の `df` で `/` に余裕があったため `/var/tmp` を使う。現在の空きと必要量はpreflightに表示される。GPU 0・1・2の空きと共有Depth枠に合わせて最大2並列で実行し、同時に容量が足りなければ順に処理する。

```bash
cd /home/iASL/Arata_repo/EventState
git pull --ff-only
df -h /home /var/tmp
args=(--four-stage-placement --gpus 0,1,2 --scratch "/var/tmp/$USER/eventstate-placement-depth")
if env/bin/python -u tools/run_common_depth.py "${args[@]}" --preflight; then
  log="outputs/placement_depth_$(date +%Y%m%d_%H%M%S).log"
  nohup env/bin/python -u tools/run_common_depth.py "${args[@]}" >"$log" 2>&1 </dev/null &
  echo "PID=$!  log=$log"
  tail -f "$log"
fi
```

完了時の `outputs/stage2_placement_depth_20261126/summary.json` に両条件の結果が入る。各データセットの `comparison_to_E1.groups` は、時刻・正解・有効画素・活動群の一致を照合した上で、`all` と5群の4段配置と12層後E1のMAEを並べる。`delta_m` は4段配置から12層後E1を引いた差で、負の値が改善を表す。再実行でも同じ出力先を指定すると、完了したheadと評価を再利用する。

## 現在の直列実行から切り替える

**先に、現在の学習を実行した元のターミナルでCtrl+Cを1回押し、shellのpromptへ戻るまで待つ。**
その後、同じrunの特徴抽出・学習・評価の子プロセスも終了したことを確認する。
別jobまで止める`pkill python`やscratch全体の削除は行わない。

学習途中のheadは保全用の別名へ移し、その条件の学習を最初からやり直す。
既存の特徴cacheは一時パスを含むため、途中epochからの継続は保証しない。
`_SUCCESS`と`best.pt`が揃う完了済みheadは再学習せず、不足している評価だけ行う。
受領ログのDSEC E0 Encoder（z蒸留）は50epochと公開val採点まで到達しているが、切替時点の実ファイルはサーバー側で確認する。

sig-gpu5で、元のrunが停止してから実行する。

```bash
cd /home/iASL/Arata_repo/EventState
source env/bin/activate
nvidia-smi
git pull --ff-only

# 既存target index・重み・head・評価の整合性と実行計画を確認。推論・出力作成はしない。
python tools/run_common_depth.py --gpus 0,1 --preflight

# 同じrun rootを使い、完了済み成果物から再開する。
python -u tools/run_common_depth.py --gpus 0,1
```

`nvidia-smi`で他の学習がGPUを使っている場合は、そのGPUを割り当てない。
preflightはGPU上でのモデルロードやVRAM容量を検証するものではない。
今回のrun rootは既定の`outputs/stage2_common_depth_vkitti_20261110`。
元の起動時にdata/output/scratch等を変更した場合は、preflight・本実行の両方へ同じ引数を追加する。

## 並列実行と保存先

### 2GPU並列への切替（2026-11-12）

ユーザーがCPU負荷と実測時間を踏まえ、まず2並列を試すと決定。
現行コードのまま`--gpus 0,1`で実行できるため、コード更新は不要。
今回はCPU thread数等を変更せず、並列数だけを変える。

元の3GPU実行ターミナルでCtrl+Cを1回押し、promptへ戻り子処理が終了してから実行する。

```bash
cd /home/iASL/Arata_repo/EventState
source env/bin/activate
nvidia-smi

python tools/run_common_depth.py --gpus 0,1 --preflight &&
python -u tools/run_common_depth.py --gpus 0,1
```

同じ`outputs/stage2_common_depth_vkitti_20261110`を使うため、完了head・採点結果を再利用する。
学習途中のheadは保全して最初から学習する。中断cacheは残る場合があるが、scratch全体の削除はしない。
起動表示のGPUは0/1のみとなる。2026-11-13受領ログで2GPU実行とDSEC5条件/M3ED E0の完了を確認（台帳§78）。
2026-11-13、DSEC新型DDPのconfig.json→_SUCCESS時刻差を受領し、2並列時は平均15.35分/epochだった（台帳§79）。
以前の3並列DSEC3条件平均35.99分/epochより約57%短い。条件・同時実行相手が異なる比較として扱い、当面2並列を維持する。
2026-11-15の最新親ログで全10条件、DSEC test552枚ZIP、最終summaryの生成完了を確認（台帳§82）。
次は全体スコア回収と、Semantic/Depthの共通活動5分位による追加評価へ進む。
同じDSECのhead処理なら現在の3並列約36分/epochに対し、2並列で約24分/epoch未満なら合計処理量が上回る目安。
M3EDや特徴抽出・後続採点へこの数値をそのまま適用しない。

### 共通動作

- DSEC/M3EDそれぞれ5条件：E0 Encoder（z蒸留）、E1 Encoder＋LSTM（h蒸留）、E2 Encoder＋LSTM（z+h蒸留）、
  E1 Encoder＋LSTM（h蒸留）・旧型DDP、E1 Encoder＋LSTM（h蒸留）・新型DDP。
- GPUごとに1条件を割り当て、終了したGPUに次の条件を割り当てる。
  並列実行ではDSECとM3EDが重なる場合がある。`--gpus`なしの既存直列経路はDSEC→M3EDの順を維持する。
- 特徴cacheの必要容量を合算して予約し、10%余裕を含めて入る条件だけ起動する。
  容量不足時は`Scratch wait`を表示する。小さいM3ED条件や特徴cache不要の視差採点を先に実行できる。
  単独でも入らない場合は明示的に停止する。
- 各workerは個別のログ・状態を保存する。起動表示の条件ID・条件名・GPU番号・logパスで進捗を確認する。
  既存のhead・JSONと最終`summary.json`の配置は維持する。
- run全体のlockを共有し、同じrun rootへの二重起動を拒否する。
  最終集計とDSEC選択条件の公式test ZIP生成は親が一度だけ実行する。
  全体完了は`Completed: outputs/stage2_common_depth_vkitti_20261110/summary.json`で確認する。

停止・失敗時は今回のworkerと子プロセスをまとめて終了し、学習済み成果物とログを残す。
中断したworkerの一時cacheが残る場合がある。容量が不足した場合は、ログに記録された**今回の一時cacheだけ**を確認して整理する。
破損した通常評価JSONは別名に保全して不足分を再評価し、入力のidentity不一致は停止する。
活動別reportの破損・来歴不一致は停止するため、表示された対象を確認する。

## 学習完了後

Semantic・Depthの共通活動5分位評価は[既存の一括手順](semantic_depth_activity.md)で実行する。
Depthの追加評価には、活動manifestを用意して `--activity-only --gpus 0,1` を指定できる。

2026-11-11の実装時はMacで関連stdlib91件（並列処理18件を含む）、変更新規Python34ファイルの構文、CLI、差分確認が通過。
模擬workerの3同時実行、GPU環境変数の分離、scratch予約・待機、完了E0の再利用、停止時の子孫終了を確認した。
