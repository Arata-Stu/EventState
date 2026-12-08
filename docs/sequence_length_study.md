# M3EDの学習系列長と勾配範囲の比較

2026-12-08実装。Stage 1のencoderとLSTMを、各時刻の現在RGB教師へ共同蒸留する。maskとCrossは無効。現行の16窓対照と、同じ32窓に対して途中で勾配を切る／つなぐ2条件を比較する。実GPUの学習・精度・VRAMはサーバー実行待ち。

## 条件と予算

全条件 `E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM・12層後1個スキップ`、ViT-S/16、seed 0、M3ED共通Stage 1 train3。Semanticはbackbone凍結・z/h専用linear head、3 train／公開val2、InternImage由来11クラス疑似ラベルを使う既存手順と同じ。

| 条件ID・条件名（全行E1 Encoder＋LSTM、h蒸留、12層後1個スキップ） | seq len | Random＋Stream | 時間方向の勾配切断 | 入力窓/update |
| --- | ---: | ---: | --- | ---: |
| `E1_b12_skip_seq16` 通常対照 | 16 | 2＋2 | clip境界 | 64 |
| `E1_b12_skip_seq32_d16` 32窓入力・勾配16窓 | 32 | 1＋1 | 16窓ごと | 64 |
| `E1_b12_skip_seq32` 32窓入力・勾配32窓 | 32 | 1＋1 | clip境界 | 64 |

初期化元は全条件で同じファイル：

```text
outputs/stage1_final_skip_full_20261128/m3ed_E1_b12_skip_w1/checkpoints/step_00099999.pt
```

元99,999更新重みをmodel-onlyで読み、optimizer・scheduler・Stream状態を新規にする。smokeは各99更新、本学習は元重みから独立に各追加10,000更新。smoke重みから本学習へ進める設定ではない。各更新64窓、gradient accumulation1、1条件1 GPU、基本h cosine1＋正規化MSE1、Intra0・Cross0を固定する。追加学習済みの通常対照重みから32窓だけさらに10,000更新する比較は行わない。

64窓は1 optimizer試行の入力数で、追加10,000は成功更新数。AMPによるoptimizer skipが発生すると試行数と実入力数が増えるため、厳密に同じ総入力や同じ時点のsamplingが保たれたとは扱わない。`training_summary` の `optimizer_attempts`／`optimizer_skips`／`input_frames_seen` を保存して比較する。

`E1_b12_skip_seq16` の再利用元は、前回の `E1_b12_skip_mem_base`：

```text
outputs/stage1_memory_ablation_smoke_20261207/
outputs/stage1_memory_ablation_full_20261207/
outputs/stage2_memory_ablation_semantic_20261207/
```

元重みSHA、plan、receipt、実checkpoint、学習設定・予算、head・report・比較support、同一h-headのreset評価を照合してから再利用する。元artifactはコピーして偽装せず、参照元とhashを新しいreceiptへ記録する。対象が未存在なら通常対照を新規学習する。既存artifactが途中・破損・異条件なら上書きや無条件の再学習へ進まず停止する。

再利用できれば、新規Stage 1はsmoke2本＋追加学習2本、Semanticはz/h計4件、それぞれのhで毎窓reset2件。3条件の比較表には既存対照のz/hも含める。

## サーバーでの一括実行

sig-gpu5の端末で実行する。Macで学習しない。

```bash
cd /home/iASL/Arata_repo/EventState &&
git pull --ff-only &&
bash tools/run_sequence_length.sh --follow --gpus 0,1,2
```

`--follow` は別sessionで実行を開始し、保存ログをその端末へ表示する。Ctrl+Cはログ追跡だけを終了し、学習は継続する。smoke→本学習→z/h Semantic→h毎窓reset→全成果物の最終照合まで自動実行する。空きGPUに独立ジョブを割り当て、他の学習が使うGPUを停止・上書きしない。

読み取り専用の計画表示と事前確認：

```bash
bash tools/run_sequence_length.sh --plan --gpus 0,1,2
bash tools/run_sequence_length.sh --preflight --gpus 0,1,2
```

smokeだけを実行して止める場合：

```bash
bash tools/run_sequence_length.sh --follow --smoke-only --gpus 0,1,2
```

その後、同じtagで通常の一括コマンドを実行すれば、検証済みsmokeは再利用して本学習へ進む。実行時はサーバー上の小さい合成テンソルを使う数値テストで、途中detachによる勾配の切断と状態値の継承、encoder＋LSTMの勾配を確認する。実データsmokeでは有限loss/gradと両モジュールの更新を照合する。

## 進捗・残り時間・出力

```bash
# 別の端末から全条件の現在位置とETA
cd /home/iASL/Arata_repo/EventState
bash tools/run_sequence_length.sh --watch --gpus 0,1,2

# 最新ログをそのまま追跡
tail -n 60 -F outputs/sequence_length_20261208.log
```

各smoke/full/下流の条件ID・条件名、再利用・完了・待機・更新数・GPU、最新workerログを表示する。残り時間は今回の壁時計実測を優先し、起動前は近い通常対照の実測を暫定参照する。64入力窓/updateが同じでも32窓の速度やVRAMを保証せず、今回の値で更新する。GPU/容量待ち・起動時照合は別で、未計測工程があれば全体終了時刻は未確定と表示する。日本時間の終了見込みを表示するのは、必要な工程を見積もれる場合だけ。

```text
outputs/sequence_length_20261208/pipeline.json       設定
outputs/sequence_length_20261208/status.json         全体状態
outputs/sequence_length_20261208/_SUCCESS            全体の最終照合完了
outputs/sequence_length_20261208.log                 起動ログ
outputs/stage1_sequence_length_smoke_20261208/       smoke plan・receipt・workerログ
outputs/stage1_sequence_length_full_20261208/        本学習plan・receipt・workerログ
outputs/stage2_sequence_length_semantic_20261208/summary.json
```

再利用した対照checkpointの実体は旧rootに残り、新Stage 1のplanがそのパスを参照する。新root内に対照の重みがないことだけで未学習と判断しない。

中断・失敗時の未完了学習やcacheは保存する。完了したStage 1／headは再照合して再利用するが、途中のStage 1を自動resumeして乱数列を変えた実験へ置き換えない。失敗した試行の再実行には新しいtagを使う：

```bash
bash tools/run_sequence_length.sh --follow --gpus 0,1,2 --tag 20261208_retry
```

成功した今回専用の特徴cacheだけを検証後に解放し、共有data・旧結果・未完了cacheは消さない。

## 解釈と今回の範囲

T16対T32では独立clip数・同時Stream数と時間相関も変わる。T32同士は同じ入力条件で16窓境界を越える勾配の効果を比較する。勾配蓄積で短いclipの時間接続を伸ばす実験ではない。Stream状態値はclipを越えて継承するため、16窓モデルが16窓以上記憶できないという意味ではない。

40ms間隔が続く系列なら16窓約0.64秒／32窓約1.28秒。他系列はtimestampから測り、一律の実時間を仮定しない。数秒以上の信号待ち全体への長時間BPTTを実現したとは扱わない。

summaryは全体・Q1〜Q5のz/h、h−z、同じh-headの保持−毎窓resetを比較する。自然低活動の開始時1回reset、同一物体追跡・経過秒数別IoU・退出後偽残存は別の評価実装が必要で、今回の自動pipelineには含めない。絶対h精度が上がらずresetだけ悪化して差が広がる結果を、記憶能力の改善と解釈しない。
