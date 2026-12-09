# 長系列Stage 1のVRAM探索

2026-12-09完了ログ受領：3方式とも16窓刻みの境界へ到達。joined成功64/OOM80、separate128/OOM144、逐次＋ViT checkpoint592/OOM608（最大成功時allocated29.54/reserved31.04GiB）。親normal completion、台帳§136参照。次の本学習候補は余裕を取るT512だが未採用・未実装・未起動。今回は少数更新VRAM探索の完了で、精度/保持改善や本学習完走を意味しない。以下の途中/未完了記述は当時の履歴。

2026-12-09 21:11 JSTログ受領：修正版はサーバーCPU63件/18subtestsを通過し旧測定15件を再利用。T160はCUDA OOMとして保存、T1024は旧loader例外を通過してGPU計算開始phaseへ到達（成功は未確認）。次のT144はT1024試行終了後の予定。停止/再起動不要。台帳§135参照。以下の未再開記述は当時の履歴。

2026-12-09実装・初回測定ログ受領。ViT再計算併用でT512まで成功し、T1024のStream分割エラーを修正。M3EDの既存学習済み `E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・12層後スキップから、encoder・LSTM・h projectorを全て更新して収容可能な系列長を測る。GPUを空けるために他の学習を止める処理はない。MacでTorch/GPU測定はしない。

## 初回のT1024 Stream分割エラー後に再開

初回ログは通常joinedが成功T64/OOM80、逐次が成功T128/OOM192、逐次＋ViT再計算が成功T512/OOM未観測。T1024はsmall_loopを2Streamへ分割できず、モデル構築・forward/backwardより前に停止した。これはCUDA OOMではない。台帳§134に受領記録を保存。

修正版では各系列のfullclip数を調べ、元の2分割とstate-carryの余地があるTはそのまま、長Tで不足する場合だけ全profile共通で1分割へ切り替える。分割後どのStreamにも連続2clipがない場合など、本当にstate-carry測定入力が足りない長さは`unsupported_length`へ分ける。既存のStage1本学習runnerは変更しない。

旧planは実装SHAに固定されているため上書きせず、**新tagへ成功測定を読み取り再利用**する。次をサーバーで実行する：

```bash
cd /home/iASL/Arata_repo/EventState &&
git pull --ff-only &&
bash tools/probe_sequence_memory.sh --follow --gpus 0,1,2 \
  --tag 20261209_streamfix \
  --reuse-from /home/iASL/Arata_repo/EventState/outputs/sequence_memory_probe_20261209
```

旧parentの成功印は不要。既知の元実装`92f22b3`、元重み/config/正規化/データ・変更しないnativeコードのSHA、各trialのplan/result/manifest/SUCCESSを照合する。新方針とStream分割が同じ`ok`/明示`oom`だけ元ファイルを参照する。source、予算、nativeコード等が異なれば拒否し、未完了partial・失敗T1024は成功へ変換しない。旧出力は削除/書換しない。旧T160が未完了ならT160、旧checkpointT1024は修正版で再測定し、確認済みjoinedの境界は再測定しない。

出力 `outputs/sequence_memory_probe_20261209_streamfix/summary.json`、ログ同名`.log`。別端末は `bash tools/probe_sequence_memory.sh --watch --tag 20261209_streamfix`。以後の再起動も上の`--reuse-from`付き同じコマンドを使う。修正後の実GPU再開はまだ未確認。

## 新規探索をサーバーで実行

```bash
cd /home/iASL/Arata_repo/EventState &&
git pull --ff-only &&
bash tools/probe_sequence_memory.sh --follow --gpus 0,1,2
```

`--follow` はバックグラウンド起動して同じ端末にログを流す。Ctrl+Cはログ表示だけを終了し、探索は継続する。ログ `outputs/sequence_memory_probe_20261209.log`、出力 `outputs/sequence_memory_probe_20261209/summary.json`。別端末から見る場合：

```bash
cd /home/iASL/Arata_repo/EventState
bash tools/probe_sequence_memory.sh --watch
# 1回だけ表示する場合は --status
```

CPU数値テストとプロセス回収テストが通ってから、空きGPUへ最大3条件並列に配る。1試行が30分を超えた場合はその試行のプロセス群を回収して全体を失敗終了する。timeout・host OOM・データ異常・非有限lossはCUDA OOMの上限値へ変換しない。異常時は親ログにも子ログ末尾を出す。

## 測定条件

| 測定ID・条件名 | encoder計算 | R/Sの計算方法 |
| --- | --- | --- |
| `joined` E1 Encoder＋LSTM（h蒸留）・12層後スキップ・R/S同時計算 | 通常 | 同時に2T窓 |
| `separate` E1 Encoder＋LSTM（h蒸留）・12層後スキップ・R/S逐次計算 | 通常 | Rのforward/backward→Sのforward/backward→1 optimizer更新 |
| `checkpoint_separate` E1 Encoder＋LSTM（h蒸留）・12層後スキップ・R/S逐次＋ViT再計算 | 全12 ViT blockをnonreentrant checkpoint | 同上 |

共通条件：seed0、FP16＋GradScaler、Random1＋Stream1、2T窓/optimizer試行、勾配蓄積1。T内はdetachなし、Streamの状態値はclip間で持ち越すがoptimizer更新間のgraphはdetachする。元と同じRGB教師cache・基本h蒸留・AdamWとLR scheduleを使用し、mask/Cross/z損失は追加しない。sourceはT32追加10,000更新完了重み。各試行でmodelだけをstrict loadし、optimizer/scaler/RNG/stateは初期化する。元scheduleのmax_steps/warmupは維持し、最初の数更新だけ測定する。source optimizerや学習進捗の再開ではない。

同じTでは全profileでnative joined用の同じR/S loaderを作り、trainerの計算方法だけを変える。消費したイベント・教師tensorのSHAと時計/系列/開始flagを記録し、共通のoptimizer試行prefixを親で照合する。AMP skipの数や浮動小数点計算は方式間で同一とは要求しない。

共通M3ED train3：`car_urban_day_penno_big_loop`、`car_urban_day_penno_small_loop`、`car_urban_day_city_hall`。公開val2は学習・測定入力に使わない。元Stage1 plan/receipt/重み・正規化統計・教師重み・prepared/teacher metadata・実装SHAを検証する。全payload poolを再hashしたとは扱わず、実際に消費したtensorのhashを別記録する。下流Semantic head/cacheの存在を要求しない。

各 `(profile,T)` を別プロセスで実行し、forward、backward、AdamWの遅延state確保まで含めて**3回の成功更新**を要求する。AMPの勾配overflow skipは最大12試行内で許すが、全skipは成功に数えない。encoder/LSTMの有限非zero勾配、各学習groupの実AdamW state、非zeroのdetach済みStream状態持越しを検査する。loss/cosine非有限は一般エラーで停止する。checkpoint helperはViT blockのforwardだけを一時差替し、モデル構造・重みkey・LSTM状態は変えない。

## 系列長と結果の読み方

既定はT32→64→128→256→512→1024。最初の明示CUDA OOMが出たら、その直前の成功Tとの間を二分し、16窓刻みで境界を絞る。T32からOOMなら成功下限なし。全て成功した場合は「測定上限T1024まで成功」であり、VRAMの最大値とは呼ばない。prepared train系列長を超えた場合は入力長の制約として別記録する。

`summary.json` と `--status` に方式ごとの成功最大T、観測OOM最小T、成功試行のpeak allocated/reservedを表示する。各trialの `result.json` にGPU型/容量/空き/UUID、PyTorch/CUDA/cuDNN、試行別時間/速度、更新/skip数、入力・状態の証拠を保存する。GPUをまたいだresumeは同じGPU型・容量を要求し、異種GPUの限界は混ぜない。

進捗は30秒ごと。成功更新が測れたら**現在のT/profileだけ**の概算残り時間と日本時間の終了見込みを出す。今後何回OOM探索するかは未確定なので、探索全体の終了時刻は未確定と表示する。初期照合・読込・GPU待ちはETA対象外。測定前に推測の総時間は出さない。

上限やタイムアウトを変更する場合は既存planを上書きせず別tagを使う。例えば：

```bash
bash tools/probe_sequence_memory.sh --follow --gpus 0,1,2 \
  --tag 20261209_cap2048 --max-length 2048 --timeout-minutes 60
```

測定成功は少数clipでの収容確認であり、長時間の全学習を保証しない。重みは保存せず、元Stage1/下流成果物も変更しない。中断・失敗partialは保存し、同じコマンドの再実行ではhash一致の成功測定だけ再利用し、未完了Tは新attemptで初期値から測る。

**精度比較用の本学習・Semantic評価は自動起動しない。** 今回は2T窓/試行なので、Tを増やすと入力予算も増える。後続の学習では測定結果から余裕のあるTを選び、同じ入力数/更新予算・detach対照を設計する必要がある。

## 実装時の検証

MacではTorchを読み込まず、新規stdlib25件と関連既存25件の計50件、Python構文11ファイル、shell構文とplan表示を確認した。プロセス回収5件はfixtureが起動した子/孫だけを対象にsandbox外で確認。実データpreflight、Torch数値テスト、FP16実GPUの収容長・速度はサーバーでの確認が残る。

2026-12-09 Stream修正時：探索/分割20件＋旧測定再利用11件の計31件、固定旧版17SHA、変更Python8ファイルAST・shell構文・新CLI表示をMacで確認。元2分割例外のmetadata-only再現と、親の未完了Tだけの選択を含む。runtimeへの1分割指定を確認するTorch CPU3caseは起動前テストへ追加し、サーバー実行待ち。
