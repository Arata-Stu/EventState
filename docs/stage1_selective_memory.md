# Stage 1でEncoderとMemoryを共同蒸留する

2026-12-14に実装。M3EDの同じ学習系列で、LSTMを介さずに特徴を保持できるか、LSTMと併用するとどう変わるかを検証する。4条件の学習とチェックポイントの検証までを扱う。Semantic headの学習、車の保持や退出後の偽陽性の評価は別工程となる。

| 条件ID・条件名 | 蒸留する出力 | 学習する部分 |
|---|---|---|
| E0 Encoder（z蒸留） | 現在窓の `z` | Encoder、z射影器 |
| E1 Encoder＋LSTM（h蒸留） | `h = z + α LSTM(z)` | Encoder、12層後のPatchwise LSTM、α、h射影器 |
| M1 Encoder＋Memory（y蒸留） | `y = Memory(z)` | Encoder、読み書きゲート、y射影器 |
| M2 Encoder＋LSTM＋Memory（y蒸留） | `y = Memory(h)` | Encoder、E1と同じLSTMとα、読み書きゲート、y射影器 |

[D5 学習済みゲート](sequence_memory.md)では既存のE1と射影器を固定し、LSTMを毎窓初期化した。今回は全条件を同じDINOv3 ViT-S/16の重みから開始する。過去のStage 1重み、D5の `controller.pt`、Semantic headは読み込まない。M1にはLSTMがなく、M2ではLSTMの状態とMemoryの両方を引き継ぐ。E1とM2のαは0から学習する。学習対象の射影器はE0とM1、E1とM2の各組で初期値を揃える。M1とM2のゲート初期値も揃える。

## サーバーでの実行

変更を反映した学習サーバーの端末から実行する。次のコマンドでサーバーCPUのテスト、4条件の動作確認、全条件の確認後に本学習まで進む。

```bash
cd /home/iASL/Arata_repo/EventState
env/bin/python -u tools/run_selective_memory_stage1.py --follow --gpus 0,1,2
```

- 計画だけを確認する場合は `env/bin/python -u tools/run_selective_memory_stage1.py --plan` を使う。データや重みの実在確認は実行時に行う。
- 動作確認だけで止める場合は起動コマンドの末尾に `--smoke-only` を付ける。確認後に上記コマンドを実行すると検証済みの結果を再利用する。動作確認の重みを本学習の初期値には使わない。
- 1条件1 GPUで最大3並列。M2、M1、E1、E0の順に空きGPUへ割り当てる。進行中の各学習について、実測更新速度に基づく残り時間と終了見込みを日本時間で表示する。GPU待ち、未開始の条件、事前・事後検証は見積もりに含まない。
- `--follow` のCtrl+Cは表示のみを終了する。再接続後の追跡には次を使う。

```bash
cd /home/iASL/Arata_repo/EventState
tail -n 20 -f outputs/stage1_selective_memory_20261214.log
```

## 入力と予算

- [M3ED共通Stage 1](../tools/manifests/m3ed_stage1_common_v1.json)のPenno big loop、Penno small loop、City Hallの3系列を使用。公開valのRittenhouseとUCity、testは学習・重み選択から除く。seed 0、GEP 640×352、RGB間隔。既存のDINOv3教師キャッシュを4条件で共用する。[教師画像の色順](m3ed_rgb_color_audit_20261211.md)は未確認。
- `outputs/stage1_joined_baseline_full_20261107/m3ed_common.json` の正規化係数と学習系列を照合する。変更時は `--statistics-dir`、`--data-root`、`--teacher-checkpoint` を使う。
- 1回の更新試行でRandomとStreamの32窓クリップを各1本、計64窓処理する。Randomは毎クリップ初期化する。Streamは各系列を2区間に分け、区間内で状態値を継承し、32窓境界で勾配を切る。区間の先頭で再初期化する。32窓で過去の記憶を消す設定ではない。
- 標準の動作確認は各99成功更新、本学習は各99,999成功更新で固定する。スキップがなければ本学習は各6,399,936窓。FP16のオーバーフローで更新がスキップされた場合も実際の入力窓数・試行数を記録する。`--smoke-steps` と `--steps` で変更できる。別の比較には新しい `--output-root` を指定する。
- AdamW、基本学習率0.0001、Encoderはその0.1倍、重み減衰0.05、勾配ノルム上限1。FP16混合精度。読み書きと補助教師の計算はFP32。動作確認のウォームアップは9更新、本学習は999更新。

## M1・M2の学習

[モデル](../event_state/models/stage1_memory.py)では、現在候補を `x`、直前の同位置の記憶を `m` とする。現在・保存特徴、両者のコサイン類似度、16×16パッチ内のGEP発火画素率から読み出し率 `r` と書き込み判定 `w` を求める。初回は `r=0, w=1`。以降は書き込み確率0.5以上で更新し、学習時はstraight-through推定で勾配を通す。

```text
m_new = (1 − w) m + w x
y     = (1 − r) x + r m_new
L     = L_distill(P(y), teacher) + λ_read BCE_read + λ_write BCE_write
```

全窓・全パッチで、射影後のコサイン距離と正規化した特徴間の二乗L2距離を等重みで加える。推論はイベントのみで行う。M1・M2では `forward_sequence` の `y` と既存の `h` が同じ最終出力を指し、`h_projector` がyの射影器となる。Memoryに入る前の特徴は `memory_candidate` で参照できる。

[補助教師](../event_state/training/memory_supervision.py)には、その時点の射影器 `P` を使う。現在のRGB教師に対する `P(m)` と `P(x)` の類似度を勾配なしで比較する。保存側が高ければ読み出し目標を1にする。現在側が高く、前窓と現在窓の教師間類似度が0.95以上なら書き込み目標を1にする。類似度差が0.02未満、または両方とも0以下のパッチを除く。各クリップの先頭は特徴蒸留だけを行い、前クリップのRGB教師を状態に残さない。補助対象が0件ならゲート損失は0となる。[既定設定](../configs/experiment/selective_memory.yaml)では両λを1とする。学習初期には射影器も未学習のため、補助教師の有効率と読み書きの偏りを合わせて調べる。

## 出力と確認点

保存先は `outputs/stage1_selective_memory_20261214/`。動作確認は `smoke/`、本学習は `full/` に分ける。

- 各工程の `plan.json` に実行引数、分割、初期重みと正規化のハッシュを保存する。全4条件の検証後に `summary.json` と `_SUCCESS` を書く。`last_update` は最終更新ログの抜粋であり、検証データの平均ではない。本学習のM1の例は `full/m3ed_M1_w1/checkpoints/step_00099999.pt`。
- `logs/dispatch-*/*.train.log` と各条件のTensorBoardに勾配・損失・ゲートを記録する。動作確認では有限値、Encoder・使用中の射影器・該当する時系列モジュールの非ゼロ勾配、M1・M2の補助教師と両ゲート損失を検査する。
- 比較にはE0の `z_distill_loss`、E1の `h_distill_loss`、M1・M2の `y_distill_loss` を使う。M1・M2の総損失には補助項も含まれる。`memory_past_weight` は過去特徴の直接の寄与率 `r(1-w)`、`memory_supervised_fraction` はクリップ先頭を除く補助教師の有効率。`skip_alpha` はE1・M2の更新後の残差係数。初回はαだけに勾配が届くことがあるため、動作確認の全更新を通してLSTM本体の勾配 `grad_norm/lstm` が一度でも正になったかも検査する。
- 本学習が中断した場合は同じ起動コマンドで検証済み条件を再利用し、途中の条件は最新の保存済みチェックポイントから再開する。初回保存前の中断は初期値からやり直す。未検証の最終重みや設定不一致を検出した場合には既存の結果を保護して停止する。

固定位置のパッチ記憶なので、物体の移動や退出に追従できるかは別途検証が必要になる。次の評価では各条件の出力用に新しいSemantic headを学習し、全体・活動量別の性能と、UCityでの車の保持と退出後の偽陽性を対で調べる。
