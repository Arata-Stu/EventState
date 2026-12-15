# EventState 実験結果台帳

最終更新: 2026-12-16

2026-11-10ユーザー訂正：現在はSemantic segmentation・Depthが最優先、次に可能ならFlow。
Detectionは過去に多数実験したが、現在の優先度は低い。活動5分位をSemantic/Depthにも接続する実装を依頼。

2026-11-10ユーザー報告：現在Depthを学習中。完了・新スコアは未受領。
比較順序はDepth → Patchwise LSTM対ConvLSTM → LSTM配置比較。
教授の指摘を受け、ユーザーはイベント活動・速度別の性能差を全評価で調べる方針を明示。
実行条件の受領範囲と共通評価方針は§66に記録。

M3ED Semantic linear probe（seed 0、凍結backbone、linear CE、50 epoch、3 train / 2 val）。公開valはcar_urban_day_rittenhouseとcar_urban_day_ucity_small_loop、InternImage由来11クラス疑似ラベル。各条件5,079,348,727有効画素。ユーザー受領のval mIoUは単GPUのE0 Encoder（z蒸留）/z 36.72%、E1 Encoder＋LSTM（h蒸留）/h 38.70%、E2 Encoder＋LSTM（z+h蒸留）/h 37.29%。E1 Encoder＋LSTM（h蒸留）/hの旧型DDPは38.64%、新型RVT DDPは38.22%。結果は `outputs/stage2_m3ed_semantic_linear_20261109/{E0/z,E1/h,E2/h,E1_old_ddp/h,E1_new_ddp/h}/continuous_groups.json` のall。

DSEC Semantic公式test 3系列、seed 0、E1 Encoder＋LSTM（h蒸留）、凍結h＋linear CE。開発6/2→全8系列で再学習。旧型DDP 59.49%、新型（RVT型）DDP 59.46%（各790,169,600画素）。新型−旧型は−0.03ポイント。出力 `outputs/stage2_dsec_semantic_e1_ddp_compare_20261109/{old_ddp,new_ddp}/test_metrics.json`。新型単GPU 60.48%との差は表示値から旧型−0.99、新型−1.02ポイント。

DSEC E1 Encoder＋LSTM（h蒸留）DDPの実パス訂正（サーバー出力確認）：新型は `outputs/stage1_joined_ddp_full_new_20261106`（joined、R4/S4、蓄積1）、旧型は `outputs/stage1_rvt_ddp_full_20261105`（separate、R1/S1、蓄積4）。いずれも `dsec_E1_w3/checkpoints/step_00033333.pt` が存在。

DSEC Semantic linear probe（seed 0、凍結単GPU Stage 1重み）：E0 Encoder（z蒸留）はz、E1 Encoder＋LSTM（h蒸留）とE2 Encoder＋LSTM（z+h蒸留）はhを使用。開発6/2→全8系列で再学習→公式test3系列の3条件すべて完了（ユーザーログ）。出力は `outputs/stage2_dsec_semantic_linear_20261109/{E0,E1,E2}/test_metrics.json`。公式test mIoUは順に59.73%、60.48%、60.12%。各条件790,169,600評価画素。丸め前の差はE1−E0が+0.76ポイント、E2−E1が−0.36ポイント。

2026-11-09：ユーザー提示の親ログで単GPU Stage 1本番6件の完了を確認。DSEC共通train35系列／M3ED共通train3系列、各seed 0、RVT型Hybrid、99,999更新。両datasetで E0 Encoder（z蒸留）、E1 Encoder＋LSTM（h蒸留）、E2 Encoder＋LSTM（z+h蒸留）が完了。最終重みは `outputs/stage1_joined_baseline_full_20261107/{dataset}_{条件ID}_w1/checkpoints/step_00099999.pt`。次はこれらの重みを固定したSemantic linear probe。

2026-11-07 ユーザー報告で旧方式・RVT型のE1 DDP本番はともに完了。各方式ともseed 0、DSEC共通train 35系列・M3ED共通train 3系列。出力先は旧方式が `outputs/stage1_rvt_ddp_full_20261105`、RVT型が `outputs/stage1_joined_ddp_full_20261105`。各rootのjob名は `dsec_E1_w3` と `m3ed_E1_w3`。単GPU baselineの本番6条件は完了未確認。

この文書を、会話セッションに依存しない実験結果の正本とする。数値を追加するときは、
比較条件、seed、評価split、対応する出力ディレクトリを併記する。特記がない結果は
`seed=0` の単一試行であり、平均・標準偏差や統計的有意差を示すものではない。

2026-11-05 sig-gpu5の本番DDP E1（seed 0、DSEC共通train 35系列／M3ED共通train 3系列）。親ログでDSEC完了、子ログでM3ED step 27,040到達を確認。各33,333更新予定。出力は outputs/stage1_rvt_ddp_full_20261105/{dsec_E1_w3,m3ed_E1_w3}。実設定は各GPU Random1＋Stream1、蓄積DSEC 4／M3ED 2の旧方式。

単一stepの実測（両方とも192 frames/update）：DSEC step 33,320で117.33 frames/s、loss 0.11176。M3ED step 27,040で279.46 frames/s、loss 0.085008。

2026-11-06 ユーザー観測：DSECのRVT型学習でVRAM使用量は約18 GB。対応する実行設定はE1、seed 0、共通train 35系列、3 GPU DDP、各GPUでRandom 4＋Stream 4、系列長8、蓄積1。指定出力先は `outputs/stage1_joined_ddp_full_20261105/dsec_E1_w3`。測定方法・集計単位・ピーク値かどうかは未確認。

## 1. 事前学習条件

| 条件 | 蒸留対象 | 時系列モデル | Event dropout | サンプル形式 |
|---|---|---|---|---|
| E0 | 現在特徴 `z` | なし | なし | Random |
| E1 | 時系列状態 `h` | 1層 LSTM | なし | Random |
| E2 | `z` と `h` | 1層 LSTM | なし | Random |
| E3 | `h` | 1層 LSTM | あり | Random |
| E4 | `z` と `h` | 1層 LSTM | あり | Random |
| Hybrid | `h` | 1層 LSTM | なし | Random + Stream |

- Random: clipごとにLSTM状態を初期化し、clip内部でBPTTする。
- Stream: 時系列順に状態を継承し、clip境界で勾配を切断する（TBPTT）。
- Hybrid: RandomとStreamのmicro-batchを同じoptimizer stepで学習する。
- DSECの主要checkpointは100,000 stepの最終重み。

ポスター主表で使用している事前学習lossは次のとおり。

| 蒸留対象 | サンプル形式 | Pretrain loss |
|---|---|---:|
| `z` | Random | `z: 0.1170` |
| `h` | Random | `h: 0.1010` |
| `z/h` | Random | `z: 0.1175`, `h: 0.1126` |
| `h` | Random + Stream | `h: 0.0998` |

Pretrain lossは目的関数が異なる条件間の主指標にはせず、下流タスクのmAP/mIoUを主比較にする。

## 2. DSEC-Detection: Frozen backbone

EventState backboneを固定し、YOLOX型検出headのみを学習した公式test結果。

| 条件 | 使用特徴 | mAP | AP50 | AP75 | AP car | AP pedestrian |
|---|---|---:|---:|---:|---:|---:|
| E0 | `z` | 0.37852 | 0.67123 | 0.36834 | 0.51080 | 0.24624 |
| E1 | `h` | **0.38693** | **0.68502** | **0.39052** | 0.51324 | **0.26063** |
| E2 | `h` | 0.36869 | 0.67147 | 0.36311 | 0.49900 | 0.23839 |
| E3 | `h` | 0.38595 | 0.68138 | 0.38337 | **0.52552** | 0.24639 |
| E4 | `h` | 0.38436 | 0.67750 | 0.38250 | 0.51501 | 0.25370 |
| Hybrid | `h` | **0.39209** | **0.69416** | 0.38749 | 0.51973 | **0.26444** |

Hybridと直接対応するRandom条件はE1である。

- mAP: `0.38693 -> 0.39209`（`+0.00516`, 約 `+0.52` point）
- AP50: `0.68502 -> 0.69416`（`+0.00914`）
- AP pedestrian: `0.26063 -> 0.26444`（`+0.00381`）

主な出力:

- `outputs/dsec_detection_frozen_step100000/{E0,E1,E2,E3,E4}/seed_0/test_metrics.json`
- `outputs/dsec_detection_frozen_hybrid_noaug_cache/HYBRID/seed_0/test_metrics.json`

## 3. DSEC-Detection: Scratch / Fine-tuning

### Scratch

| 条件 | mAP | AP50 | AP75 | AP car | AP pedestrian | best epoch |
|---|---:|---:|---:|---:|---:|---:|
| No memory | 0.25065 | 0.44250 | 0.24755 | 0.38762 | 0.11368 | 30 |
| 1層 LSTM | **0.26290** | **0.46985** | **0.26461** | **0.40235** | **0.12346** | 25 |

出力: `outputs/dsec_detection_end_to_end/scratch/*/seed_0/test_metrics.json`

### 全層Fine-tuning

| 条件 | Frozen mAP | Fine-tune mAP | 差 | Fine-tune AP50 | Fine-tune AP75 |
|---|---:|---:|---:|---:|---:|
| E0 | 0.37852 | 0.30931 | -0.06921 | 0.48738 | 0.32946 |
| E2 | 0.36869 | 0.35721 | -0.01148 | 0.55658 | 0.38129 |
| E4 | 0.38436 | 0.35955 | -0.02481 | 0.53222 | 0.39603 |

この設定では全層Fine-tuningによるmAP改善は確認されなかった。特にpedestrian APが低下した。
出力: `outputs/dsec_detection_end_to_end/finetune/*/seed_0/test_metrics.json`

### E4 temporal部分 + headのみ更新

Event encoderを固定し、LSTMと検出headを更新した条件。

| 条件 | mAP | AP50 | AP75 | AP car | AP pedestrian |
|---|---:|---:|---:|---:|---:|
| E4 temporal + head | 0.38181 | 0.67657 | 0.38323 | 0.51081 | 0.25280 |
| E4 temporal + head, dropout学習 | 0.38313 | 0.67946 | 0.38342 | 0.53988 | 0.22638 |

出力:

- `outputs/dsec_detection_temporal_head/finetune/E4/seed_0/test_metrics.json`
- `outputs/dsec_detection_temporal_head_dropout/finetune/E4/seed_0/test_metrics.json`

## 4. DSEC-Detection: Event gap評価

評価中に1 / 2 / 4 / 8フレームのevent入力を欠落させたときのoverall mAP。

| 条件 | gap 0 | gap 1 | gap 2 | gap 4 | gap 8 |
|---|---:|---:|---:|---:|---:|
| Frozen E4 | 0.3842 | 0.3830 | 0.3799 | 0.3734 | 0.3555 |
| Temporal FT | 0.3818 | 0.3805 | 0.3759 | 0.3628 | 0.3369 |
| Temporal FT + dropout | 0.3831 | 0.3821 | 0.3802 | 0.3728 | 0.3550 |

gap 8での低下量:

- Frozen E4: `-0.0286`
- Temporal FT: `-0.0449`
- Temporal FT + dropout: `-0.0281`

Temporal fine-tuningだけでは欠落耐性が悪化したが、downstream学習時のdropoutでFrozen E4相当まで
回復した。gap内mAPや回復直後のsubsetはフレーム数が少ないため、overall mAPより慎重に解釈する。

出力:

- `outputs/dsec_detection_gap_e4/summary.csv`
- `outputs/dsec_detection_gap_e4_temporal_dropout/summary.csv`

## 5. DSEC-Semantic: Frozen Linear + CE

11クラス、640 x 440、EventState backbone固定、1x1 Linear head + CE。6系列train / 2系列valで
epoch数を選択し、8系列でheadを再学習して公式3 test系列を評価した。全条件で評価できたのは
2,806 frames（790,169,600 pixels）。

| 条件 | 使用特徴 | mIoU | Pixel Accuracy | Mean Class Accuracy |
|---|---|---:|---:|---:|
| E0 | `z` | 0.59614 | 0.91561 | 0.67852 |
| E1 | `h` | 0.60383 | 0.91817 | 0.69234 |
| E2 | `h` | 0.60057 | 0.91687 | 0.68718 |
| E3 | `h` | 0.60389 | 0.91889 | 0.69253 |
| E4 | `h` | 0.60148 | 0.91764 | 0.68723 |
| Hybrid | `h` | **0.60843** | **0.92018** | **0.69661** |

HybridとE1の直接比較:

- mIoU: `0.60383 -> 0.60843`（`+0.00460`, 約 `+0.46` point）

DetectionとSemanticの両方で、Random + Streamが対応するRandom条件を小幅に上回った。

出力:

- `outputs/dsec_semantic_frozen_linear/{E0,E1,E2,E3,E4}/seed_0/test_metrics.json`
- `outputs/dsec_semantic_frozen_linear/HYBRID_noaug_cache/seed_0/test_metrics.json`

## 6. DSEC-Semantic: Head / Loss 2 x 2 ablation

表現をHybrid `h`に固定し、headとlossのみを変更した。Backboneは全条件でFrozen。
`GEP patch`はGEPリポジトリの単一スケール`BaselineSegHead`相当であり、多段特徴を使う
UPerNet完全再現ではない。

| Head | Loss | mIoU | Pixel Accuracy | Mean Class Accuracy | Linear+CEとの差 |
|---|---|---:|---:|---:|---:|
| Linear | CE | 0.60843 | 0.92018 | 0.69661 | 0.00000 |
| Linear | CE + Dice | 0.61224 | 0.91878 | **0.71579** | +0.00382 |
| GEP patch | CE | 0.60617 | **0.92179** | 0.68786 | -0.00226 |
| GEP patch | CE + Dice | **0.61462** | 0.92016 | 0.71252 | **+0.00619** |

要因別のmIoU差:

- LinearでDice追加: `+0.00382`
- CEでGEP patchへ変更: `-0.00226`
- GEP patchでDice追加: `+0.00845`
- Diceの平均主効果: `+0.00613`
- Headの平均主効果: `+0.00006`
- Head x Diceの相互作用: `+0.00464`

解釈:

- 改善の中心はDice lossである。
- GEP patch head単独では改善しなかった。
- GEP patchとDiceを併用した条件が最高mIoUとなった。
- GEP patch + DiceはLinear + CEに対して、pole `+0.04655`、traffic sign `+0.01634`、
  sidewalk `+0.01289`、car `+0.01252`、person `+0.00835`改善した一方、wallは
  `-0.03161`低下した。
- 表現間の主比較には引き続きLinear + CEを用い、このablationはdecoder/lossの追加検証として扱う。

出力:

- `outputs/dsec_semantic_frozen_head_loss_ablation/HYBRID_noaug_cache/*/seed_0/test_metrics.json`

## 7. DSEC Hybrid / Augmentation事前学習

| 条件 | step | 直近train loss | h projected cosine | throughput |
|---|---:|---:|---:|---:|
| Hybrid, no augmentation, cached teacher | 100,000 | 0.09978 | 0.9667 | 9.963 sample/s |
| Hybrid, no augmentation, online teacher | 100,000 | 0.09981 | 0.9667 | 5.989 sample/s |
| Hybrid, augmentation, online teacher | 100,000 | 0.1164 | 0.9612 | 6.014 sample/s |

cached/online teacherのno-augmentation条件はほぼ一致した。augmentation条件はpretrain lossとcosineでは
悪化したが、異なるaugmentation条件間のlossだけで有効性を判断せず、下流評価を用いる。

既知の下流結果:

- Hybrid no-augmentation cached teacher Frozen Det: mAP `0.39209`
- Hybrid augmentation online teacher Frozen Det: 実行完了報告あり。ただし数値はこの台帳へ未転記。

出力: `outputs/dsec_hybrid_aug/`

## 8. M3ED事前学習・Semantic validation

M3EDの5系列を使った`h`蒸留・1層LSTMの途中結果。

| 条件 | step | 直近train loss | 最新validation loss | best validation |
|---|---:|---:|---:|---:|
| Hybrid + dropout | 100,000 | 0.06842 | 0.5128 | 0.4748 @ 3,000 |
| Hybrid, no dropout | 100,000 | 0.06490 | 0.5143 | 0.4713 @ 3,000 |
| Random + dropout | 84,180時点 | 0.07116 | 0.5184 @ 84,000 | 0.4856 @ 2,000 |

Random + dropoutは89,000 step checkpointから100,000 stepへ再開した。最終checkpointの存在は
確認済みだが、100,000 step時点の集約値はこの台帳へ未転記。

出力: `outputs/m3ed_state_dropout_factorial_20260920_145338/`

### Frozen Linear + CE

M3ED InternImage疑似ラベルの11クラスを用い、4系列でheadを学習し、
`car_urban_day_ucity_small_loop`をvalidationとして評価した。EventState backboneはFrozen。

| 事前学習条件 | mIoU | Pixel Accuracy | Mean Class Accuracy | best epoch |
|---|---:|---:|---:|---:|
| Random, no dropout | 0.36889 | 0.73351 | 0.47826 | 50 |
| Hybrid, no dropout | 0.37388 | 0.73799 | 0.48405 | 25 |
| Hybrid + dropout | **0.37611** | **0.73815** | 0.48372 | 40 |

出力: `outputs/m3ed_semantic_frozen_linear/*/seed_0/validation_metrics.json`

### Hybrid + dropout: Head / Loss 2 x 2 ablation

| Head | Loss | mIoU | Pixel Accuracy | Mean Class Accuracy | Linear+CEとの差 | best epoch |
|---|---|---:|---:|---:|---:|---:|
| Linear | CE | 0.37611 | 0.73815 | 0.48372 | 0.00000 | 40 |
| Linear | CE + Dice | **0.38392** | 0.73902 | 0.49336 | **+0.00781** | 50 |
| GEP patch | CE | 0.37552 | **0.73934** | 0.47908 | -0.00059 | 10 |
| GEP patch | CE + Dice | 0.38280 | 0.73510 | **0.49895** | +0.00669 | 25 |

M3EDでもDiceが有効だった。最高mIoUはLinear + CE + Diceであり、GEP patch単体の改善は
確認されなかった。E2VIDの公開値39.40%との差は約1.01 pointだが、クラス数、split、入力、
学習方式が異なるため直接比較には用いない。

出力:
`outputs/m3ed_semantic_frozen_head_loss_ablation/hybrid_dropout/*/seed_0/validation_metrics.json`

## 9. Event activity: DSEC / M3ED

prepared event tensor上のevent density分布。

| Dataset | frames | sequences | p1 | p5 | p10 | median | p90 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DSEC | 78,284 | 60 | 2,448,252.5 | 8,948,289.7 | 12,382,362.6 | 32,600,281.9 | 76,238,557.3 |
| M3ED | 34,009 | 5 | 70,980.9 | 159,440.1 | 341,666.7 | 12,748,697.9 | 38,957,291.7 |

M3EDはDSECより低event activityの裾が大幅に広く、長い低event区間も含む。そのため、LSTM状態保持の
評価にはDSECよりM3EDの方が適している可能性がある。

出力: `outputs/event_activity/dsec_vs_m3ed_density/`

## 10. 現時点の主要な観察

1. `h`蒸留は`z`蒸留よりFrozen Detection / Semanticで良好な傾向を示した。
2. `z/h`同時蒸留は、現設定では`h`単独蒸留を上回らなかった。
3. Random + Stream事前学習は、Random単独よりDetectionとSemanticの両方で小幅に改善した。
4. 全層Fine-tuningはFrozen backbone評価を上回らなかった。
5. Event gap耐性はdownstream dropout学習で改善した。
6. SemanticではDice lossが有効で、GEP patch + Diceが最高mIoUとなった。
7. DSECは低event区間が比較的少なく、状態保持の優位性を測るにはM3EDや実機RCカー評価が重要である。

## 11. 未完了・追記待ち

- [ ] M3ED Random + dropout 100,000 stepの最終集約値を転記
- [ ] M3ED特徴可視化（Random continuous / Hybrid continuous / Hybrid clip reset）
- [x] M3ED downstream Semantic Linear+CE（Random/Hybrid/dropout）
- [x] M3ED downstream Semantic Head/Loss 2 x 2（Hybrid+dropout）
- [ ] M3ED Linear+CE+DiceでRandom/Hybrid/dropoutの事前学習要因を再比較
- [ ] Hybrid augmentation checkpointのDSEC Frozen Detection数値転記
- [ ] DSEC Semantic head/loss ablationの複数seed評価
- [ ] DSEC以外のdomain transfer評価
- [ ] RCカーopen-loop / closed-loop評価
- [ ] JEPA teacherとの融合・比較

## 12. 更新ルール

- test結果を追加するときは、対応する`test_metrics.json`のパスを必ず残す。
- 単一seedと複数seed平均を混同しない。
- Frozen、Fine-tuning、Scratchを同じ欄で暗黙に比較しない。
- 異なるhead/lossの結果を、表現そのものの優劣として扱わない。
- 未完了値、途中step、smoke testは明示する。

## 13. DSEC activity比較のsmokeと本番起動（2026-09-23記録）

ユーザーから100 step smokeの完了報告を受領。条件は `baseline_e2`、
`activity_only`、`scale_event_full`。DSEC-Det train 41系列で事前学習し、
validation/testは使用しない。seedは起動既定値の0（保存configは未照合）。
共通設定はclip長8、batch size 8。出力先:

`/home/iASL/Arata_repo/EventState/outputs/dsec_activity_smoke_20260922_231607`

提示されたScaleEvent型損失のstep 100ログ（ファイル名はログ断片に含まれず、
損失項から `scale_event_full` 相当と判断）:

| 指標 | 値 |
|---|---:|
| loss | 0.31568 |
| h_distill_loss | 0.065251 |
| z_distill_loss | 0.25043 |
| active_patch_fraction | 0.78654 |
| grad_norm | 0.29122 |
| optimizer_step_skipped | 0 |
| samples_per_second | 8.8763 |
| gpu_memory_mb | 20524 |

これは動作確認の値であり、下流mAP/mIoUや手法の改善を示す結果ではない。
他2条件の最終数値は未受領。

続いて同じ3条件をGPU 0/1/2で `--stage full --skip-tests` により起動したとの報告あり。
本番は100,000 step、出力は `outputs/dsec_activity_full_<起動日時>`。
正確な出力ディレクトリ名と学習進行・最終結果は未確認。

2026-09-24追記: ユーザーから本番学習が終了したようだとの報告あり。
条件・split・seedは上記の起動条件。3条件の100,000 step到達、最終checkpoint、
最終数値はまだ未照合であり、正常終了確認済みとは扱わない。

### 本番100,000 step到達確認（2026-09-24追加）

後続のユーザー提供ログで、全3条件のstep 100000と最終checkpointの存在を確認。
出力ルートは `/home/iASL/Arata_repo/EventState/outputs/dsec_activity_full_20260923_000937`。
ログは `logs/<条件名>.log`、重みは `<条件名>/checkpoints/step_00100000.pt`（各277M）。
checkpointのロード検証は未実施。splitはDSEC-Det train41、事前学習val/testなし、
seedは起動既定値0（保存config未照合）、clip長8、batch size 8。

| 条件 | 最終step loss | h loss | z loss | h projected cosine | z projected cosine | active率 | grad norm | samples/s | GPU memory MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_e2 | 0.18805 | 0.091518 | 0.096530 | 0.96949 | 0.96782 | 未記録 | 0.44905 | 9.5659 | 17065 |
| activity_only | 0.18862 | 0.072590 | 0.116030 | 0.96253 | 0.96330 | 0.75991 | 0.47226 | 10.324 | 16952 |
| scale_event_full | 0.083002 | 0.018364 | 0.064638 | 0.95669 | 0.96261 | 0.75084 | 0.10510 | 6.1957 | 20524 |

各条件の提示された最後3回の記録では `optimizer_step_skipped=0`。全期間のskip集計ではない。
数値は最後の学習ログであり、全データ平均ではない。マスク対象・損失形式が異なるため
lossの大小で優劣を判断しない。最終stepのevent_countも条件間で異なるため、同一batch比較ではない。
次は同じ下流条件でFrozen Detection / Semanticを評価する。下流mAP/mIoUは未取得。

## 14. Activity事前学習: Frozen DSEC Detection h

ユーザー提供の `test_metrics.json` を記録。事前学習は§13の100,000 step重み、
下流はseed 0、continuous h、backbone固定、YOLOX型headのみ学習。
提示した起動条件はbatch 16・50 epoch・FP16・従来損失（activity重み1/1）。
公式41/6/13分割のvalでbest.ptを選択し、testで評価。
`protocol=dsec-det`、`coordinate_space=dsec_det_distorted`。best epochは未受領。

| 条件 | mAP | AP50 | AP75 | AP car | AP pedestrian | AP small | AP medium | AP large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_e2 | 0.37778238 | 0.67310797 | 0.37677932 | 0.50850079 | 0.24706397 | 0.13867482 | 0.39766928 | 0.59484951 |
| activity_only | 0.37342058 | 0.67779599 | 0.35627772 | 0.50928362 | 0.23755755 | 0.13820554 | 0.39278423 | 0.59727616 |
| scale_event_full | 0.37427887 | 0.67851461 | 0.35585001 | 0.51983709 | 0.22872064 | 0.15040354 | 0.39414030 | 0.56004745 |

出力（サーバー）:
`/home/iASL/Arata_repo/EventState/outputs/dsec_detection_activity_20260923_h/{baseline_e2,activity_only,scale_event_full}/seed_0/test_metrics.json`

特徴キャッシュ:
`/home/iASL/Arata_repo/dataset/DSEC_cache/detection_features/activity_20260923_h/<条件名>/dsec_det`

同時実行したbaselineに対するmAP差はactivity_onlyが−0.43618 point、
scale_event_fullが−0.35035 point（0–100表記）。AP50は上昇したが、AP75と
pedestrian APは低下した。単一seedであり有意差は未検証。
過去のE2 0.36869とは区別し、今回の比較基準は0.37778238とする。
この結果だけでz/hの相補性、低活動領域での性能、Semanticの効果は判断できない。
予定済みのSemanticおよびz/concat評価を進め、testを用いた重み・閾値の調整は行わない。

## 15. Activity事前学習: Frozen DSEC Semantic h

ユーザー提供の公式test JSONを記録。§13の100,000 step重み、seed 0、continuous h、
Frozen backbone、Linear head + CE、下流activity重みなし。
提示した起動条件はbatch 8、開発50 epoch、FP16。公式trainの6/2分割でepochを選択し、
headを初期化し直して全8系列で再学習、公式test 3系列を評価する既存runnerを使用。
選択epoch数は未受領。全条件のevaluated_pixelsは790,169,600で一致。

| 条件 | mIoU | Pixel accuracy | Mean class accuracy | baseline比mIoU (point) |
|---|---:|---:|---:|---:|
| baseline_e2 | 0.6005323404125538 | 0.9168447950920916 | 0.6870124260848327 | 0 |
| activity_only | 0.5897342979648699 | 0.9150212156985033 | 0.6777412867096996 | −1.07980 |
| scale_event_full | 0.588328497455661 | 0.9155564311762943 | 0.6719785038555767 | −1.22038 |

| Class IoU | baseline_e2 | activity_only | scale_event_full |
|---|---:|---:|---:|
| background | 0.93925240 | 0.93609110 | 0.93740680 |
| building | 0.82943686 | 0.82306586 | 0.82694177 |
| fence | 0.24227367 | 0.23281210 | 0.22842223 |
| person | 0.32195141 | 0.27222079 | 0.25678517 |
| pole | 0.15524223 | 0.13985178 | 0.14917611 |
| road | 0.93503312 | 0.93787378 | 0.93655054 |
| sidewalk | 0.66460490 | 0.67571522 | 0.66567616 |
| vegetation | 0.84206051 | 0.83564423 | 0.83692761 |
| car | 0.82050617 | 0.81152706 | 0.81683195 |
| wall | 0.42468745 | 0.42209278 | 0.41470152 |
| traffic_sign | 0.43080702 | 0.40018258 | 0.40219362 |

出力（サーバー）:
`/home/iASL/Arata_repo/EventState/outputs/dsec_semantic_activity_20260923_h/{baseline_e2,activity_only,scale_event_full}/seed_0/test_metrics.json`

特徴キャッシュ:
`/home/iASL/Arata_repo/dataset/DSEC_cache/semantic_features/activity_20260923_h/<条件名>`

Semanticラベル: `/home/iASL/Arata_repo/dataset/DSEC/task_labels/semantic`。
両activity条件は11クラス中9クラスでbaselineを下回り、roadとsidewalkで上回った。
personの低下はそれぞれ−4.97306 / −6.51662 point。
Frozen hではDetection/Semanticの両方で改善を確認できなかったが、単一seedで有意差は未検証。
hへの直接蒸留領域を限定した影響は原因仮説であり、クラス別activity測定なしに断定しない。
z/concatおよび低活動領域での評価は未実施。次は予定済みのz/concat比較を行う。

## 16. Semantic z/concat: Frozen Linear+CE

2026-09-25にbaseline_e2 / activity_only / scale_event_fullの全条件について
z / concatの完了表示と、後続で計6実験のtest JSONを受領。選択epochは未受領。
提示コマンドでは§13の100,000 step重み、Frozen Linear+CE、seed 0、batch 8、
開発50 epoch、6/2でepoch選択→全8系列でhead再学習→公式test 3系列。
下流activity重みなし。z/hを一度に抽出した共通cacheを使用。

出力（サーバー）:
`/home/iASL/Arata_repo/EventState/outputs/dsec_semantic_activity_20260923_zh/<条件名>/<z|concat>/seed_0/test_metrics.json`

キャッシュ:
`/home/iASL/Arata_repo/dataset/DSEC_cache/semantic_features/activity_20260923_zh/<条件名>`

全6条件でrole=test、evaluated_pixels=790,169,600。

| 条件 | feature | mIoU | Pixel accuracy | Mean class accuracy |
|---|---|---:|---:|---:|
| baseline_e2 | z | 0.595919275782201 | 0.9149983244103544 | 0.6791772736658802 |
| baseline_e2 | concat | 0.5995933364506295 | 0.9165051085235372 | 0.6833152562051312 |
| activity_only | z | 0.5978721433045646 | 0.9161309192355667 | 0.6820371420335752 |
| activity_only | concat | 0.5986879464900309 | 0.9168519378624538 | 0.6836284479653612 |
| scale_event_full | z | 0.5957919884934975 | 0.9153792730067064 | 0.6780036755768604 |
| scale_event_full | concat | 0.5993057068798803 | 0.9177549794373259 | 0.6810438682149224 |

| Class IoU | baseline z | baseline concat | activity z | activity concat | scale z | scale concat |
|---|---:|---:|---:|---:|---:|---:|
| background | 0.93509156 | 0.93682284 | 0.93467207 | 0.93679622 | 0.93520471 | 0.93874515 |
| building | 0.82530405 | 0.82847793 | 0.82519969 | 0.82752573 | 0.82500331 | 0.83096521 |
| fence | 0.22837901 | 0.23074692 | 0.22379475 | 0.22538436 | 0.22642701 | 0.22639580 |
| person | 0.32536316 | 0.32811784 | 0.32349545 | 0.31845643 | 0.31876352 | 0.31435709 |
| pole | 0.16016384 | 0.16285425 | 0.16404143 | 0.16159233 | 0.16427867 | 0.16478901 |
| road | 0.93409611 | 0.93536836 | 0.93717756 | 0.93760418 | 0.93431008 | 0.93664460 |
| sidewalk | 0.65865215 | 0.66469434 | 0.67370747 | 0.67474153 | 0.66283802 | 0.67169574 |
| vegetation | 0.83785621 | 0.84087855 | 0.83853796 | 0.84086304 | 0.83835369 | 0.84271702 |
| car | 0.81629096 | 0.82087597 | 0.82004821 | 0.82020399 | 0.82020779 | 0.82531374 |
| wall | 0.40976228 | 0.41736508 | 0.41355420 | 0.41681214 | 0.40825305 | 0.41860086 |
| traffic_sign | 0.42415271 | 0.42932462 | 0.42236479 | 0.42558746 | 0.42007202 | 0.42213854 |

同じfeatureのbaseline比mIoUはactivity z +0.19529、activity concat −0.09054、
scale z −0.01273、scale concat −0.02876 point。
concat−zはbaseline +0.36741、activity +0.08158、scale +0.35137 point。
activity条件のconcatはh単独の低下を大きく回復するが、同じconcatのbaselineを超えない。
baselineにもconcat−zの改善があり、concatの入力次元・headパラメータ数も増えるため、
これだけでactivity特有の相補性や長期記憶の改善とは結論できない。
単一seedで小差の有意性は未検証。低活動領域の性能は依然未測定。

## 17. h活動制約の緩和：事前学習の完了報告（2026-09-26受領）

ユーザー提示のランチャーログで、以下の全3条件についてsmoke・fullのcomplete表示を確認。
本番コマンドは `run_h_relaxation --stage full --skip-tests`。
設定上はseed=0、DSEC-Det train41、validationなし、100,000 step、batch=8、clip=8。
追加のユーザー提示ログで全条件100,000 step到達と最終checkpointの存在を確認。
checkpointのロード検証は未実施、下流評価値は未受領。

| 条件 | z蒸留 | h蒸留 | 本番GPU |
|---|---|---|---|
| active_z_only | activeのみ | 無効 | 0 |
| active_z_h_all | activeのみ | 全領域、重み1 | 1 |
| active_z_h_soft | activeのみ | inactive=1、active=0.5 | 2 |

全条件cosine＋二乗L2。hは重み付き平均であり、ScaleEventのL1/Gram損失ではない。
z-onlyはtemporal/h projectorが未学習なので下流はzのみを対象とする。

サーバー上の出力ルート:

- smoke: `/home/iASL/Arata_repo/EventState/outputs/dsec_activity_h_relaxation_smoke_20260925_103516`
- full: `/home/iASL/Arata_repo/EventState/outputs/dsec_activity_h_relaxation_full_20260925_182735`

各ルート配下の `logs/<条件名>.log` にログ、`<条件名>/checkpoints/` にcheckpointを保存する設定。
最終checkpointは各条件の `checkpoints/step_00100000.pt`。

| 条件 | 最終loss | h distill（診断値） | z distill | active fraction | checkpointサイズ |
|---|---:|---:|---:|---:|---:|
| active_z_only | 0.10806 | 3.0572（目的に不使用） | 0.10806 | 0.75991 | 262M |
| active_z_h_all | 0.20348 | 0.097399 | 0.10608 | 0.76279 | 277M |
| active_z_h_soft | 0.20148 | 0.094694 | 0.10678 | 0.76279 | 277M |

提示された末尾3 stepでは全条件optimizer_step_skipped=0、loss・勾配は有限。
z-onlyのtemporal/h projectorのgrad_norm=0はh蒸留無効の設定通り。
h-all/h-softの最終h projected cosineは0.96753/0.96747。
損失の対象・枝数が異なるためtotal lossを条件間の性能比較に使わない。
サーバーの/homeは3.5T中3.1T使用、空き268G（92%使用）。
次は従来のSemantic開発6/2分割、Frozen Linear+CE・seed0・batch8・50 epochでvalidation比較。
testはこの開発段階では使用しない。

## 18. h活動制約の緩和：Semantic開発評価の完了報告（2026-09-27）

ユーザーからactive_z_only、active_z_h_all、active_z_h_softの全complete表示を受領。
提示済みコマンドではtrain/val特徴抽出、開発head学習、best checkpointのval評価を実行。
条件はFrozen Linear+CE、下流activity重みなし、seed0、batch8、50 epoch、従来のtrain6/val2。
対象はactive_z_onlyのz、他2条件のh/z/concat（計7 head）。事前学習は§17の最終100,000 step。

出力ルート（ユーザー確認済み）:
`/home/iASL/Arata_repo/EventState/outputs/dsec_semantic_h_relaxation_20260925_182735`

指標の保存先は `<条件名>/<feature>/seed_0/validation_metrics.json`、
選択checkpointは同じディレクトリの `development/best.pt`。
2026-09-27に7件のJSONを受領。best epochは未受領。公式train8での再学習・test評価は未実施。
既存のtest mIoUと今回のval mIoUを直接比較しない。

全7件でrole=val、evaluated_pixels=633,036,800。

| 条件 | feature | mIoU | Pixel accuracy | Mean class accuracy |
|---|---|---:|---:|---:|
| active_z_only | z | 0.5936550348768449 | 0.9139634978566807 | 0.6666766395201381 |
| active_z_h_all | z | 0.5976478936737156 | 0.915098237574814 | 0.6749755879087276 |
| active_z_h_all | h | 0.5896110949675109 | 0.9139837146908363 | 0.6636134446003449 |
| active_z_h_all | concat | 0.6004046401519081 | 0.915991784363879 | 0.6789537606022189 |
| active_z_h_soft | z | 0.5988787156129507 | 0.9155894033332659 | 0.677557200136638 |
| active_z_h_soft | h | 0.5900111973447252 | 0.9143810817949288 | 0.6646528956543013 |
| active_z_h_soft | concat | 0.6015226328610124 | 0.9165077227737787 | 0.6811112558438454 |

クラス順: background, building, fence, person, pole, road, sidewalk, vegetation, car, wall, traffic_sign。
各行のclass_IoU（元JSONの精度を保持）:

- active_z_only/z: `[0.9360979234002375, 0.811270060054022, 0.24968635311096482, 0.27756004541221097, 0.18545733825366464, 0.9311316590545105, 0.6999662969725184, 0.8170628303863302, 0.8007221377749288, 0.4577051461379717, 0.3635455930879333]`
- active_z_h_all/z: `[0.9391977698016432, 0.8123044231538853, 0.2778889555772978, 0.2755216416623556, 0.18853271638510946, 0.9330807274416958, 0.7071161948363351, 0.8182893957140804, 0.7998619517201754, 0.4593131501361804, 0.36301990398211315]`
- active_z_h_all/h: `[0.9413831996294401, 0.8117125340598353, 0.259858724907728, 0.25630682647065545, 0.16968037782885634, 0.931928479647213, 0.6940432303346913, 0.8170045268252063, 0.7918067971527415, 0.4534537693196394, 0.3585435784666131]`
- active_z_h_all/concat: `[0.9412133147552542, 0.8154690469794122, 0.2841760625052086, 0.27785715115401144, 0.19074775660285928, 0.9333524760825888, 0.7057371144083374, 0.821391368035048, 0.7998546883216833, 0.4669071430160013, 0.3677449198105855]`
- active_z_h_soft/z: `[0.9400321180918663, 0.8139770221460821, 0.2878758664528983, 0.2741650538434817, 0.18867001015937548, 0.9336432774746328, 0.7088978603837243, 0.8191646366319894, 0.7987897736713654, 0.459945887784805, 0.3625043651022366]`
- active_z_h_soft/h: `[0.9423163337546286, 0.8126379621382159, 0.26216163783940394, 0.2507862962806603, 0.1690579914568633, 0.9327901970257662, 0.6964496580189236, 0.8170713180693923, 0.7925353849085202, 0.4570748582475157, 0.3572415330520869]`
- active_z_h_soft/concat: `[0.9422767404864723, 0.8172686146389362, 0.2928824548316412, 0.276149046707599, 0.19109060673235415, 0.9338397526860112, 0.7072823183437482, 0.8223461178000963, 0.7990631583304209, 0.46749548594430734, 0.3670546649695495]`

同じzでz-onlyに対しh-allは+0.39929、h-softは+0.52237 point。
concat−zはh-all +0.27567、h-soft +0.26439 point。
soft−allはz +0.12308、h +0.04001、concat +0.11180 point。
h単独は各条件のz未満。h目的追加による共有encoderへの影響と整合するが、因果機構や長期記憶の証明ではない。
単一seedで小差の有意性は不明。baseline_e2と旧hard maskの同じval結果がないため、活動制約緩和による回復はまだ判定しない。
次は既存baseline_e2/activity_onlyの開発best checkpointを同じvalで比較する。test値をこの比較へ混ぜない。

## 19. 従来baseline・hard maskのSemantic validation再評価（2026-09-27）

既存の開発用best headと特徴cacheによる6件の評価完了・JSONを受領。追加学習なし。
Frozen Linear+CE、seed0、開発train6/val2、50 epochからbest選択。best epoch番号は未受領。
全件role=val、evaluated_pixels=633,036,800。下流activity重みなし。事前学習は§13のtrain41・100,000 step。

出力: `/home/iASL/Arata_repo/EventState/outputs/dsec_semantic_activity_validation_20260927/<条件>/<feature>/validation_metrics.json`。
hのheadは `outputs/dsec_semantic_activity_20260923_h/<条件>/seed_0/development/best.pt`、
z/concatは `outputs/dsec_semantic_activity_20260923_zh/<条件>/<feature>/seed_0/development/best.pt`。
キャッシュは `/home/iASL/Arata_repo/dataset/DSEC_cache/semantic_features/activity_20260923_<h|zh>/<条件>`。

| 条件 | feature | mIoU | Pixel accuracy | Mean class accuracy |
|---|---|---:|---:|---:|
| baseline_e2 | h | 0.5885415879336299 | 0.9140888270634503 | 0.6616996918758157 |
| baseline_e2 | z | 0.5964338328835226 | 0.9145161734673245 | 0.6760015569427753 |
| baseline_e2 | concat | 0.5994227128651685 | 0.916260323254509 | 0.6782709467828725 |
| activity_only | h | 0.5825927012599785 | 0.913406778247331 | 0.6579835623770273 |
| activity_only | z | 0.5983869417449444 | 0.9159347876774304 | 0.6789321521764847 |
| activity_only | concat | 0.6012808220147776 | 0.9170934485957214 | 0.6817710396285337 |

クラス順: background, building, fence, person, pole, road, sidewalk, vegetation, car, wall, traffic_sign。
class_IoU（元JSONの精度を保持）:

- baseline_e2/h: `[0.9405627134507942, 0.8128041329557507, 0.2494364704501468, 0.25439572981230135, 0.171728161418259, 0.9318197493488624, 0.6926168102209304, 0.8183171563145719, 0.7910141576169959, 0.4560662508855379, 0.3551961347957774]`
- baseline_e2/z: `[0.9391972699744885, 0.813879935884694, 0.2830207674146338, 0.2745171810464948, 0.18775045920543676, 0.9324426035366091, 0.7011285552779966, 0.8184651480453127, 0.7934416186886906, 0.454402190862604, 0.3625264317817883]`
- baseline_e2/concat: `[0.9412323939103008, 0.8170886640382562, 0.28004360851833776, 0.27530516957339624, 0.18915816879423697, 0.9339096714124603, 0.7069638098291856, 0.8221465626936814, 0.7983900267094476, 0.46473829051029014, 0.3646734755272609]`
- activity_only/h: `[0.9412020326272454, 0.8122714934500557, 0.3093448460034503, 0.20887690177302717, 0.146156156478747, 0.9339782050696167, 0.7012974880504388, 0.8113243754053354, 0.780686289485497, 0.4525644094196982, 0.31081751609665215]`
- activity_only/z: `[0.9409424742078872, 0.8144474986560141, 0.2998386850501468, 0.26846430861491943, 0.18602124818831486, 0.9354477241190492, 0.7142541370960908, 0.8181646242652423, 0.7970809104968626, 0.45713758968307094, 0.3504571588167913]`
- activity_only/concat: `[0.9434938483925662, 0.8179500266323908, 0.3074495989054775, 0.27163065813470166, 0.18784080124743335, 0.9359233930904939, 0.7139652348046926, 0.8215318362903758, 0.7961791287338715, 0.46429542420178443, 0.35382909172876637]`

§18と同一valで比較すると、hard maskからh-all/h-softへの変更でh mIoUは+0.70184/+0.74185 point。
一方concatはhard=60.12808%、all=60.04046%、soft=60.15226%であり、soft−hardは+0.02418 pointのみ。
baseline concat=59.94227%に対しhard +0.18581、all +0.09819、soft +0.20999 point。
非活動領域限定を緩めるとh単独が回復する仮説を支持する単一seedの結果だが、concatの優位や低活動領域での記憶改善は未証明。
次の提案はbaseline/hard/softのconcatでhead seed1,2を追加（seed0は既存）し、3 seed比較。
事前学習seedは固定のため、この比較はheadのばらつきのみを検証する。

## 20. Semantic concatのhead seed追加：完了報告（2026-09-27）

ユーザー提示ログでbaseline_e2、activity_only（hard）、active_z_h_softの
seed1・seed2、計6ジョブのcomplete表示を確認。seed1を3 GPUで実行し、全条件完了後seed2を実行。
提示コマンドではFrozen concat Linear+CE、通常の下流損失、50 epoch、batch8、FP16、
従来のtrain6/val2でhead学習し、development/best.ptでvalidation評価を実施。
事前学習checkpointは従来のseed0・100,000 stepを固定。追加事前学習・test評価なし。

保存先:
`/home/iASL/Arata_repo/EventState/outputs/dsec_semantic_concat_seeds_20260927/<条件>/seed_<1|2>/validation_metrics.json`

6件のJSONを受領。best epoch番号は未受領。全件feature=concat、role=val、evaluated_pixels=633,036,800。

| 条件 | head seed | mIoU | Mean class accuracy | Pixel accuracy |
|---|---:|---:|---:|---:|
| baseline_e2 | 1 | 0.5982448118518318 | 0.6761172894068253 | 0.9164632703817535 |
| baseline_e2 | 2 | 0.5983638131214635 | 0.6748146178059966 | 0.9166613805074207 |
| activity_only | 1 | 0.600766018521001 | 0.6794716500371876 | 0.9180572503841798 |
| activity_only | 2 | 0.600883428667169 | 0.6803142984120325 | 0.9178686736695244 |
| active_z_h_soft | 1 | 0.6004964631040933 | 0.6792303297197196 | 0.9167582484936104 |
| active_z_h_soft | 2 | 0.6007181576123003 | 0.6789579844997969 | 0.9171617432035547 |

class_IoU順: background, building, fence, person, pole, road, sidewalk, vegetation, car, wall, traffic_sign。

- baseline_e2/seed1: `[0.9412119559531955, 0.8168952154705887, 0.2716243024082978, 0.2696233256320197, 0.18645424691860257, 0.9340882085176158, 0.7098949493302907, 0.82273521874614, 0.8010625508693785, 0.4646658890995534, 0.36243706742446613]`
- baseline_e2/seed2: `[0.9411863810019895, 0.8168720155164946, 0.27209561714449554, 0.272047061934034, 0.184624753381827, 0.9344019103368864, 0.7105468746194359, 0.8222887842871537, 0.8005526047552579, 0.46326390523289984, 0.36412203612562466]`
- activity_only/seed1: `[0.9441668230089059, 0.818480242129556, 0.29503780364420795, 0.26697320161700533, 0.18771872850104476, 0.9372161916668019, 0.7221829982144412, 0.8227782180282956, 0.7999849838428384, 0.4630320536927894, 0.35085495938512473]`
- activity_only/seed2: `[0.9440562263843674, 0.8182966955922754, 0.29694917204318555, 0.2682818843945952, 0.186101499233349, 0.9371437571731918, 0.7212950659569625, 0.8225243199473332, 0.7998206169859785, 0.4610924832634389, 0.3541559943641831]`
- active_z_h_soft/seed1: `[0.9423280629816023, 0.8172708434187967, 0.2854310510815133, 0.2702843826287848, 0.18804586763206907, 0.9340125140462334, 0.710195456744523, 0.823034677683639, 0.8017574600547362, 0.46766920415599766, 0.3654315737171322]`
- active_z_h_soft/seed2: `[0.9429216173298384, 0.8167647066444306, 0.2782241986555508, 0.27110860949670784, 0.18992680858917643, 0.9350697363464991, 0.7146494654707031, 0.8231639074730496, 0.8026086686208093, 0.464717242493485, 0.36874477261505284]`

§18・§19のseed0と合算したmIoU（%、標準偏差は標本標準偏差、ddof=1）:

| 条件 | seed0 | seed1 | seed2 | 平均 ± SD |
|---|---:|---:|---:|---:|
| baseline_e2 | 59.94227 | 59.82448 | 59.83638 | 59.86771 ± 0.06484 |
| activity_only | 60.12808 | 60.07660 | 60.08834 | 60.09768 ± 0.02698 |
| active_z_h_soft | 60.15226 | 60.04965 | 60.07182 | 60.09124 ± 0.05400 |

hard/softは各head seedでbaselineを上回る。平均差は+0.22996/+0.22353 point。
soft−hardはseed0 +0.02418、seed1 −0.02696、seed2 −0.01653 point、平均−0.00643 point。
この3 head seedではsoft優位は確認できず、concatは実質同程度。h単独回復のseed0結果とは区別する。
pretrainは条件ごとに単一seedのcheckpointで固定。事前学習seed・独立系列での再現性や低活動領域の記憶効果は未検証。
次はbaseline/hard/softを同じ二値マスクでactive/inactive別に評価する提案。通常のval全体指標も併記。

## 21. M3ED activity事前学習：本番完了報告（2026-09-29）

ユーザー提示の `run_m3ed_activity --event-statistics .../event_statistics_train4.json
--stage full --skip-tests` のログで、GPU 0/1/2の全3条件のcomplete表示を確認。
ローカルのランチャー実装ではcompleteは各学習プロセスの終了コード0を意味する。
最終stepのログ、checkpointの存在・ロード、保存config、下流指標は未確認。
smoke/preflightの成功ログは今回提示されていない。

| GPU | 条件 | z蒸留 | h蒸留 |
|---|---|---|---|
| 0 | baseline_e2 | 全領域 | 全領域 |
| 1 | activity_only | activeのみ | inactiveのみ（hard） |
| 2 | active_z_h_soft | activeのみ | inactive=1、active=0.5（soft） |

現行ランチャーの設定は全条件cosine＋正規化二乗L2、GEP RGB、Random clip16、
batch4、seed0、augmentation/dropoutなし、100,000 step。seed/batchは既定値であり、
サーバー上の関数定義・launch.txt・保存configとは未照合。ScaleEventのGram損失は使わない。
trainはcity_hall / horse / penno_big_loop / penno_small_loopの4系列、
validationはucity_small_loop（いずれも `car_urban_day_` 接頭辞）。test不使用。
正規化統計の指定先は
`/home/iASL/Arata_repo/dataset/m3ed_cache/half_dagr/event_statistics_train4.json`。
現行ランチャーはtrain4由来を検査し、統計を出力ルートへコピーする。

確認済み出力ルート:
`/home/iASL/Arata_repo/EventState/outputs/m3ed_activity_full_20260927_192110`

設定上の保存先:

- ログ: `<出力ルート>/logs/<条件名>.log`
- 最終重み: `<出力ルート>/<条件名>/checkpoints/step_00100000.pt`（存在未確認）
- 起動情報・統計: `<出力ルート>/launch.txt`、`<出力ルート>/event_statistics.json`

今回の完了は事前学習であり、下流Semantic mIoUや低活動区間での改善を示すものではない。
旧M3ED h-only/Hybrid結果とは蒸留枝・sampling・正規化が異なり得るため、今回の3条件を
同じ最終step・下流条件で比較する。次は最終ログ・重みを確認し、新しい重みから特徴を抽出して
Frozen Semantic validationを行う提案。その後、低活動subsetとcontinuous/resetの対照で
状態保持を検証する。下流評価の起動は今回報告されていない。

### 最終ログ確認とHybrid継続方針（2026-09-29追記）

後続のユーザー提供ログで全条件100,000 stepと最終重み各277Mの存在を確認。
ロード・下流評価は未実施。launch.txtでseed0、batch4、max_steps100000、GPU0/1/2、
revision `af1b19b46b42b6d1bac1479990adb34bd6043578` を確認。保存configは未照合。
split・出力パスは本節の通り。以下は最終stepの値であり全期間平均ではない。

| 条件 | train loss | train h loss | train z loss | grad norm | val loss | val h projected cosine | val z projected cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline_e2 | 0.13234 | 0.063316 | 0.069024 | 0.2718 | 1.1097 | 0.81284 | 0.81727 |
| activity_only | 0.12911 | 0.050691 | 0.078415 | 0.25835 | 0.87647 | 0.81772 | 0.83322 |
| active_z_h_soft | 0.15159 | 0.070427 | 0.081165 | 0.45117 | 0.88558 | 0.81536 | 0.8273 |

最終stepのloss・勾配は有限、skip=0。ただし提示末尾にはbaseline step99343、soft step99761の
train_overflowが各1件ある。全期間のskip数は未集計。現行実装ではoverflow時にglobal_stepを進めない。
最終trainのactive率はhard=0.55755、soft=0.26628、valは両方0.19479。
最終trainのevent_countはbaseline/hard=116850、soft=47223であり同一batch比較ではない。
対象領域・重みが異なるためval lossの大小を性能順位として扱わない。
val低event群は534 frames、low_max=2877（中群533、高群533）。
低群projected cosine（z/h）はbaseline=0.77346/0.76687、hard=0.79415/0.77293、
soft=0.78584/0.77009。教師との整合の診断値であり長期記憶・下流精度の証明ではない。

ユーザーは次にHybridでも学習する方針を表明。Randomの3条件を保持し、対応する
baseline/hard/softをRandom2＋Stream2のHybridで新規学習する準備を追加。未起動。

## 22. M3ED Hybrid activity完了報告とSemantic移行（2026-09-30）

ユーザー提示の `--sampling hybrid --gpus 0,1,2 --stage full --skip-tests` ログで
baseline_e2 / activity_only / active_z_h_softの全complete表示を確認。
出力: `/home/iASL/Arata_repo/EventState/outputs/m3ed_activity_hybrid_full_20260929_131030`。
設定上はseed0、train4/validation1（§21と同じ）、Random2＋Stream2、clip16、100k step、
augmentation/dropoutなし、train4正規化統計。保存launch/configは未受領。
Hybridの最終stepログ・checkpoint存在とロード・学習指標は未確認。正常終了報告と区別する。
設定上の最終重みは `<出力>/<条件>/checkpoints/step_00100000.pt`、ログは `logs/<条件>.log`。

ユーザーはRandom/Hybridの完了を受けSemantic Segmentationへ移行する意向。
`tools/run_m3ed_semantic_activity_comparison.sh` を準備。全6 checkpointの存在を起動前に確認し、
Randomの3条件をGPU0/1/2で実行→全完了後Hybridの3条件を実行。各GPUは1ジョブ。
各モデルのtrain/validationでcontinuous z/hを一度抽出し、Frozen Linear+CEのh/z/concatを
順次学習する（計18 head）。seed0、50 epoch、batch8、FP16、5 epochごとval選択。
既存4系列train / ucity_small_loop validation、InternImage疑似ラベル11クラス。test不使用。

予定出力: `/home/iASL/Arata_repo/EventState/outputs/m3ed_semantic_activity_random_hybrid_20260930/<random|hybrid>/<条件>/<h|z|concat>/seed_0/validation_metrics.json`。
予定cache: `/home/iASL/Arata_repo/dataset/m3ed_cache/semantic_features/activity_random_hybrid_20260930/<random|hybrid>/<条件>`。
新しい専用cacheへ保存し、既存cacheは保持。実行前に空き容量を確認する。
下流起動・結果は未報告。Macでは構文とdry-run（抽出12コマンド・head18コマンド）を確認。

特徴抽出の修正: 旧exporterはtrain抽出時に事前学習val設定を書き換えてからruntimeを作り、
M3ED activityの固定split検査に拒否される。checkpointの元splitを検証・ロードした後に、
独立した抽出configで対象roleのloaderを作るよう変更した。事前学習split検査は維持。
ML依存の実行検証はサーバーで未実施。

### 下流初回起動の失敗（2026-09-30）

ユーザーが上記ランチャーを実行し、Randomのbaseline_e2 / activity_only /
active_z_h_softの全3ジョブでfailed表示。Hybrid下流へは進んでいない。
直前のdfは/home 3.5T、使用3.2T、空き68G、使用率98%。ユーザーは容量不足を推測しているが、
各ログの例外・停止時点・停止後容量は未受領のため原因未確定。条件・seed・split・保存先は本節通り。
新規特徴cacheの作成量とhead開始有無も未確認。次は各logs/random_<条件>.log末尾、
df -h / df -i、特徴cacheのduを確認する。既存M3ED入力・教師・target cacheは保持する。
現ランチャーは既存出力/cacheルートへの再実行を拒否するので、そのまま再起動しない。
exporterには同一checkpointの保存済み特徴を保持する処理があるが、continuous状態再構築のため
系列のforwardは先頭から必要。原因と容量を確認後、既存cacheを活かす再開手順を用意する。

後続ログで特徴保存中のtorch.save iostream error / unexpected posを受領。
/homeは空き831M・100%使用、inodeは1%使用。新規Random cacheは各条件23G、合計68G。
ディスク容量枯渇による保存失敗と判断。各条件の抽出完了率・head開始有無は未確認。
既存cacheは削除せず、次は他filesystemの空きと事前学習checkpoint群の容量を確認する。
削除・移動は未実施。ランチャーへ --resume-cache を追加：保存済み特徴の再利用とログ追記を許可、
既存head出力があれば上書きせず拒否。headの学習再開を行うオプションではない。
shell構文とresume-cache dry-runを確認。容量確保前には再実行しない。

### 再開後の全6モデル完了（2026-10-01）

ユーザーが `bash tools/run_m3ed_semantic_activity_comparison.sh --resume-cache` を実行し、
Randomのbaseline_e2/activity_only/active_z_h_soft、続いてHybridの同3条件の全complete表示を受領。
現行ランチャーでは各モデルのtrain/validation特徴抽出とh/z/concat学習が成功した後にcompleteとなるため、
計18 headの学習・validation評価完了報告として扱う。各結果JSONの実在・数値はまだ未受領。
条件は本節通りFrozen Linear+CE、seed0、50 epoch、batch8、FP16、continuous特徴、
train4/validation1、InternImage疑似ラベル11クラス。test評価ではない。
確認済み出力ルート: `/home/iASL/Arata_repo/EventState/outputs/m3ed_semantic_activity_random_hybrid_20260930`。
指標の保存先: `<ルート>/<random|hybrid>/<条件>/<h|z|concat>/seed_0/validation_metrics.json`。
次は18件のmIoU・クラス別IoU・選択epoch・評価画素数を受領し、同じfeatureでRandom/Hybridと
baseline/hard/softを比較する。checkpoint削除の実施件数と再開後の空き容量は未確認。

## 23. M3ED Semantic：Random/Hybrid × baseline/hard/soft（2026-10-01）

ユーザーから18件のvalidation JSONを受領。§22のFrozen Linear+CE、head seed0、
事前学習seed0・最終100k、50 epoch、batch8、FP16、continuous特徴。
trainはcar_urban_day_city_hall / horse / penno_big_loop / penno_small_loop、
validationはcar_urban_day_ucity_small_loop。InternImage疑似ラベル11クラス、test不使用。
全18件のrole=validation、evaluated_pixels=3,218,555,646が一致。
class_IoUの11クラス平均とmIoUが一致することもstdlibで確認した。
JSONのepochは0始まりなので下表のbest epochは+1した実epoch数。

出力: `/home/iASL/Arata_repo/EventState/outputs/m3ed_semantic_activity_random_hybrid_20260930/<sampling>/<条件>/<feature>/seed_0/validation_metrics.json`。
checkpoint・cacheのパスは§22参照。

| sampling | 条件 | feature | mIoU | Pixel accuracy | Mean class accuracy | best epoch (1始まり) |
|---|---|---|---:|---:|---:|---:|
| random | baseline_e2 | h | 0.346233425154836 | 0.7131907940919907 | 0.45464351862291985 | 50 |
| random | baseline_e2 | z | 0.35464504749873754 | 0.714333222064168 | 0.4617298878760465 | 20 |
| random | baseline_e2 | concat | 0.35220612553045777 | 0.7131635054539617 | 0.46104075521978216 | 15 |
| random | activity_only | h | 0.35843235233754467 | 0.7244152577873435 | 0.46271725022930305 | 50 |
| random | activity_only | z | 0.3623875334485287 | 0.7240797644422644 | 0.4663442039128403 | 10 |
| random | activity_only | concat | 0.3630304787322097 | 0.725604868414321 | 0.46710889840620945 | 5 |
| random | active_z_h_soft | h | 0.3529992579536549 | 0.7227853574292373 | 0.4562809751513182 | 50 |
| random | active_z_h_soft | z | 0.3597273822907423 | 0.7209223043521678 | 0.4672949001212505 | 20 |
| random | active_z_h_soft | concat | 0.35950239313266835 | 0.7228010809417585 | 0.46374350898190336 | 5 |
| hybrid | baseline_e2 | h | 0.34972301880105966 | 0.7145226032857597 | 0.45949114548780884 | 30 |
| hybrid | baseline_e2 | z | 0.3566048867887892 | 0.7151048722306291 | 0.46263251155021623 | 15 |
| hybrid | baseline_e2 | concat | 0.3551018601828252 | 0.715984547249925 | 0.46042584508228257 | 5 |
| hybrid | activity_only | h | 0.3594215297552264 | 0.7265497422442265 | 0.46120961265837934 | 50 |
| hybrid | activity_only | z | 0.3654400596307395 | 0.7282230673603212 | 0.4709193852879444 | 15 |
| hybrid | activity_only | concat | 0.36507168731407946 | 0.7291186749921428 | 0.46791695385609233 | 5 |
| hybrid | active_z_h_soft | h | 0.36082106313670104 | 0.7265439850033899 | 0.46371289246468805 | 50 |
| hybrid | active_z_h_soft | z | 0.36992754794408944 | 0.7299022615686663 | 0.47552601951149853 | 15 |
| hybrid | active_z_h_soft | concat | 0.36788638905939036 | 0.7301374673824732 | 0.4709178166416849 | 5 |

クラス順: background, building, fence, person, pole, road, sidewalk, vegetation, car, wall, traffic_sign。元JSON精度のclass_IoU:

- random/baseline_e2/h: `[0.5539377006830357, 0.5897763721033066, 0.05424547945109671, 0.32599924838571204, 0.12782696156369946, 0.6867215409703079, 0.2922102856582706, 0.6387768479942117, 0.45885846341138026, 0.015204766301899129, 0.06501001018027616]`
- random/baseline_e2/z: `[0.5480802787158376, 0.5859568189060569, 0.06344474653533555, 0.37472218877941055, 0.13989059837591128, 0.6841349204092796, 0.30200389580980563, 0.6382516238529438, 0.4588627793627046, 0.01778675601664331, 0.08796091572218435]`
- random/baseline_e2/concat: `[0.548146091667829, 0.5866252990052059, 0.06204123194596753, 0.36670577602502924, 0.13270949132601653, 0.6836829691668437, 0.29565365107594227, 0.6401730018827434, 0.4614285231762107, 0.010601380055184514, 0.08649996550806294]`
- random/activity_only/h: `[0.5651307935872888, 0.5921078174013648, 0.05107928821652886, 0.35299525376359464, 0.13710485894437968, 0.7003652334604398, 0.3316668549099134, 0.6428378889025528, 0.49269755647308977, 0.008529018667799494, 0.06824131138603938]`
- random/activity_only/z: `[0.5535938451219542, 0.5927476304335791, 0.05766952410569487, 0.3864373647775539, 0.13864324907853764, 0.6996482253498063, 0.32837169628708357, 0.6462731599034652, 0.4847796295182717, 0.014351296456696134, 0.08374724690117273]`
- random/activity_only/concat: `[0.5613181861891857, 0.592272658958151, 0.052806227988518625, 0.38153356624375767, 0.13686800186872647, 0.701312972348649, 0.3304061705632138, 0.6486881316420103, 0.4907384761438781, 0.017115947805572927, 0.08027492630264353]`
- random/active_z_h_soft/h: `[0.5587502882824038, 0.6002324314076458, 0.05033806480958254, 0.3377227810063309, 0.1329029600145955, 0.6846840883379565, 0.3037598587306056, 0.6529998328965232, 0.47500022227664773, 0.015332199466984976, 0.07126911026092748]`
- random/active_z_h_soft/z: `[0.5516596036495389, 0.5907753790769248, 0.06401215407238085, 0.3669787629411692, 0.1446352027184064, 0.687683495328123, 0.32081979104712033, 0.6484247042107926, 0.4739085221115424, 0.015905987877901432, 0.09219760216426535]`
- random/active_z_h_soft/concat: `[0.556782894026568, 0.5952019029774878, 0.053917308724475574, 0.3687337746077054, 0.14117630140337872, 0.685946357402928, 0.3168173955807512, 0.6518035716303907, 0.4739783296632421, 0.018695445929922515, 0.09147304251250209]`
- hybrid/baseline_e2/h: `[0.5477430358942722, 0.5863837111511526, 0.05555806729413254, 0.33052018870311584, 0.13441424968502877, 0.684322820150576, 0.2991202757649396, 0.6394673426324576, 0.46984440384104575, 0.028002994789491167, 0.07157611690544437]`
- hybrid/baseline_e2/z: `[0.54728283978749, 0.5799374510718395, 0.062038178526078784, 0.38223280376291324, 0.14422105921101736, 0.6828414946854603, 0.3088036775602149, 0.6404494641631011, 0.4610383496430148, 0.020796591292670173, 0.09301184497288124]`
- hybrid/baseline_e2/concat: `[0.5475944374445831, 0.5826887520340491, 0.055463693065063865, 0.3738684861251969, 0.1418334327403245, 0.6821029723607834, 0.30394910609617154, 0.6428921164565222, 0.4646060229657306, 0.02390454814256078, 0.08721689458009083]`
- hybrid/activity_only/h: `[0.5494887095625839, 0.5919384271889626, 0.052846023675947644, 0.3565187055795304, 0.13501260033639514, 0.7104470259261206, 0.3453403660944058, 0.6443926797229256, 0.48671256243348754, 0.01502523776680396, 0.0659144890203273]`
- hybrid/activity_only/z: `[0.5509055698721503, 0.5937216146537315, 0.05971810219453367, 0.3751301724049805, 0.1458486759129526, 0.7108916640851404, 0.3507425094734795, 0.6502311920540854, 0.4820039581712898, 0.01574561239738267, 0.08490158471840872]`
- hybrid/activity_only/concat: `[0.5515155680092113, 0.5920571474193055, 0.05323305011684323, 0.3774018209251854, 0.1402997211366461, 0.713799441463051, 0.35565168012431536, 0.6489771457530416, 0.48579207613725345, 0.01871024049395662, 0.07835066887606448]`
- hybrid/active_z_h_soft/h: `[0.5650033715437996, 0.5816214524030683, 0.056417931128455785, 0.35280571037346964, 0.12902480483008436, 0.7043750066268153, 0.3547243446993504, 0.6470849739041322, 0.5063422959938111, 0.00973245833431458, 0.061899344666409936]`
- hybrid/active_z_h_soft/z: `[0.5514619646550966, 0.5868956075097722, 0.06343896587948546, 0.38359465166650253, 0.14483992414160146, 0.7128104304232715, 0.37957223096114645, 0.6493021467391482, 0.491040350132392, 0.013985741605623134, 0.09226101367094396]`
- hybrid/active_z_h_soft/concat: `[0.5583790941905197, 0.5840368573032295, 0.056721471623028735, 0.37981579533576654, 0.13975196021895578, 0.7093309272032544, 0.372072123077503, 0.6516862066612522, 0.4984322934056045, 0.015865694838222335, 0.08065785579595702]`

解釈（単一pretrain/head seed・単一validation系列）:

- Hybridは対応するRandomを9比較すべてで上回った。h/z/concatの改善幅は
  baseline +0.34896/+0.19598/+0.28957、hard +0.09892/+0.30525/+0.20412、
  soft +0.78218/+1.02002/+0.83840 point。因子間の独立反復ではなく有意差未検証。
- 全18件の最高はHybrid soft z=36.99275%。同じHybrid baseline zに対し+1.33227 point、
  Hybrid hard zに対し+0.44875 point。Randomではhardが各featureでsoftを上回るが、Hybridでは逆転。
- hは全6モデルでz未満。concatがzを上回るのはRandom hardのみ（+0.06429 point）。
  共有encoderへの学習効果の可能性はあるが、hからの追加情報・長期記憶効果は未証明。
- Hybrid soft zのbaseline比はsidewalk +7.07686、road +2.99689、car +3.00020 pointが大きい。
  wallとtraffic_signは低下。全体改善から低activity改善を推定しない。
- hの6条件中5条件はbest epoch50、concatは6条件中5条件で最初の検証epoch5。
  headごとに学習曲線が異なる可能性があり、終点の改善継続や過学習はmetrics.jsonlで確認する。
- 旧M3ED h-only/Hybrid/dropout/CE+Dice結果とは条件・正規化が異なり得るため直接順位付けしない。

次の提案は既存validationの低活動subset評価とcontinuous/reset対照。
同じh/headと同じ評価フレームで状態だけを変える。resetは特徴再計算が必要。
全体精度の再現性にはhead seed1/2を追加し、pretrain seed検証とは区別する。
追加評価・学習は未起動。

## 24. Hybrid蒸留対象4条件の起動失敗報告（2026-10-01）

- コマンド: `python tools/run_hybrid_target_ablation.py --stage full --skip-tests`。
- 出力: `/home/iASL/Arata_repo/EventState/outputs/hybrid_targets_full_20261001_230705`。
- GPU0 DSEC z-only、GPU1 DSEC z+h、GPU2 M3ED z-onlyの起動表示後、
  ランチャーexecute内で子プロセスの非ゼロ終了によるRuntimeErrorに到達。
  最終例外本文・子プロセスログは未受領で、失敗条件・原因・到達stepは不明。
- 起動スクリプトの既定計画: seed0、Hybrid、augmentation/dropoutなし、
  DSEC train41・validation無効、M3ED train4/validation1。
  実行時launch.json・保存configは未確認。M3ED h-onlyの起動表示は未受領。
- 1条件の失敗時にランチャーは残りの実行中プロセスを終了させる。
  成功結果や精度の報告ではない。次はlogs/*.log末尾の取得・原因確認。

追加ログによる原因確定:
- DSEC z+hはHydraの `Could not override 'dataset.activity_mask'` で設定合成に失敗。
  dsec_det_train41とh_distill_lstm_zlossには同キーがなく、通常overrideが拒否された。
- DSEC z-onlyはtrain41のthun_00_aのcache検証、M3ED z-onlyはruntime検証開始まで確認。
  学習step・checkpoint生成は未確認。残りプロセスはランチャーの失敗時停止対象。
- 起動指定を `++dataset.activity_mask=false` に修正。既存キーの上書きと未定義キーの
  追加を両立させ、他条件と同じactivity無効を維持する。容量不足を示すログではない。
- サーバーでpreflight付きsmokeを再実行し、成功後fullを新規出力へ実行する。
  修正後のサーバー実学習は未確認。

## 25. Hybrid蒸留対象4条件のfull正常終了報告（2026-10-04受領）

- コマンド: `python tools/run_hybrid_target_ablation.py --stage full --skip-tests`。
- 出力: `/home/iASL/Arata_repo/EventState/outputs/hybrid_targets_full_20261001_231617`。
- DSEC z-only/z+h、M3ED z-only/h-onlyの全completeおよびall completeをユーザー提供ログで確認。
  GPU0=DSEC z-only、GPU1=DSEC z+h、GPU2=M3ED z-only→h-onlyの順次実行。
- ランチャー既定条件: seed0、Hybrid、全域蒸留、augmentation/dropoutなし、100k step。
  DSEC train41・validation無効、batch8/clip8、M3ED train4/validation1・batch4/clip16。
  実保存config/launch.jsonは未受領であり、条件は起動コードに基づく。
- プロセス正常終了の確認であり、最終step・checkpointロード・lossの有限性・下流精度は未確認。
  次は最終重みと容量を確認し、準備済み下流shで今回4モデルの12 headを学習・validation評価。
  下流実行報告はまだない。230705 runのHydra失敗とは別run。

追加のls/df報告（2026-10-04）:
- 全4条件の`checkpoints/step_00100000.pt`存在を確認。
  DSEC z+h=280M、DSEC z-only=265M、M3ED h-only=275M、M3ED z-only=265M（ls -lh表示）。
  ファイル名と存在の確認であり、内部step・Torchロード・lossの確認ではない。
- `/dev/sdb1` (/home): 3.5T中3.2T使用、空き91G、使用率98%。
  下流cacheのピーク必要量は未測定。現ランチャーはDSECのSemanticとDetection変換前後の
  cacheを同一モデルの全head成功まで保持するため、容量が足りるとはまだ判断しない。

追加du報告: DSEC_cache計1.2T（教師410G、events275G、Semantic特徴112G、
Detection特徴activity_20260923_h 372G）。M3ED Semantic特徴計323G、
うちactivity_random_hybrid_20260930が258G（random/hybrid各129G）、
旧hybrid_dropout/hybrid_no_dropout/random_no_dropoutが各22G。
評価済みM3ED activity特徴258Gを整理候補とするが、削除・容量回収は未確認。
DSEC Detectionの単一条件容量は未確認。入力・教師・target・結果・checkpointは保持する。

Detection内訳の追加確認: baseline_e2/activity_only/scale_event_fullは各124G、
それぞれrectified約64G＋dsec_det約61G（du丸め表示）。hのみの既存cacheを基準に、
同じ特徴次元・対象frame数なら今回z+hのDetectionは約248–250Gと概算する。
Semantic特徴・head重み等を加味し、開始時空き330G以上を運用上の目安とする
（厳密な必要量や上限ではない）。M3ED特徴258G削除後の想定空き349Gなら収まる見込みだが、
削除実績・現在dfは未受領。他ジョブによる容量増加もこの概算に含まない。

続報df: `/dev/sdb1`は3.5T中3.0T使用、空き348G、使用率90%を確認。
容量回復は確認済み。削除対象自体の一覧は未受領。
前記概算では下流12 headを開始可能な範囲。下流起動・実ピーク容量・完了は未確認。

## 26. Hybrid蒸留対象4モデルの下流評価完了（2026-10-06受領）

- 事前学習: `outputs/hybrid_targets_full_20261001_231617`。
- 出力: `/home/iASL/Arata_repo/EventState/outputs/hybrid_target_downstream_20261004`。
- 実行: `tools/run_hybrid_target_downstream.sh`、追加比較モデルのオプションなし。
  専用cache: `/home/iASL/Arata_repo/dataset/downstream_scratch/hybrid_targets_20261004`。
- DSEC z-only: Semantic/Detection各z（2 head）、DSEC z+h: 各z/h/concat（6 head）、
  M3ED z-only: Semantic z（1 head）、M3ED h-only: Semantic z/h/concat（3 head）。
  全12 head、4モデルのcomplete and cache removed、およびall completeを提供ログで確認。
- スクリプト条件: Frozen、head seed0、50 epoch、FP16。Semantic Linear+CE/batch8、
  Detection dsec-det/batch16。DSEC Semantic train6/val2、Detection train41/val6、
  M3ED train4/validation1、test不使用。実保存configは未受領。
- 完了ログはランチャー所定のbest/last checkpoint ZIP CRC、有限なvalidation指標等の検査と
  モデル単位の専用cache削除を通過したことを示す。サーバー成果物の直接検証は未実施。
- 精度JSONは未受領で、mAP/mIoU・best epoch・条件間優劣は未判定。
  次は`<model>/<task>/<feature>/seed_0/validation_metrics.json`全12件を取得する。
  既存DSEC h-onlyとM3ED z+hの9 headは今回の実行に含まれない。


## 27. Hybrid蒸留対象×下流入力の評価数値（2026-10-06）

§26の全12 validation JSONをユーザー添付から受領。
元の全桁数・AP内訳・クラスIoUを含むJSONは
[保存した評価JSON](evaluation_records/hybrid_target_downstream_20261004_metrics.json)に保存。
サーバー出力ルート: `/home/iASL/Arata_repo/EventState/outputs/hybrid_target_downstream_20261004`。
各JSON: `<model>/<task>/<feature>/seed_0/validation_metrics.json`。
事前学習seed0/Hybrid/no augmentation/no dropout、Frozen head seed0・50 epoch、
Semantic Linear+CE/batch8、Detection dsec-det/batch16、FP16（§26の起動設定）。
DSEC Semantic train6/val2、Detection train41/val6、M3ED train4/validation1。
実保存config未照合。test値と混ぜない。

Semantic全8件の11クラスIoU平均とmIoUが一致（誤差1e-12未満）。
DSEC Semanticの評価pixelsは全4件633,036,800、M3EDは全4件3,218,555,646。
Detection全4件はrole=val/protocol=dsec-det/coordinate_space=dsec_det_distorted。
値は百分率、best epochはJSONの0始まりに1を加算。DSEC JSONにepochはない。

| モデル | タスク | 下流入力 | mAPまたはmIoU (%) | best epoch |
|---|---|---|---:|---:|
| dsec_z_h | detection | concat | 37.06807168 | 未記載 |
| dsec_z_h | detection | h | 35.55525783 | 未記載 |
| dsec_z_h | detection | z | 34.57714747 | 未記載 |
| dsec_z_h | semantic | concat | 60.09713701 | 未記載 |
| dsec_z_h | semantic | h | 59.39195553 | 未記載 |
| dsec_z_h | semantic | z | 59.70888412 | 未記載 |
| dsec_z_only | detection | z | 34.97486703 | 未記載 |
| dsec_z_only | semantic | z | 59.55236888 | 未記載 |
| m3ed_h_only | semantic | concat | 36.38302655 | 15 |
| m3ed_h_only | semantic | h | 36.17935854 | 50 |
| m3ed_h_only | semantic | z | 36.09033648 | 20 |
| m3ed_z_only | semantic | z | 34.85107752 | 15 |

M3EDの全域z+h既存Hybrid baseline_e2（§23）を加えた基本表:

| 蒸留対象 | z mIoU (%) | h mIoU (%) | concat mIoU (%) |
|---|---:|---:|---:|
| z-only | 34.85108 | 対象外 | 対象外 |
| h-only | 36.09034 | 36.17936 | 36.38303 |
| z+h（既存§23） | 35.66049 | 34.97230 | 35.51019 |

既存z+hは同じtrain4/validation1、評価pixels、Hybrid、seed0、最終100k、Linear+CE、
50epoch/batch8/FP16/continuousの記録。別runの再利用であり保存configの完全照合は未実施。
DSEC h-onlyは今回未評価、既存の同val条件の指標を取得・照合するまで欠測扱い。

解釈（差はpercentage point）:
- M3ED h-onlyのzはz-onlyのz比+1.23926。hだけの蒸留でも共有encoderのzに有用な特徴が
  学習されることと整合的。単一seedなので再現性・有意差は未検証。
- 同じh-only内のh−zは+0.08902、concat−zは+0.29269。z側の改善に比べ小さく、
  長期状態保持の寄与そのものはcontinuous/reset対照などで検証が必要。
- M3ED h-onlyは既存全域z+hを同じ入力の3比較すべてで上回る。
  activity soft z=36.99275（§23）は今回h-only最高concat=36.38303を+0.60973上回り、
  同じz入力でもh-only z比+0.90242。activity soft hは今回h-only hより低い。
  全域z+h蒸留が常に最良という結論にはならない。
- DSEC Detection: z+h concat=37.06807、z-only z=34.97487との差+2.09320。
  z+hのz単独は34.57715でz-only比−0.39772。concatはz+hのh比+1.51281。
- DSEC Semantic: z+h concat=60.09714で今回最高、z-only z比+0.54477。
  z+h zはz-only z比+0.15652、同モデルhはzより低い。
- concatは入力次元とheadパラメータ数が増える。concatの利得をそのまま長期記憶の効果と呼ばない。
  dataset/taskごとに適した蒸留対象・下流入力が異なる兆候であり、普遍的優位は主張しない。

次の優先事項: DSEC既存Hybrid h-onlyのcheckpoint/設定/validation結果を照合して
両タスクのz/h/concatの不足欄を埋める。単一seedの小差を踏まえて有力条件のseed追加を検討。
activity重みablationは別軸として保留、今回数値から自動で追加学習を開始しない。

## 28. DSEC Hybrid h-only既存重みの比較条件確認（2026-10-06）

ユーザー提示のlsと.hydra/config.yamlから、
`outputs/dsec_hybrid_aug/hybrid_noaug_cache/checkpoints/step_00100000.pt`（276M）の存在を確認。
seed0、h損失cosine/MSE各1、z目的なし、mixed Random4+Stream4・等重み、batch8/clip8、
100k、FP16、gradient accumulation1、augmentation/event dropout無効、LSTM dropout0。
DSEC train41の系列リスト・GEP正規化・448x640・DINO教師/cache・384次元LSTMと
optimizer AdamW lr1e-4/weight decay0.05/encoder lr mult0.1・warmup1000は
今回の新規DSEC比較条件のローカル起動設定と一致。
保存周期は旧1000、新10000で異なる。学習コードrevision・重み内部stepの一致は未検証。
dfで空き348G・使用率90%を再確認。新規事前学習はせず同重みをFrozen評価に再利用する。
予定: `--only dsec_h_only --dsec-h-checkpoint <上記重み>`でSemantic/Detection各z/h/concat、
seed0、同じvalidation条件の6 headを実行。
出力: `outputs/hybrid_h_only_downstream_20261006`、専用cache:
`/home/iASL/Arata_repo/dataset/downstream_scratch/hybrid_h_only_20261006`。
既存4モデルの下流runと分離。実行・結果はまだ未報告。

## 29. DSEC Hybrid h-only追加6 headの評価完了（2026-10-08受領）

- ユーザー実行: `tools/run_hybrid_target_downstream.sh --only dsec_h_only`、
  事前学習重みは§28の`outputs/dsec_hybrid_aug/hybrid_noaug_cache/checkpoints/step_00100000.pt`。
- 出力: `/home/iASL/Arata_repo/EventState/outputs/hybrid_h_only_downstream_20261006`。
  専用cache: `/home/iASL/Arata_repo/dataset/downstream_scratch/hybrid_h_only_20261006`。
- DSEC Semantic/Detection各z/h/concatの学習・validation評価工程、
  `complete and cache removed: dsec_h_only`と`all complete`を提供ログで確認。
  ランチャー所定の結果検査と専用モデルcache削除を通過。成果物の直接検証は未実施。
- 設定: Frozen、head seed0、50epoch、FP16、Semantic Linear+CE/batch8/train6-val2、
  Detection dsec-det/batch16/train41-val6。事前学習seed0/Hybrid4+4/clip8/no aug/no dropout。
  testは実行しない。評価JSONの数値は未受領で、mIoU/mAP・優劣は未判定。
- 次は`dsec_h_only/<semantic|detection>/<z|h|concat>/seed_0/validation_metrics.json`
  全6件を取得して§27のDSEC両タスクの表を補完する。


## 30. DSEC h-only評価数値とHybrid基本比較表の完成（2026-10-08）

§29の6 validation JSONを受領。全桁数・クラス別指標は
[元評価JSON](evaluation_records/hybrid_h_only_downstream_20261006_metrics.json)に保存。
出力は`/home/iASL/Arata_repo/EventState/outputs/hybrid_h_only_downstream_20261006/`
`dsec_h_only/<task>/<feature>/seed_0/validation_metrics.json`。
条件は§28–29: pretrain/head seed0、Hybrid、100k、no aug/dropout、Frozen、head50epoch/FP16。
Semantic Linear+CE/batch8/train6-val2、Detection dsec-det/batch16/train41-val6。
全6件role=val、Detection座標dsec_det_distorted。Semantic全3件633,036,800 pixels、
11クラスIoU平均とmIoU一致を確認（誤差1e-12未満）。epochはJSONに含まれない。

§27と統合した比較表。単位%、各列は下流head入力、行は蒸留対象。

| task | 蒸留モデル | z | h | concat |
|---|---|---:|---:|---:|
| detection | dsec_z_only | 34.97487 | 対象外 | 対象外 |
| detection | dsec_h_only | 34.36370 | 36.08733 | 35.67439 |
| detection | dsec_z_h | 34.57715 | 35.55526 | 37.06807 |
| semantic | dsec_z_only | 59.55237 | 対象外 | 対象外 |
| semantic | dsec_h_only | 59.42277 | 60.17204 | 60.23975 |
| semantic | dsec_z_h | 59.70888 | 59.39196 | 60.09714 |

M3ED Semantic（§27、z+hのみ§23の既存Hybrid baseline_e2）:

| 蒸留対象 | z | h | concat |
|---|---:|---:|---:|
| z-only | 34.85108 | 対象外 | 対象外 |
| h-only | 36.09034 | 36.17936 | 36.38303 |
| z+h | 35.66049 | 34.97230 | 35.51019 |

解釈:
- 3タスク×7有効欄=21欄の単一seed validation値が揃った。今回18 head＋既存M3ED3件。
- DSEC Detection最高はz+h→concat=37.06807。h-onlyではh=36.08733が最高、
  z=34.36370比+1.72363 point、concat=35.67439はh比−0.41294。
- DSEC Semantic最高はh-only→concat=60.23975。z+h→concatとの差は+0.14261 pointと小さい。
  h-only内h−z=+0.74927、concat−h=+0.06771。concatの明確な優位は未確定。
- h-only→zのz-only→zに対する差はDSEC Det−0.61117、DSEC Sem−0.12960、
  M3ED Sem+1.23926 point。h蒸留がzを一律に改善するとはいえない。
- 同じh-onlyモデルではhがzを3タスクとも上回った。ただし長期記憶の因果的効果の
  証明には同じheadのcontinuous/reset対照が必要。concatには入力次元とhead容量の差がある。
- 単一seed、DSEC h-onlyは旧run再利用（§28の主要設定照合済みだがrevision一致未確認）、
  M3ED z+hも既存run再利用。testスコア39.209%と今回val36.08733%を直接比較しない。
- 次の研究候補は有力条件のseed追加、continuous/reset、Hybridでのactivity重みablation。
  基本表は完成。新規学習は未起動。

## 31. Hybrid activity重みablationのfull正常終了（2026-10-11受領）

- コマンド: `python tools/run_hybrid_target_ablation.py --suite activity-alpha --stage full --skip-tests`。
- 出力: `/home/iASL/Arata_repo/EventState/outputs/hybrid_activity_alpha_full_20261009_021017`。
- GPU0 DSEC alpha0、GPU1 DSEC alpha0.5、GPU2 DSEC alpha1→M3ED alpha1。
  全4条件のcompleteおよびall completeをユーザー提供ログで確認。
- 起動設定: seed0、Hybrid、no augmentation/dropout、100k、FP16、zはactive領域のみ、
  hはinactive1/active alphaの重み和正規化。DSEC batch8/clip8/train41/val無効、
  M3ED batch4/clip16/train4-validation1。保存config・実step・loss・checkpointは未受領。
- 次は最終`<model>/checkpoints/step_00100000.pt`4件と空き容量を確認し、
  下流`--suite activity-alpha`でDSEC18＋M3ED3の計21 headを学習・validation評価。
  予定出力`outputs/hybrid_activity_alpha_downstream_20261011`、専用cache
  `/home/iASL/Arata_repo/dataset/downstream_scratch/hybrid_activity_alpha_20261011`。
- 下流未起動・精度未判定。M3ED alpha0/0.5は§23の既存6 headを再利用予定。

## 32. Hybrid activity-alpha下流21 headの正常終了（2026-10-14受領）

- ユーザー提供コマンド: `bash tools/run_hybrid_target_downstream.sh --suite activity-alpha --pretrain-root "$PRETRAIN" --output-root outputs/hybrid_activity_alpha_downstream_20261011 --cache-root /home/iASL/Arata_repo/dataset/downstream_scratch/hybrid_activity_alpha_20261011`。
- 出力: `/home/iASL/Arata_repo/EventState/outputs/hybrid_activity_alpha_downstream_20261011`。
- dsec_alpha_0 / dsec_alpha_05 / dsec_alpha_1の各Semantic・Detection×z/h/concat=18 head、
  m3ed_alpha_1のSemantic×z/h/concat=3 head、合計21 head。
- 全4モデルで `complete and cache removed`、最後に `all complete` を確認。
  DSECはtrain/eval各工程、M3EDはvalidationを含むtrain工程が正常終了したとの報告。
- 現行runnerの設定: frozen backbone、seed0、50 epochs、FP16。
  DSEC Semanticはdevelopment train/val・linear CE・batch8、Detectionはdsec-det train/val・batch16。
  M3ED Semanticはtrain/validation・linear CE・batch8、5 epochごとvalidation。
  実行時config・ソースrevisionは未受領のため、これらは現行runnerに基づく条件。
- 事前学習は§31のHybrid/no augmentation/dropout、z activeのみ・h inactive1/active alphaの計画。
  `$PRETRAIN` 展開値は今回のログにない。予定は `outputs/hybrid_activity_alpha_full_20261009_021017`。
- 評価数値は未受領。精度向上や最適alphaはまだ判定しない。
  次は21件の `*/{semantic,detection}/{z,h,concat}/seed_0/validation_metrics.json` を収集。
  M3ED既存alpha0/0.5の6件（§23）と合わせて27欄の比較表を作る。

## 33. Hybrid activity-alpha下流21評価JSONと27欄の比較（2026-10-14）

- §32の全21件を受領。元JSONの全指標は
  `docs/evaluation_records/hybrid_activity_alpha_downstream_20261011_metrics.json` に保存。
- 出力root: `/home/iASL/Arata_repo/EventState/outputs/hybrid_activity_alpha_downstream_20261011`。
  各パスは `<model>/<semantic|detection>/<z|h|concat>/seed_0/validation_metrics.json`。
- seed0、frozen head、Hybrid、no augmentation/dropout。下流設定・事前学習の留保は§32参照。
  DSEC Semantic development val、Detection dsec-det val（distorted座標）、M3ED validation。
  DSEC Semantic evaluated_pixels=633036800、M3ED=3218555646、11クラス。
- M3ED α0/0.5は§23のHybrid activity_only/active_z_h_softを再利用。
  旧root `outputs/m3ed_semantic_activity_random_hybrid_20260930/hybrid`、seed0。
  同一runでの再学習ではなく、保存config/revisionの完全一致は未確認。
- αはhの活動領域の重み（非活動領域=1）、重み和正規化。zは全条件で活動領域のみ。
  α1は全領域z+h baselineとは異なる。数値は百分率、差はpercentage point。

DSEC Detection mAP (%)

| α | z | h | concat |
|---|---:|---:|---:|
| 0 | 35.46801 | 34.05292 | 35.43747 |
| 0.5 | 34.90223 | 35.43286 | 35.81328 |
| 1 | 36.91390 | 36.10036 | 36.29305 |

DSEC Semantic mIoU (%)

| α | z | h | concat |
|---|---:|---:|---:|
| 0 | 59.90588 | 59.24951 | 60.29435 |
| 0.5 | 59.90830 | 59.85391 | 60.32212 |
| 1 | 59.81535 | 59.57582 | 60.20561 |

M3ED Semantic mIoU (%)

| α | z | h | concat |
|---|---:|---:|---:|
| 0 | 36.54401 | 35.94215 | 36.50717 |
| 0.5 | 36.99275 | 36.08211 | 36.78864 |
| 1 | 37.14701 | 36.35754 | 36.97560 |

観察と解釈:
- 今回のα比較内ではDSEC Det α1→z=36.91390、DSEC Sem α0.5→concat=60.32212、
  M3ED Sem α1→z=37.14701が最高。
- DSEC Detはα1が同じhead入力のα0/0.5を全3入力で上回る。
  zのα1−α0=+1.44589 point。既存全領域z+h concat37.06807（§30）はなお0.15417 point高い。
- M3EDはα0→0.5→1で各入力の値が単調増加。zのα1−α0=+0.60301、
  α1−α0.5=+0.15426 point。この比較系列で従来最高soft z36.99275を更新。
- DSEC Sem concatのα0.5−α0=+0.02777 pointと小さい。
  既存h-only concat60.23975比も+0.08237 pointで、α0.5の優位は未確定。
- 非活動領域だけのh蒸留が常に有利という仮説は今回の値では支持されない。
  hの活動領域にも教師信号を与える設定がDet/M3EDで有望。
  ただし正規化分母も変わるため単純なloss強度増加ではなく監督分布の変更。
- α1では両データセットの全3タスクでzがhを上回る。DSEC Semanticではconcatがzより高い。
  これは時間状態が不要という因果証明ではなく、下流入力ごとの性能差。
- M3ED α1 best epochはz=15、h=50、concat=5（JSONの0始まりepoch=14/49/4）。
  50epoch終了時の値を一律比較したものではなく、validation選択best head。
- 単一seedであり、有意差・test性能・停止時間による因果効果は未判定。
  次の確認候補はα1/0.5のseed追加、continuous/reset対照。

## 34. 20ch encoder事前テスト通過（2026-10-14受領）

- ユーザーのGPUサーバー `/home/iASL/Arata_repo/EventState`、env環境で
  `python -m pytest -q tests/test_voxel20_encoder.py tests/test_fixed_normalization.py tests/test_models.py tests/test_transforms.py` を実行。
- 提供ログ: `15 passed in 3.58s`。同時点の `/home` は3.5T中3.0T使用、空き333G、91%。
- これは事前テストの成功であり、実DSEC入力・GPU学習・学習済み重みexport成功を示すものではない。
- 対象計画: DSEC train41、seed0、20ch、160×120→padding160×128、固定RGB教師、z蒸留。
  正規化統計生成・100step smoke・100k fullの完了報告はまだない。精度評価split/指標は今回なし。
- 次はraw train41から `DSEC_cache/voxel20_linear_train41_stats.json` を未作成なら生成し、
  `tools/run_voxel20_encoder.sh smoke <stats> 160` を実行する。

## 35. 20ch 160版 fullの63,100 step途中経過（2026-10-15）

- run: `/home/iASL/Arata_repo/EventState/outputs/voxel20_encoder_160_full_20261014_181246`。
- ユーザーがtrain.logを50記録ずつ平均した直近5区間を提供。最新63,100/計画100,000 step。
- 計画条件: seed0、DSEC train41、160×120→160×128、20ch、固定RGB教師、z/projector蒸留、identity temporal。
  run名・起動時期から既存linear版と推定、保存configは未受領。histogram版結果として扱わない。
- trainの記録step平均でありvalidationではない。各区間50記録、通常20step間隔。

| step範囲 | loss | z cosine | projected z cosine |
|---|---:|---:|---:|
| 58120–59100 | 0.21193 | 0.0618 | 0.9294 |
| 59120–60100 | 0.20916 | 0.0644 | 0.9303 |
| 60120–61100 | 0.20225 | 0.0644 | 0.9326 |
| 61120–62100 | 0.21019 | 0.0637 | 0.9299 |
| 62120–63100 | 0.20459 | 0.0587 | 0.9318 |

- 最初の区間比lossは約3.46%低下。中間に戻りがあり単調ではない。
  projector後cosineは約0.93で安定し、局所的には改善が緩やか。完全収束の判断材料は不足。
- 学習はprojector後を教師へ合わせるため、生zの教師とのcosineが低くてもencoder失敗とは断定しない。
  0.93はexportする生encoder単体の類似度ではない。kart移植時の有用性はhead学習/下流で評価する。
- 学習率・gradient/overflow・validation・学習初期の推移は未受領。
  この集計だけを根拠に早期停止せず、計画100k継続を提案。

## 36. histogram fullの事前テスト失敗と境界修正（2026-10-17）

- ユーザーが `run_voxel20_encoder.sh full <voxel20_histogram_160_train41_stats.json> 160 none` を実行。
  `test_histogram_boundaries_polarity_and_empty` でbin0が期待2に対して1、1 failed/17 passed。
  preflightで停止し、この起動では学習未開始。新run出力は未報告。
- 原因: temporal_interpolationによる時間境界分岐がGEPEventFrameへ誤挿入され、
  EventVoxelizerには旧(start,end]が残った。GEPに存在しない属性参照の回帰も判明。
- GEP/linearは(start,end]を維持、noneのみ[start,end)へ修正。
  両極性/両channel layoutの終了時刻除外とGEP/linear互換テストを追加。
- noneのrepresentation metadataへhistogram_version=2を追加し、旧統計を一致判定で拒否。
  修正前の統計は開始時刻イベントを落としている可能性があり、v2の新規JSONへ再生成が必要。
- MacではAST/bash/diff確認のみ。サーバーTorch再テスト待ち。精度結果なし。

## 37. 20ch学習完了のユーザー報告（2026-10-19）

- ユーザーから「20chの学習が終わった」と報告。kart向けsubタスクとして扱い、次の研究実験を相談。
- 対象がlinearかhistogramか、出力パス、実際の最終step、seed・splitを示す保存configは今回未受領。
  計画はDSEC train41/seed0だが、本報告だけでは実行条件を確定しない。
- 完了報告を受領した段階。最終loss、下流評価値、encoder export、kart実重み一致検証は未確認。

## 38. 状態保持/reset・活動別Semantic評価の完了（2026-10-19）

- ユーザー提供ログ: サーバーテスト `10 passed in 2.07s`。起動前/home空き328G、91%。
- 実行: `bash tools/run_semantic_state_probe.sh --output-root outputs/semantic_state_probe_20261019 --cache-root /home/iASL/Arata_repo/dataset/downstream_scratch/state_probe_20261019 --gpu 0`。
- 出力: `/home/iASL/Arata_repo/EventState/outputs/semantic_state_probe_20261019/summary.tsv`（summary.jsonも生成）。
- dsec_h_only/dsec_z_h/m3ed_h_only/m3ed_z_h × continuous/frame × z/h/concatの24評価が完了。
  既存Hybrid backboneとseed_0のbest headを固定、追加学習なし。
  DSEC development val、M3ED validation。既定低活動閾値は活動画素率0.1以下。
- 掲載コードどおりの実行なら、complete出力はsample/activity/backbone/head/class support一致とz特徴不変性検査の通過を意味する。
  所有validation cacheは各方策の評価成功後に削除する実装。サーバーファイルは直接確認していない。
- 精度数値はまだ未受領。状態保持の有効性、低活動領域の改善、既存continuous指標の再現は未判定。
  次はsummary.jsonの集計を受領し、全領域とactive/inactive、低活動フレームの差と画素supportを確認。

## 39. 状態保持/resetのSemantic数値と活動別内訳（2026-10-19）

- ユーザー提供のsummary.json集計出力（小数3桁）。元の全精度JSONは未受領。
- 出力root: `/home/iASL/Arata_repo/EventState/outputs/semantic_state_probe_20261019`。
- §38の既存Hybrid h-only/z+h、事前学習・headは既定seed0。DSEC development val、M3ED validation。
  backbone/best head固定、continuous対毎フレームh/c reset。追加学習なし。
- 下表は百分率、差は保持−resetのpercentage point。低活動フレームは活動画素率10%以下。

| モデル | 入力 | 保持/全体 | reset/全体 | Δ全体 | Δ活動 | Δ非活動 | Δ低活動frame |
|---|---|---:|---:|---:|---:|---:|---:|
| dsec_h_only | z | 59.423 | 59.423 | 0.000 | 0.000 | 0.000 | N/A |
| dsec_h_only | h | 60.172 | 56.340 | 3.832 | 3.733 | 6.176 | N/A |
| dsec_h_only | concat | 60.240 | 59.326 | 0.913 | 0.974 | 1.146 | N/A |
| dsec_z_h | z | 59.709 | 59.709 | 0.000 | 0.000 | 0.000 | N/A |
| dsec_z_h | h | 59.392 | 55.027 | 4.365 | 4.210 | 6.128 | N/A |
| dsec_z_h | concat | 60.097 | 59.550 | 0.547 | 0.570 | 0.695 | N/A |
| m3ed_h_only | z | 36.090 | 36.090 | 0.000 | 0.000 | 0.000 | 0.000 |
| m3ed_h_only | h | 36.179 | 33.288 | 2.891 | 4.758 | 2.214 | 1.141 |
| m3ed_h_only | concat | 36.383 | 35.516 | 0.867 | 1.728 | 0.520 | 0.134 |
| m3ed_z_h | z | 35.660 | 35.660 | 0.000 | 0.000 | 0.000 | 0.000 |
| m3ed_z_h | h | 34.972 | 33.702 | 1.270 | 2.650 | 0.817 | 0.034 |
| m3ed_z_h | concat | 35.510 | 35.674 | -0.164 | 0.225 | -0.300 | -0.664 |

差は元精度から算出された表示値を保存。丸め済みの保持/resetを引き直さない。

| データセット（両モデル共通） | all画素 | active画素 | inactive画素 | low_activity_frames画素 |
|---|---:|---:|---:|---:|
| DSEC | 633,036,800 | 425,897,472 | 207,139,328 | 0 |
| M3ED | 3,218,555,646 | 1,297,051,840 | 1,921,503,806 | 1,378,563,144 |

観察・解釈:
- z差0、continuous全体は§30の既存値と表示精度で一致。再評価の整合性を支持。
- h入力は全4モデルで保持が有利（+1.270〜+4.365 point）。学習済みhの履歴依存を支持。
- DSEC h入力では非活動の差約+6.1が活動の+3.7〜4.2より大きい。
- M3ED h入力では活動の差が非活動より大きい。低活動frameもh-only +1.141、z+h +0.034。
  「M3ED/低活動ほど保持効果が大きい」という一般化は支持されない。
- M3ED z+h concatは全体-0.164、非活動-0.300、低活動frame-0.664。保持が一律有利ではない。
- DSEC低活動frame N/Aは対象画素0であり、効果0ではない。
- 今回は全領域蒸留モデル。activity αの損失の優位性を直接評価したものではない。
- 単一seed・固定headへのreset介入。状態なしで再学習したモデルとの差や統計的有意差とは区別。
  領域別クラス構成の影響があるため、次候補は保存済みJSONのclass support/IoU確認とα1への同じ評価。

## 40. M3ED α1 continuous活動別評価の完了（2026-10-19）

- ユーザー提供ログで `m3ed_alpha_1 continuous` のcache/z/h/concatと最後のcompleteを確認。
- コマンド: `run_semantic_state_probe.sh --models-json tools/manifests/m3ed_alpha1_state_probe.json --policies continuous --output-root outputs/m3ed_alpha1_activity_probe_20261019 --cache-root /home/iASL/Arata_repo/dataset/downstream_scratch/m3ed_alpha1_probe_20261019 --gpu 0`。
- 出力: `/home/iASL/Arata_repo/EventState/outputs/m3ed_alpha1_activity_probe_20261019/summary.tsv`。
- 既定manifest: Hybrid α1（z activeのみ/h全域）、seed0 backboneと各seed0 best head固定、M3ED validation。
  新しい学習なし、状態保持のみ3head評価。活動閾値は既定10%、全領域baselineは§39の既存continuous結果を再利用。
- 今回は実行完了のみ。数値およびbaselineとの母集団一致検査結果は未受領。
  次はcompare_semantic_activity_probes.pyで比較し、全体z37.147%の再現と領域別の差を確認。

## 41. M3ED α1対全領域蒸留の活動別Semantic比較（2026-10-19）

- ユーザー提供のcompare_semantic_activity_probes.py出力（小数3桁）。全精度JSONは未受領。
- baseline: `/home/iASL/Arata_repo/EventState/outputs/semantic_state_probe_20261019/m3ed_z_h/continuous`。
- candidate: `/home/iASL/Arata_repo/EventState/outputs/m3ed_alpha1_activity_probe_20261019/m3ed_alpha_1/continuous`。
- 比較JSON: candidate出力rootの`vs_full_region.json`。
- M3ED validation、Hybrid、既定seed0、各backbone専用のseed0 best frozen head、両者continuous。
  baseline=z/hとも全領域、α1=z activeのみ/h全領域。低活動frameは活動画素率10%以下。
- 比較ツールが完了しており、掲載コードではsamples/masks/threshold/class support等の一致検査通過。
  別モデル・別headの比較であり重みは同一でない。完全な保存config/revision照合は未実施。

| 入力 | 群 | baseline | α1 | 差point | 評価画素数 |
|---|---|---:|---:|---:|---:|
| z | all | 35.660 | 37.146 | 1.486 | 3,218,555,646 |
| z | active | 46.262 | 46.487 | 0.225 | 1,297,051,840 |
| z | inactive | 26.492 | 28.436 | 1.944 | 1,921,503,806 |
| z | low_activity_frames | 21.900 | 24.256 | 2.356 | 1,378,563,144 |
| z | other_frames | 47.016 | 47.686 | 0.670 | 1,839,992,502 |
| h | all | 34.972 | 36.358 | 1.386 | 3,218,555,646 |
| h | active | 45.391 | 45.403 | 0.013 | 1,297,051,840 |
| h | inactive | 26.408 | 28.133 | 1.724 | 1,921,503,806 |
| h | low_activity_frames | 21.303 | 23.545 | 2.242 | 1,378,563,144 |
| h | other_frames | 46.474 | 47.036 | 0.562 | 1,839,992,502 |
| concat | all | 35.510 | 36.976 | 1.466 | 3,218,555,646 |
| concat | active | 46.082 | 46.263 | 0.181 | 1,297,051,840 |
| concat | inactive | 26.486 | 28.354 | 1.868 | 1,921,503,806 |
| concat | low_activity_frames | 21.763 | 23.953 | 2.190 | 1,378,563,144 |
| concat | other_frames | 46.896 | 47.664 | 0.768 | 1,839,992,502 |

- 全3入力で非活動/低活動frameの改善幅が活動/その他frameより大きい。
  非活動でのz直接蒸留を除く設定が低活動条件の表現を改善する、という解釈と整合する。
  ただし不適切な教師信号の除去が原因とは未証明。h損失からencoderへは勾配が流れる。
- zでも改善するため、今回の差を推論時の状態保持効果だけに帰属できない。
  α0の相補的蒸留が有効という証拠でもない（α1ではhは全領域）。
- 新規z全体37.146は旧37.14701（§33）と約0.001point差。旧値を上書きせず別評価値として保持。
  抽出のframe/clip単位等の実行差は候補だが、差の原因は未検証。
- mIoUは領域別指標の画素加重平均ではない。全体改善を各領域へ加算分解しない。
- 単一seed・validation。次候補はclass IoU/supportの確認、保存configの整合確認、
  baseline/α1のpretrain seed追加、およびDSECへの同一比較。まだ追加実行は未承認。

## 42. DSEC GEP固定20ms事前学習2条件の完了（2026-10-21受領）

- ユーザーが `python tools/run_dsec_gep20_pretrain.py --stage full --gpus 0,1` を実行。
- サーバー事前テスト: `2 passed in 2.01s`。GPU0 baseline、GPU1 alpha1ともcomplete/all complete。
- 出力: `/home/iASL/Arata_repo/EventState/outputs/dsec_gep20_full_20261019_235316`。
- ランチャー既定条件: DSEC train41、seed0、Hybrid4+4/batch8/clip8、100k step、augmentation/dropoutなし。
  RGB直前固定20,000µsのGEP、既存正規化係数とRGB教師cacheを使用。
  baseline=z/h全領域、alpha1=z activeのみ/h全領域。2GPU独立job、DDPではない。
- 正常終了報告を受領。保存config・最終checkpoint存在/ロード・最終lossは未受領。
  validation無効の事前学習であり、下流精度・20msの優劣は未判定。
- 下流用20ms抽出経路は未実装。既存約50ms event cacheを用いるexporterは固定窓checkpointを拒否する。
  次は最終重み確認と20ms下流抽出対応、固定backboneのhead学習/validation評価へ進む。

- 追加確認（2026-10-21）: ユーザーの`ls -lh`でbaseline/alpha1双方の
  `checkpoints/step_00100000.pt`が存在、各280M、更新表示10月21日01:51。
  最終checkpointファイルの存在は確認済み。内容のロード・global_step/configの照合・最終lossは未確認。

## 43. GEP20下流baselineのDetection val特徴抽出で停止（2026-10-21）

- サーバー事前テスト12 passed/3.39s、起動前/home空き322G。
- 出力root: `/home/iASL/Arata_repo/EventState/outputs/dsec_gep20_downstream_20261021`。
  scratch: `/home/iASL/Arata_repo/dataset/downstream_scratch/dsec_gep20_20261021`。
- baselineのSemantic train/val特徴抽出、z/h/concat head学習・通常評価・活動別評価まで次stageへ進行。
  Detection train特徴抽出・warpも次stageへ進行。seed0/development val、精度値は未受領。
- `dsec_gep20_baseline: detection_cache_val`で子プロセスがexit1。
  親のCalledProcessErrorのみ受領し、根本例外はまだ不明。容量不足とは断定しない。
- 原因ログ: output rootの`dsec_gep20_baseline/detection_cache_val.log`。
  現時点dfも必要。alpha1とDetection head学習は未到達。
- 完了stageのdone markerとcacheを保存し、診断前に削除・再起動しない。
  同一コード/入力の--resumeは完了stageをskipできるが、修正が必要ならcode identityの扱いも確認する。

- 根本例外の追加受領: `RawGEPFeatureSource`で`zurich_city_16_a`のphysical split候補が空。
  `train_events/SEQ`+`train_images/SEQ`または`test_events/SEQ`+`test_images/SEQ`の揃ったディレクトリが見つからない。
  どちらか不足・別配置・リンク切れの区別は未確認。停止時空き143G、96%。今回の例外は書き込み容量エラーではない。
  元イベント、画像/timestamp、既存GEP metadataの配置確認が次。50msの集約GEPから20msを復元することはしない。

- ユーザーの配置確認で標準train/testのimages/eventsにはzurich_city_16_aなし。
  DSEC直下にはdsec_det_extraあり。download_dsec.sh/prepare_dsec.pyは追加6系列をextra/trainへ隔離する設計。
- 原因は新しいraw exporterの標準配置のみの探索。追加配置を明示sequence_rootで読む修正を実装。
  学習データの自動発見は変更せず、完了済み標準系列の入力経路・窓・変換を維持する。
  既知の修正前code hashからのみ監査付きresumeを許可。Mac stdlib9テスト・静的検証通過、サーバー再開未報告。

## 44. DSEC GEP20下流12head・活動別評価の完了（2026-10-23受領）

- ユーザーが同じgep20コマンドに--resumeを追加して再開。
  `resuming with audited DSEC-Det extra layout fix`の後、baseline detection_cache_valから続行。
- baseline Detection val抽出/warp、z/h/concat学習/評価が完了。alpha1もSemantic/Detectionの全stage完了。
- 出力: `/home/iASL/Arata_repo/EventState/outputs/dsec_gep20_downstream_20261021`。
  最後に両モデルの`complete and cache removed`と`all complete`を受領。
- 2モデル×Semantic/Detection×z/h/concat=12head、Semantic活動別6評価。
  20ms、Hybrid事前学習seed0、frozen backbone、head seed0/50epoch、Semantic development val・Detection official val。
- 掲載コードのall completeは結果検証と活動別比較の母集団一致検査の通過を意味する。
  summary.json/activity_comparison.json生成済みのログ段階。数値は未受領、精度改善は未判定。
- 次は両JSONを短く集計して受領。約50msとの全体指標比較では同じhead入力とvalidation splitを対応させる。
  活動maskは窓によって変わるので、活動別はまず20ms内baseline対alpha1で比較する。


## 45. DSEC GEP20 Semantic活動別の数値（2026-10-23受領）

- 出典: ユーザー提供のSemantic活動別集計（小数3桁）。下表は提供値を保持し、丸めた値から差を再計算しない。
- 出力: `/home/iASL/Arata_repo/EventState/outputs/dsec_gep20_downstream_20261021` の `activity_comparison.json`。
- 条件: §44の固定20ms GEP、Hybrid事前学習seed0、augmentation/dropoutなし、frozen backbone、Linear CE head seed0/50epoch、DSEC Semantic development val。
  baseline=z/h全領域、alpha1=z activeのみ/h全領域。状態保持、低活動frame閾値は活動画素率10%以下。
- 単位はmIoU(%)、差はalpha1−baselineのポイント。

| 入力 | 群 | baseline | alpha1 | 差point | 評価画素数 |
|---|---|---:|---:|---:|---:|
| z | all | 60.181 | 60.249 | +0.068 | 633,036,800 |
| z | active | 57.775 | 57.890 | +0.115 | 378,540,800 |
| z | inactive | 54.462 | 54.291 | -0.171 | 254,496,000 |
| z | low_activity_frames | N/A | N/A | N/A | 0 |
| z | other_frames | 60.181 | 60.249 | +0.068 | 633,036,800 |
| h | all | 60.266 | 60.299 | +0.033 | 633,036,800 |
| h | active | 57.826 | 57.876 | +0.050 | 378,540,800 |
| h | inactive | 55.079 | 55.055 | -0.024 | 254,496,000 |
| h | low_activity_frames | N/A | N/A | N/A | 0 |
| h | other_frames | 60.266 | 60.299 | +0.033 | 633,036,800 |
| concat | all | 60.670 | 60.753 | +0.083 | 633,036,800 |
| concat | active | 58.307 | 58.428 | +0.121 | 378,540,800 |
| concat | inactive | 55.223 | 55.133 | -0.089 | 254,496,000 |
| concat | low_activity_frames | N/A | N/A | N/A | 0 |
| concat | other_frames | 60.670 | 60.753 | +0.083 | 633,036,800 |

解釈と限界:
- 全体/活動領域は小幅改善、非活動領域は小幅低下。単一seedでは明確なalpha1の優位性を確認できない。
  M3EDで観測した非活動・低活動frameの改善をDSEC20msへ一般化しない。
- 非活動領域は存在するが、活動画素率10%以下のframeは0件。低活動frameへの効果は評価不能。
- 約50msの全体値（§30 baseline、§33 alpha1）と対比すると、concatはbaseline 60.09714→60.670（約+0.573point）、
  alpha1 60.20561→60.753（約+0.547point）。両条件で20msの値が高い観察。
  別学習run・単一seedであり、保存configの全面照合や再現seedなしに窓短縮の因果効果とは断定しない。
  活動maskの母集団は窓間で異なるため、活動別指標を同一画素集合の比較とは扱わない。
- Detection数値はまだ未受領。次はDetectionのbaseline/alpha1を入力別に確認する。

## 46. 物体のイベント減少後の保持に関する問題提起（2026-10-26）

- 主目的をユーザーが明確化: RVTのように、過去に観測した物体のイベント発生が弱まった／途絶えた後も、
  蒸留表現とLSTMがその物体の認識を保持できるかを検証したい。
- ユーザーの印象・仮説: RGB教師により輪郭から空や道路を補完できるようになった一方、
  イベントが弱まった車が道と推論され、道路輪郭の内部として補完されている可能性がある。
  対象run、系列/時刻、入力特徴z/h/concat、seed、split、出力パス、動画は未受領。
  新しい定量結果ではなく、保持失敗や原因を確認済みとして扱わない。
- 既存§39のcontinuous/reset差はモデルの履歴依存の証拠であり、特定の車が活動→非活動へ
  移行した後も認識を保持する証拠ではない。§41のz単独改善も状態保持だけでは説明できない。
- コード確認: 現行ActivityEvaluatorは現在のactive/inactive等を集計し、物体の同一性、
  過去の観測有無、イベント減少からの経過時間は集計しない。
  PatchwiseLSTMは画像上のパッチ位置ごとの状態を更新し、明示的な物体追跡・状態warpはない。
  これだけで保持失敗の原因とは断定しない。RVTもplain LSTMを採用しており、
  patch-wiseであることだけをRVTとの差や失敗原因としない。
- 診断候補（未実装・未実行）: 可視の同一車両がイベント活動から低活動へ移行する区間を選び、
  RGB/ラベル、イベント、z/h別の予測、車/道確率、同一headのcontinuous/resetを時系列で比較。
  車領域のrecall、車→道誤分類率、低活動開始からの経過時間を確認する。
  画像内移動・遮蔽・画面外退出を分け、正しい物体保持と古い物体の残像を区別する。
  現在inactiveかつ過去activeの抽出には、固定画像座標と同一物体の履歴を混同しない。
- 参照一次情報: [RVT原論文 Fig.4(d), §5](https://arxiv.org/html/2212.05598v3)。
  イベント不在時の部分的な検出保持を示す一方、記憶減衰と検出性能低下も明記する。
  RVTは物体検出の教師あり学習であり、RGB特徴蒸留による保持を直接検証した論文ではない。

## 47. Depth probeサーバーpreflightの失敗と修正（2026-10-27受領）

- ユーザー提供ログ: `/home/iASL/Arata_repo/EventState`、`source env/bin/activate`後、
  `python -m pytest -q tests/test_dense_protocol_stdlib.py tests/test_dense_probe.py tests/test_training_runtime.py`。
  結果は **6 failed, 47 passed in 13.22s**。サーバーPythonはtraceback上3.12。
- 実データの事前学習・下流学習の結果ではなく、単体/合成CPUテスト。
  実験run名・実データseed/split・checkpoint出力は今回なし。
  合成テストの一時出力は `/tmp/pytest-of-iASL/pytest-0/test_synthetic_frozen_probe_tr0/`。
- 5件（factory guardとDSEC/M3ED×baseline/alpha1のlauncher検査）は同じ根本例外:
  `OmegaConf.to_container(config, resolve=True)` が設定全体を解決し、
  `output.directory`の`${hydra:runtime.output_dir}`で `HydraConfig was not set`。
  compose APIで作る設定はHydra実行コンテキストを初期化しないため、
  リーク検査と無関係な出力設定まで解決した追加実装が原因。
- 修正: 監査に必要なdataset系列・正規化・validation/resume・過去学習履歴だけを
  `pretraining_audit_config`で選択し、その値だけをplain化する。
  train/val/testや統計のリーク検査は維持し、HydraConfigを人工的に設定して回避しない。
- 残る合成CLIテストは子のtrain_dense_probe.pyがexit1。元テストがstderrを捕捉したまま
  表示しないため、このログだけでは子プロセスの根本例外は不明。
  失敗時にstdout/stderrを含むassertを出すよう変更。
- 併せてdense runtimeの保存名`.dense-XXXX`に拡張子がない不具合を静的に確認。
  PyTorchのbasename処理は最後のdot以降を除き、この形式では空名になる。
  既存のatomic_torch_save（末尾.tmp付き・置換前fsync・失敗時一時ファイル除去）へ統一。
  合成CLIが実際にこの例外で停止したかはstderr未受領のため未確定。
  根拠: [PyTorch保存実装](https://github.com/pytorch/pytorch/blob/main/caffe2/serialize/inline_container.cc)。
- Mac確認: 新規stdlib18件＋既存split guard8件通過、AST/diff確認。
  サーバー用に保存往復/保存失敗時の旧checkpoint保持テストを追加。
  Torch/Hydraの修正後テスト・合成CLI成功はサーバー再実行待ち。
  新しい精度結果なし。修正同期後に同じpreflightを再実行し、全通過してから統計/smokeへ進む。

## 48. Depth preflight全通過の報告（2026-10-27受領）

- ユーザーから「テストは全て通りました」と報告。直前に案内したdense protocol/probeと
  training runtimeの3ファイルの再テストに対する報告として記録。
  件数・実行時間・詳細stdoutは今回未受領のため推定で補わない。
- §47の修正後preflightの通過報告。実データの統計生成・事前学習・下流精度の完了ではない。
  実験seed/split/重み出力を示す新しい学習ログはまだない。
- 次に提示する手順: 既存RGB間隔GEP cacheでDSEC F3 train37/M3ED F3 train3だけの統計を生成し、
  各データセットのbaseline/alpha1をseed0・100step・固定RGB教師cacheでsmoke。
  既存重みからの継続なし。train以外の系列は統計/勾配更新に使わない。
- 予定統計: `/home/iASL/Arata_repo/dataset/DSEC_cache/dsec_f3_gep_stats.json`、
  `/home/iASL/Arata_repo/dataset/m3ed_cache/m3ed_f3_gep_stats.json`。
  予定出力: `/home/iASL/Arata_repo/EventState/outputs/dense_f3_smoke_<日時>/`
  の `dsec_baseline/dsec_alpha1/m3ed_baseline/m3ed_alpha1`。
  実際の生成/起動/完了は未確認。DSEC固定20ms条件の統計とは区別する。

## 49. Depth用統計生成・4条件smoke通過の報告（2026-10-27受領）

- ユーザーから「統計生成と4条件のsmokeは全て通りました」と報告。
  直前案内のDSEC/M3ED × baseline/alpha1、seed0、100step、RGB間隔GEPとして記録。
  DSEC F3 train37/M3ED F3 train3のみから統計生成、validation無効の新規事前学習。
- 統計の案内先は§48の2 JSON。smoke出力の案内先は
  `/home/iASL/Arata_repo/EventState/outputs/dense_f3_smoke_<日時>/{dsec,m3ed}_{baseline,alpha1}`。
  実際の日時・保存config・checkpoint一覧・lossログは未受領。成功はユーザー報告に基づく。
- 次の予定は同一統計/seedで4条件各100k stepを新規学習（smokeから継続しない）。
  出力例: `/home/iASL/Arata_repo/EventState/outputs/dense_f3_full_<日時>/pretrain/`。
  公開F3 train/valのDepthにz/h/concatの12 head（50epoch/seed0）を学習し、
  同一headでcontinuous/frame resetの24評価、低イベント率train p10以下の集計とモデル差分を出す。
  head/結果は同rootのheads/およびcomparison/。本学習・Depth精度結果はまだない。

## 50. Depth targets段階のDSECパス不在（2026-10-27受領）

- sig-gpu5で `run_dense_f3_pipeline.sh targets "$RUN_ROOT"` がFileNotFoundError。
  DSEC F3 train最初のinterlaken_00_cに対する
  `/home/iASL/Arata_repo/dataset/DSEC/train_disparity/interlaken_00_c/disparity/event`
  と同SEQ直下のeventの双方が探索時に存在しない。
- 確認できたのは指定パス不在のみ。ラベル未取得/別配置/未展開のどれかは未確認。
  seed適用なし（GT index段階）、split変更なし、新しい精度/本学習結果なし。
  indexは全系列走査後に書くため今回のtrain indexは未生成。M3EDへも未到達。
- RUN_ROOTの実際の日時はログ未提示。復元先はrepoのoutputs/dense_f3_latest_run.txt。
  ログ予定はRUN_ROOT/logs/dsec_targets_train.log。既存smoke/統計は保持。
- 既存download_dsec.shはdisparity非対応と静的確認。次はサーバー側で視差directory/ZIPと
  calibration配置を読取専用で確認し、正しいroot指定または公式GT取得の対応を決める。

## 51. DSEC視差ラベルの配置確認（2026-10-27受領）

- ユーザーのfind結果: dataset配下maxdepth8にdisparity/event directory、
  interlaken_00_c/event directory、名前にdisparityを含むZIPは検出されず。
  探索範囲外や別名ファイルの不存在まで証明したものではない。
- calibrationは `/home/iASL/Arata_repo/dataset/DSEC/train_calibration/interlaken_00_c/calibration/cam_to_cam.yaml`
  の存在を確認。RUN_ROOTは `/home/iASL/Arata_repo/EventState/outputs/dense_f3_full_20261027_172342`。
- 次に公式train_disparity.zip（公式ページ表記12GB）の追加取得・CRC確認・非上書き展開を案内。
  URLは既存downloaderの公式train_coarse命名規則から構成。公式ページ検索索引では配布名確認済み、
  この環境のHTTP直読はtimeout、配布URL到達/サーバー取得/展開は未確認。
  splitを変えず、DSECのみtargetsを再実行。M3ED正解は引き続き未確認。
  GT準備段階でseed非適用、新しい学習/精度結果なし。統計/smoke/calibrationは保持。

## 52. M3ED Depth train index成功、val準備未完了（2026-10-27受領）

- `DATASETS=m3ed ... targets` のstdoutで `m3ed_f3 train: 16425 target timestamps; public labels=True`。
  公開F3 train3、seed適用なしのGT index作成。出力は
  `/home/iASL/Arata_repo/EventState/outputs/dense_f3_full_20261027_172342/targets/m3ed_train.json`。
- 続くvalで `/home/iASL/Arata_repo/dataset/m3ed_cache/m3ed_downstream/car_urban_day_rittenhouse`
  の_SUCCESSがなく `M3ED target preparation incomplete`。不存在/部分生成のどちらかは未確認。
  val indexは未生成。もう一方のvalであるucity_small_loopの検査へも未到達。
- 作成済みtrain indexと元targetsは保持。次は2valの公式data/depth HDF5・prepared eventを確認し、
  新しいval専用rootへdepthを準備、val indexのみ作る。train indexを再生成しない。
  DSEC追加取得/index成功は今回のログからは確認できない。本学習/新しい精度結果なし。

## 53. 別サーバーのM3ED rawとtargets一覧受領（2026-10-27）

- ユーザー提示raw treeにはF3 train3/val2すべてのdata.h5/depth_gt.h5が存在。
  raw絶対パス/ホストは未提示、ファイル名一覧の確認でありHDF5内容検証ではない。
- aten-22の `~/project/research/EventState/outputs/m3ed_downstream` には
  city_hall/horse/penno_big_loop/penno_small_loop/ucity_small_loopの5系列があり、
  各metadata.json/_SUCCESS/targets.h5。rittenhouseは一覧にない。
  この形式は既存prepare_m3ed_downstream.pyの出力と一致。tasksにdepthがあるかは未確認。
- raw/全既存系列の再処理は不要。次はmetadataで既存depth/geometryを確認し、
  rittenhouseのprepared events有無に応じてDepth正解だけ、または同系列のDAGR/GEPとDepthを新規生成。
  val前処理が出す統計はtrain-only統計へ混用しない。split/seed/学習精度の変更なし。
  追加処理/転送/val index生成はまだ未実施。sig-gpu5の既存train indexは保持する。

## 54. ucity_small_loopのDepth metadata確認（2026-10-27受領）

- aten-22で既存metadataのsequence_name=car_urban_day_ucity_small_loop、
  tasks=[depth,semantics,pose]を確認。
  generation: max_depth_delta_us=50000、max_pose_delta_us=50000、max_semantics_delta_us=0、
  min_depth_m=0.1、max_depth_m=200.0。現在の正解生成既定条件と一致。
  実HDF5の有効画素/整列/geometryをこの出力だけで検証したものではない。
- `find outputs -type f -path '*/car_urban_day_rittenhouse/metadata.json'` は該当なし。
  outputs外の前処理済みデータ有無は未確定。
- 次はrawのあるサーバーでrittenhouseだけ新規出力rootへ既存DAGR/GEP(percentile90)処理、
  そのタイムスタンプにDepth正解を生成。val生成統計はtrain-only統計に使わない。
  既存train index/ucity_small_loopは保持し、不足成果物のみsig-gpu5へ追加する予定。
  seed非適用の前処理段階。実行/転送/新精度は未確認。

## 55. rittenhouse追加イベント・Depth生成完了（2026-10-27受領）

- aten-22のユーザーログでcar_urban_day_rittenhouseのDAGR/GEP RGB前処理とDepth生成の完了を確認。
  raw=`/mnt/ssd-4tb/dataset/m3ed`、出力=`/media/aten-22/AT_2TB/dataset/m3ed_rittenhouse_20261027_183108`。
  events/とtargets/を分離、新規出力。F3 val系列の前処理であり学習seedは適用なし。
- イベント/RGB側progressは9752/9752、23:13、平均7.00frame/s。
  これはRGB時刻数であり、保存イベントファイル数と同一とはしない（先頭にイベント窓なし）。
  正規化集計pixel_count=2196705280、mean=[0.9198492030729801,0.8580354231309686,0.9381862200579874]、
  std=[0.21578099757288668,0.2704278996553014,0.19099386755934836]。
  この統計はval由来であり、train限定統計/本学習には使用しない。
- Depth側progress=9746/9746、01:16、127.42frame/s、tasks=[depth]、missing=[]、
  depth_frames=9746、depth_valid_pixels=134289031。
  提示コマンドはGEP percentile90、Depth最近傍許容50000us/保存範囲0.1–200m。
  最後の「追加処理完了」はevent metadataとtarget _SUCCESS確認後の出力。
- sig-gpu5への転送・F3 val index・Depth精度評価は未実施。次は追加成果物と既存ucity_small_loop
  targetsを新規rootへ転送し、既存train indexを保持してval indexだけ作る。

## 56. Mac経由転送の暫定報告（2026-10-28受領）

- ユーザーから「おそらく転送はできた。と思う」と報告。転送完了/整合性は未検証。
  中継予定Macパスは~/Downloads/m3ed_f3_transfer_20261027_183108、sig-gpu5転送予定先は
  `/home/iASL/Arata_repo/dataset/m3ed_cache/f3_val_addition_20261027_183108`。
  対象はrittenhouse events/targetsと既存ucity_small_loop targets。val統計は除外する手順。
- 次はchecksum dry-run照合、サーバー配置確認、M3ED val indexのみ作成。
  splitはF3 val2のまま、前処理/転送はseed非適用。本学習/val index/新精度の成功ログは未受領。

## 57. M3ED F3 val index成功（2026-10-28受領）

- ユーザーからsig-gpu5実行結果 `m3ed_f3 val: 26611 target timestamps; public labels=True` を受領。
  公開F3 val2（rittenhouse/ucity_small_loop）、seed非適用のGT index作成。
  出力 `/home/iASL/Arata_repo/EventState/outputs/dense_f3_full_20261027_172342/targets/m3ed_val.json`。
- target-rootは `/home/iASL/Arata_repo/dataset/m3ed_cache/f3_val_addition_20261027_183108/targets`。
  提示コマンドは追加成果物のmetadata/_SUCCESS/targets.h5存在を確認し、
  half_dagr/rittenhouseが同追加rootのevents/rittenhouseを参照するリンクを作成/確認後にindex化。
  HDF5の時刻・有効frameを読出し、SHA256記録まで成功。Macとの差分確認出力は未受領。
- 既存train index16425時刻を保持。次はDSEC含む4 indexの存在確認→4条件各100k/seed0の
  新規事前学習。本学習・Depth精度結果は未確認。DSEC index成功も現時点では未受領。

## 58. F3 clean事前学習4条件完了（2026-10-31受領）

- ユーザーから4条件終了と `Completed stage=pretrain` を受領。
  run_root=`/home/iASL/Arata_repo/EventState/outputs/dense_f3_full_20261027_172342`。
- runner既定4条件: pretrain/dsec_baseline、dsec_alpha1、m3ed_baseline、m3ed_alpha1。
  baselineはz/h全領域蒸留、alpha1はz activeのみ・h全領域蒸留。全条件同じLSTM構成。
  固定RGB DINOv3教師、RGB間隔GEP、Hybrid sampling、augmentation/dropoutなし、seed0/各100k。
  DSEC F3 train37、M3ED F3 train3だけで勾配更新・正規化統計生成。事前学習validation無効。
- runnerは各subprocess成功後に `checkpoints/step_00100000.pt` の非空を確認し、
  全指定job後にCompletedを出す。ユーザーの4条件完了報告と合わせ本学習完了として記録。
  保存config・loss・optimizer skip・実重みロードの個別ログは未受領。
- 次は同RUN_ROOTでDepth frozen z/h/concatの12head（50epoch/seed0/val MAE選択）と
  同一headによるcontinuous/frame resetの24評価、低イベント時間帯集計。
  新しいDepth精度や物体保持の成功を示す結果はまだない。


## 59. Depth下流実行中と次の評価順序（2026-11-02受領）

- ユーザーから「depth評価中、学習終了後にスコア取得」との進捗報告。
  文脈上の対象は§58のF3 clean4条件、run rootはoutputs/dense_f3_full_20261027_172342。
  実行コマンド・stage別ログ・新スコアは今回未受領。完了として扱わない。
- 予定順序: Depth通常評価→自然な低イベント区間でのcontinuous z/h比較→V-JEPA 2.1教師の実装検討。
- ユーザーはtest評価を希望。ただし現F3公開分割でローカル採点するのはDSEC4val/M3ED2val。
  valをtestと呼び替えない。公式hidden-testの採点/提出は別手順で未実施。
- V-JEPA 2.1は実装可能性の調査依頼。新しい教師の実装・学習・ダウンロードは未実施。

## 60. Depth状態差と次headの途中ログ受領（2026-11-02）

- ユーザー提示: state比較、baseline=frame、candidate=continuous。続くhead学習は47/50 epoch、loss=0.077644（epoch1=0.165832）。全体完了ではない。
- dataset/condition/feature、seed、split、評価出力パスは提示断片にないため未確定。文脈上の候補runは `outputs/dense_f3_full_20261027_172342`、既定はF3公開val・seed0だが、この断片の条件として確定しない。
- continuous−frame差（MAE / RMSE / AbsRel / delta1）:

| group | ΔMAE | ΔRMSE | ΔAbsRel | Δdelta1 |
| --- | ---: | ---: | ---: | ---: |
| all | -0.4589771264 | -0.3874998435 | -0.0352168858 | 0.0631817359 |
| low_activity_frames | -0.3859148705 | -0.3914369042 | -0.0281646471 | 0.0421096865 |
| other_frames | -0.4654620693 | -0.3873837153 | -0.0358428364 | 0.0650520729 |
| low_0_100ms | -0.1459430284 | -0.0754924991 | -0.0168757873 | 0.0093792881 |
| low_100_500ms | -0.3254569483 | -0.3506869466 | -0.0226101017 | 0.0350470851 |
| low_500ms_plus | -0.4914464304 | -0.5054481640 | -0.0354709265 | 0.0554809534 |

- この差は直前headの評価。後続epochログのhead名/通算番号は断片だけでは特定不可。ログファイル名で確認する。reset補助診断であり独立LSTMなし対照ではない。

追加確認（同日）: ユーザー提示の絶対パスlogs一覧で最新が`dsec_alpha1_concat_train.log`、
直前が`dsec_alpha1_h_state_delta.log`と確認。既定順では現在6/12本目のDSEC alpha1 concat。
§60の直前差分はログ順と会話の対応からDSEC alpha1 hに対応する。
run root=`/home/iASL/Arata_repo/EventState/outputs/dense_f3_full_20261027_172342`、
対応評価出力はrunner規約で`heads/dsec_alpha1/h/state_delta.json`（実ファイル内容との照合は未実施）。
seed0/F3公開valはrunner既定であり保存configは未受領。concatは提示epoch47以降の完了未確認。

## 61. F3 Depth並列実行がキャッシュ書込みで停止（2026-11-02）

- ユーザーから容量不足による停止報告。M3ED baseline/alpha1双方のval_frame生成で
  torch.saveがbasic_ios::clear / unexpected pos 677248 vs 677136、parallel runnerがGPU1 worker failedで終了。
- run root: `/home/iASL/Arata_repo/EventState/outputs/dense_f3_full_20261027_172342`。
  cache root: `/home/iASL/Arata_repo/dataset/downstream_scratch/dense_f3_full_20261027_172342`。
  不完全対象: `m3ed_baseline/val_frame`、`m3ed_alpha1/val_frame`。部分・破損ptの可能性あり。
- runner順では各条件train_continuous/val_continuous生成段階を通過したと考えられるが、
  _SUCCESS/metadataと容量の実確認は未受領。M3ED head学習完了を示すログなし。
  設計はF3公開val、head seed0/50epoch。新しい精度結果なし。
- 次はdf/duと完了marker確認。完成cache/headを保存し、容量確保後に不完全cacheの扱いを決める。
  現resumeは不完全cacheを自動継続せず停止する仕様。再実行だけでは復旧しない。

## 62. 容量一覧・DSEC全head完了marker受領（2026-11-02）

- /dev/sdb1 3.5T、使用3.3T、Avail0、100%。容量不足をdfで確認。dataset2.5T、outputs637G。
- §61と同じrunのDSEC baseline/alpha1 × z/h/concat全6headについて_SUCCESS、continuous.json、frame.json存在を確認。数値/JSON内容の照合は未実施。F3公開val/seed0はrunner既定。
- 同cache root254G: DSEC各51G（train41G、val continuous/frame各5.2G）、
  M3ED train各21G・val continuous各34G、未完val_frame baseline19G/alpha1 26G。
  cache _SUCCESS一覧は今回なし。M3ED head完了ファイルは提示一覧なし。
- 削除候補: 旧5run群の1k刻み中間checkpoint（専用pruneでdry-runし10k/final/best等を保持）。
  古いdetection_features372G、semantic_features DSEC112G/M3ED65Gは中身/再利用確認後の候補。
  feature_visualization3か所合計約191Gは可視化成果物を含み得るため一括削除しない。
- 現M3ED continuous cacheとDSEC cacheは再開runner互換性のため維持。未完val_frame計約45Gは再生成候補だが削除未実施。

追加確認: 旧5run群のprune dry-runで13モデル×90=1170ファイル、310.75GiB logical size。削除は未実施。10k/final/latest/best等を保持。満杯の/home外へ監査ログを保存する--audit-dirを追加。

2026-11-02削除実行確認: ユーザーのdfで/home空き311G、使用91%へ回復。監査ログ末尾に旧e3のstep98000/99000削除記録、outputsへの監査ログコピー成功報告。全1170件の個別照合は未実施。次は未完M3ED val_frame2件を退避して再生成、完成cache/headを再利用。再開未確認。

## 63. F3並列再開・DSEC再利用確認（2026-11-02）

- ユーザーの再開ログ: M3ED baseline/alpha1の未完val_frameを各
  val_frame_incomplete_20261102_230917へ退避（§61と同cache root）。
- GPU0=DSEC alpha1→baseline、GPU1=M3ED baseline、GPU2=M3ED alpha1を起動。
  DSEC全6headでResuming after epoch 50/50、既存評価skip、各条件のCompleted stage=depthを確認。
  50/50なので追加epoch更新はない。legacy RNG警告はこの場合精度変更を意味しない。
- M3EDはdeclared_inputs_disjoint監査出力とDINO hub cache読み込みまで確認。
  val_frame再生成完了やhead学習開始、全体[parallel] completeは未受領。新精度なし。
- run root=outputs/dense_f3_full_20261027_172342。F3公開val、seed0/50epochは既定条件。
  貼付コマンド行には--cache-root欠落らしき崩れがあるが、実行ログは正しいcache rootを表示して起動済み。

## 64. F3 Depth下流全体完了（2026-11-04受領）

- ユーザーからCompleted stage=depthと[parallel] completeを受領。
  run root=`/home/iASL/Arata_repo/EventState/outputs/dense_f3_full_20261027_172342`。
- runnerの全worker成功・最後の直列確認/モデル比較成功後のメッセージ。
  既定DSEC/M3ED × baseline/alpha1 × z/h/concatの12head（seed0/50epoch）、
  各head continuous/frameの24評価および状態差/モデル差集計が完了。F3公開valでありhidden testではない。
  個別JSON全内容・best epochの照合は次の集計で行う。
- 末尾low_500ms_plus差分断片: MAE=-0.35058658378031726、RMSE=-0.5148713458925211、
  AbsRel=-0.054428802307710245、SqRel=-1.2409772651277167、RMSElog=-0.03652469614672599、
  delta1=0.011448589649517227、delta2=0.003519712827321886、delta3=0.011851507113054383。
  比較名/modeが断片にないためモデル・状態比較の帰属は未確定。指標の結論には使わない。
- 次は全体指標とcontinuous自然低活動のreadout比較を既存結果から集計（natural-summary）。
  V-JEPAの学習完了を示すログではない。

## 65. F3 Depth continuous全体・自然低活動集計（2026-11-04受領）

- 条件: DSEC/M3ED × baseline/alpha1 × z/h/concat、frozen head、continuous評価、F3公開val。
  seed0・50epoch予算は既定設定、best epochは下表。単一seed、testではない。
- 出力: `/home/iASL/Arata_repo/EventState/outputs/dense_f3_full_20261027_172342/heads/<model>/<feature>/continuous.json`。
  比較スクリプトのサンプル/validity/backbone/cache/活動区分等の整合性検査通過ログを受領。
- 以下はユーザー提示の丸め済み値。差分は丸め前計算なので表示値同士の差と末尾が異なる場合あり。
- 解釈: h単独は全4条件の低活動MAEでzより悪い。M3ED alpha1のconcatは低活動全体でzより0.0865m、
  500ms以上で0.1021m改善する一方、全体では0.0804m悪化。広範なLSTM優位とは結論しない。
  同backboneの別々に学習したheadの読み出し比較であり、独立非再帰対照ではない。
- M3ED alpha1 concatのbest epoch1、zのbest epoch50に注意。過学習/未収束の断定はせず、
  train/val曲線・系列別support・head seed追加が次の確認候補。低活動は信号待ちラベルそのものではない。

### 全体スコア：continuous / 公開val
| model | feature | best epoch | MAE(m)↓ | RMSE(m)↓ | AbsRel↓ | δ1(%)↑ |
|---|---|---:|---:|---:|---:|---:|
| dsec_baseline | z | 20 | 2.7433 | 4.4005 | 0.1198 | 84.2218 |
| dsec_baseline | h | 9 | 2.7269 | 4.3594 | 0.1218 | 84.6704 |
| dsec_baseline | concat | 20 | 2.7144 | 4.3602 | 0.1189 | 84.5157 |
| dsec_alpha1 | z | 20 | 2.7530 | 4.4153 | 0.1213 | 84.0586 |
| dsec_alpha1 | h | 9 | 2.7282 | 4.3584 | 0.1220 | 84.7305 |
| dsec_alpha1 | concat | 20 | 2.7064 | 4.3503 | 0.1186 | 84.5895 |
| m3ed_baseline | z | 8 | 3.5282 | 6.0441 | 0.2207 | 72.4363 |
| m3ed_baseline | h | 3 | 4.0601 | 7.5771 | 0.2367 | 69.8120 |
| m3ed_baseline | concat | 8 | 3.5585 | 6.2496 | 0.2184 | 72.6438 |
| m3ed_alpha1 | z | 50 | 3.5138 | 6.1734 | 0.2142 | 72.9105 |
| m3ed_alpha1 | h | 15 | 3.9137 | 7.3149 | 0.2339 | 70.9255 |
| m3ed_alpha1 | concat | 1 | 3.5943 | 6.1721 | 0.2181 | 71.8820 |

### 損失条件の比較：alpha1 − baseline（全体）
| dataset | feature | ΔMAE(m) | ΔRMSE(m) | ΔAbsRel | Δδ1(points) |
|---|---|---:|---:|---:|---:|
| dsec | z | +0.0097 | +0.0148 | +0.0016 | -0.1632 |
| dsec | h | +0.0012 | -0.0010 | +0.0003 | +0.0601 |
| dsec | concat | -0.0080 | -0.0099 | -0.0002 | +0.0738 |
| m3ed | z | -0.0144 | +0.1294 | -0.0065 | +0.4742 |
| m3ed | h | -0.1465 | -0.2623 | -0.0027 | +1.1135 |
| m3ed | concat | +0.0358 | -0.0775 | -0.0004 | -0.7617 |

### 自然低活動・読み出し比較：dsec_baseline
全入力continuous。Δは候補 − z。MAEの負の差は改善。
| group | frames | valid pixels | z MAE(m) | h MAE(m) | concat MAE(m) | Δh−z | Δconcat−z |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 2,975 | 158,944,430 | 2.7433 | 2.7269 | 2.7144 | -0.0163 | -0.0288 |
| low_activity_frames | 207 | 12,957,660 | 2.2479 | 2.2976 | 2.2491 | +0.0497 | +0.0012 |
| other_frames | 2,768 | 145,986,770 | 2.7872 | 2.7650 | 2.7557 | -0.0222 | -0.0315 |
| low_0_100ms | 21 | 1,379,529 | 2.6086 | 2.6144 | 2.6940 | +0.0057 | +0.0853 |
| low_100_500ms | 79 | 5,366,666 | 2.4639 | 2.4871 | 2.4542 | +0.0232 | -0.0098 |
| low_500ms_plus | 107 | 6,211,465 | 1.9812 | 2.0635 | 1.9730 | +0.0824 | -0.0081 |

### 自然低活動・読み出し比較：dsec_alpha1
全入力continuous。Δは候補 − z。MAEの負の差は改善。
| group | frames | valid pixels | z MAE(m) | h MAE(m) | concat MAE(m) | Δh−z | Δconcat−z |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 2,975 | 158,944,430 | 2.7530 | 2.7282 | 2.7064 | -0.0248 | -0.0466 |
| low_activity_frames | 207 | 12,957,660 | 2.2448 | 2.3182 | 2.2416 | +0.0734 | -0.0032 |
| other_frames | 2,768 | 145,986,770 | 2.7981 | 2.7645 | 2.7477 | -0.0336 | -0.0504 |
| low_0_100ms | 21 | 1,379,529 | 2.5597 | 2.6001 | 2.6457 | +0.0404 | +0.0860 |
| low_100_500ms | 79 | 5,366,666 | 2.4790 | 2.5118 | 2.4249 | +0.0328 | -0.0542 |
| low_500ms_plus | 107 | 6,211,465 | 1.9725 | 2.0882 | 1.9935 | +0.1157 | +0.0210 |

### 自然低活動・読み出し比較：m3ed_baseline
全入力continuous。Δは候補 − z。MAEの負の差は改善。
| group | frames | valid pixels | z MAE(m) | h MAE(m) | concat MAE(m) | Δh−z | Δconcat−z |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 26,611 | 276,482,385 | 3.5282 | 4.0601 | 3.5585 | +0.5319 | +0.0303 |
| low_activity_frames | 7,365 | 35,703,253 | 4.6667 | 6.2522 | 4.9725 | +1.5856 | +0.3058 |
| other_frames | 19,246 | 240,779,132 | 3.3594 | 3.7351 | 3.3488 | +0.3757 | -0.0106 |
| low_0_100ms | 234 | 1,417,314 | 4.5177 | 5.8678 | 4.7516 | +1.3500 | +0.2339 |
| low_100_500ms | 737 | 4,148,253 | 4.4261 | 5.9762 | 4.6833 | +1.5500 | +0.2572 |
| low_500ms_plus | 6,394 | 30,137,686 | 4.7068 | 6.3083 | 5.0227 | +1.6015 | +0.3159 |

### 自然低活動・読み出し比較：m3ed_alpha1
全入力continuous。Δは候補 − z。MAEの負の差は改善。
| group | frames | valid pixels | z MAE(m) | h MAE(m) | concat MAE(m) | Δh−z | Δconcat−z |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 26,611 | 276,482,385 | 3.5138 | 3.9137 | 3.5943 | +0.3998 | +0.0804 |
| low_activity_frames | 7,365 | 35,703,253 | 4.5705 | 5.8645 | 4.4840 | +1.2940 | -0.0865 |
| other_frames | 19,246 | 240,779,132 | 3.3571 | 3.6244 | 3.4623 | +0.2673 | +0.1052 |
| low_0_100ms | 234 | 1,417,314 | 4.3540 | 5.6753 | 4.3463 | +1.3213 | -0.0077 |
| low_100_500ms | 737 | 4,148,253 | 4.4487 | 5.8362 | 4.4481 | +1.3875 | -0.0006 |
| low_500ms_plus | 6,394 | 30,137,686 | 4.5975 | 5.8773 | 4.4954 | +1.2798 | -0.1021 |

集計完了：12条件。比較対象の整合性検査も通過。

## 66. Depth学習中の報告とイベント量・速度別評価案（2026-11-10受領）

- ユーザーから「Depth学習中」と報告。学習完了ログ・精度結果は今回未受領。
  文脈は共通Stage 1重みによるDepth比較だが、現在のdataset/条件/step、実行コマンド、
  seed、評価split、実出力パスは提示されていないため、実稼働の詳細は確定しない。
- 参考となる実装は `tools/run_common_depth.py`。既定計画はDSEC/M3ED各5条件：
  E0 Encoder（z蒸留）、E1 Encoder＋LSTM（h蒸留）、E2 Encoder＋LSTM（z+h蒸留）の単GPU、
  およびE1 Encoder＋LSTM（h蒸留）の旧型/新型DDP。
  Stage 1はseed 0、DepthはF3公開valで評価する経路。既定出力は
  `outputs/stage2_common_depth_vkitti_20261110`。これらの既定値を今回の実行設定として断定しない。
- 比較順序をユーザーが再確認：Depth比較 → 最終段のPatchwise LSTMと1層3×3 ConvLSTMの比較
  → Patchwise LSTMの配置比較。後続の本学習を新たに起動した報告ではない。
- 教授から、イベント量の多寡、または車両速度で評価を分ける案が出たとユーザー報告。
  これは評価案であり、層別スコアや採用済みの閾値はまだない。
  既存Depth evaluatorは低活動/その他と低活動継続時間（100ms未満、100–500ms、500ms以上）を集計し、
  cacheにはevent_count、event_rate_hz、activity_fractionを保存する。
- 検討案：イベント量は入力窓の長さを考慮したイベント率で区分し、速度は自車の移動速度として別軸で扱う。
  イベント率別と速度別の両方を全評価で調べ、十分なsupportがあれば両者の交差集計も行う方針。
  区分はtrain由来統計または事前に決めた物理閾値で固定し、予測精度に合わせて調整しない。
  各区分のframe数・有効GT画素数・系列別supportと、条件間で共通の評価時刻集合を確認する。
  推論は元の系列順で状態を保持し、評価時の集計だけを区分する。
  速度の取得・時刻整合・欠損の扱い、新しい段階別/速度別集計の実装・実行は未確認。
- 実装確認：M3EDは `tools/prepare_m3ed_downstream.py` に、公式poseから
  `linear_velocity_mps` / `angular_velocity_radps` を `targets.h5` へ保存する経路がある。
  現在のサーバーtargetsに保存済みかは未確認。公式poseの仕様は https://m3ed.io/data_overview/folderst/ 。
  現行 `continuous.json` はframe別の誤差統計を保存しないため、新しい区分は既存JSONだけでは再集計できない。
  学習済み重みで再評価する追加が必要で、学習完了後に一時特徴cacheが消えていれば特徴抽出も必要になる。
- イベント量、車両速度、信号待ち、対象物体の局所的な非活動は異なる観測量。
  これらの層別評価だけで、特定物体の記憶保持や速度の因果効果を証明したとは扱わない。

### 同日追記：活動・速度別分析の対象を全評価に明確化

- ユーザーが「全ての評価において、イベント活動や速度に関する差別化が知りたい」と明示。
  先のDepth中心の説明を修正し、Semantic・Depth・実施するDetection/Flowと全モデル比較の共通評価方針とする。
  E0 Encoder（z蒸留）、E1 Encoder＋LSTM（h蒸留）、E2 Encoder＋LSTM（z+h蒸留）、旧新DDP、
  後続のPatchwise LSTM/ConvLSTM・配置比較にも同じ区分規則を使う。
- 各taskの全体指標と活動別・速度別指標、モデル間差分、件数・有効GT量・速度coverageを併記する。
  task内の条件間で同一時刻・GTを比較し、task間で異なるsplitやGT時刻を無理に共通化しない。
  速度が得られない場合や非公開GTで区分採点できない場合は、その制約を明記する。
- 詳細要件は `docs/downstream_protocol_summary.md` に追記。新しい層別スコア・実装完了の報告はない。

## 67. DSEC Detectionの活動分位別mAPを実装（2026-11-10）

- ユーザーがイベント活動%の意味を、イベント量の分位（下位20%・20〜40%…の5群）と明示し、
  DSECのmAPを区分評価できるよう実装を依頼。画像内の活動画素率ではない。
- 共通train35のprepared GEP RGB全frameのevents/sから20/40/60/80%境界を固定するmanifest生成と、
  Frozen/End-to-end Detection評価への接続を実装。既存head・状態継承・評価splitを維持する追加採点で、再学習ではない。
  同値境界は統合し、群内の全予測/GTからmAP/AP50/AP75・クラス別APを再計算。supportと入力来歴もJSON/CSVへ保存。
- 実行seed・対象head/checkpoint・role（val/test）・実出力は今後のサーバー実行で記録する。
  手順の例は `outputs/dsec_activity_quantiles_20261110.json`、`outputs/dsec_activity_map/E1_val.json`。
  これらは予定パスであり成果物の存在を示さない。手順は `docs/dsec_detection_activity.md`。
- Macのstdlib24件・構文・差分確認通過。PyTorch/COCOテスト3件はサーバー用として追加し、実データ採点は未実施。
  追加のmAP結果なし。現在のDepth学習中という状況と比較順序は維持する。

## 68. Semantic・Depthの共通活動5分位評価とtask優先順位（2026-11-10）

- ユーザーが現在の優先順位を明示：Semantic segmentation・Depthを最優先とし、その次に可能ならFlow。
  Detectionは以前に多数実験したが現在は低優先度。構造比較のDepth → Patchwise LSTM/ConvLSTM → 配置比較は維持。
- DSEC train35とM3ED train3からそれぞれ固定した活動5分位を、同datasetのSemantic/Depthで共有する実装を追加。
  DSECはrectified480×640、M3EDはDAGR/rectify後360×640全体のevent_count/実RGB間隔を使う。
  同値境界は統合し、val/test・予測結果から境界を選び直さない。
- Semanticは群内の混同行列からmIoU/クラスIoUを再計算し、Depthは有効GT画素の誤差和から各指標を算出する。
  全体と既存の低活動・継続時間別指標を保持し、群別support・入力来歴をJSON/CSVへ保存する。
  E0 Encoder（z蒸留）、E1 Encoder＋LSTM（h蒸留）、E2 Encoder＋LSTM（z+h蒸留）、旧新DDPと今後の構造比較で同じ区分を使う。
- 既存Semantic headのstandalone再評価と、完了済みDepth headのvalだけを再抽出・再推論する`--activity-only`を追加。
  後者は既存headの完了markerを確認し、新しい学習や公式提出を起動しない。
  対応手順は `docs/semantic_depth_activity.md`。実行seed・head・split・実出力はサーバー実行後に個別記録する。
- 予定出力例：`outputs/semantic_activity/E1_dsec_test.json`、`E1_m3ed_val.json`、
  Depth runの各head配下`activity_continuous.json`および`activity_summary.json`。実成果物の存在は未確認。
- Macのstdlib56件・構文・CLI・差分確認通過。Semantic/Depth用の依存テスト5件を追加したがサーバー未実行。
  新しい精度値やDepth学習完了の報告はまだない。
- 同日、Depth完了後の一括実行用に`tools/run_semantic_depth_activity.py`を追加。
  既存Semanticの学習時configからcache/ラベルrootを復元し、dataset別manifest生成から両task・各5条件の追加評価を直列実行する。
  予定集約先は`outputs/semantic_depth_activity_20261110/summary.json`。実際のDepth run rootは起動時に指定する。
  学習は起動せず、完了markerとlock、必要ファイルの存在を事前確認する。成功済み評価は入力・出力hash一致時に再利用。
  一括入口のstdlib7件を含め関連63件が通過。実データ・GPU採点は未実施、seed/split/head・新スコアの受領ではない。

## 69. DepthのF³式frame平均を追加（2026-11-10）

- ユーザーがresize/crop差は認識した上で、Depthの指標計算・集計がF³と異なる点を懸念。
  固定版F³の指標関数と評価loopを一次情報から照合し、再評価CLIへ追加統計を実装した。
  対象は既存Semantic/Depth一括実行のDepth部分。新しい学習結果を受領したものではない。
- `metrics`は有効画素poolの既存値を保持。`metrics_frame_mean_f3`にはframeごとの公式式指標を等重み平均して保存する。
  全体・低活動/継続時間別・活動5分位の全群を対象とし、CSVの追加列は`f3_frame_mean_`で識別する。
  RMSEは各frameの平方根を計算してから平均。F³ SqRelの分母はGT²で、既存欄のGTと異なる。
  公式9指標と追加MAE、supportを保存。既存GT mask/評価集合を維持し、有効GTゼロのframeを平均分母から除外する。
- source: `grasp-lyrl/fast-feature-fields` revision `833e2c65233f9787449ce0675ae41e3f6e9c193a`、
  `src/f3/tasks/depth/utils/utils.py::eval_depth`、SHA256 `7e66611dd25c61c85b56f5a00786ac9b9fd208def2c95c3e5257e190de5b54f3`。
  `src/f3/tasks/depth/evaluate.py`のframe別計算・frame数による平均も確認した。
  内部float64で数式を再現するため、公式float32とbit単位一致は主張しない。
- 追加統計はF³の10点以上/中心20ms内20万イベント超filterを加えず、入力/cropも変更しない。
  F³公表値との完全同条件評価ではない。学習lossやbest選択は既存pooled val MAEを維持し、再学習不要。
- 既存活動reportが旧集計だけなら、元JSON/CSVを保持して同headの`activity_continuous_frame_mean.json`/CSVへ再評価。
  一括`summary.json`はDepthの実reportパスを参照する。予定run root・seed・splitは§66/68と同じで、実サーバー設定は未受領。
- Mac関連stdlib73件・構文/差分確認通過。公式式との数値比較テストとTorch接続テストはサーバー用として追加/拡張し、未実行。
  新しい精度値・Depth学習完了の報告はない。

## 70. 共通DepthのDSEC E0が50 epochへ到達（2026-11-11受領）

- ユーザーから「終わりそう」とログを受領。原文は
  Macの`docs/evaluation_records/20261111_common_depth_dsec_E0_progress.log`へ保存した（原文logはGit非管理）。
- 実行場所は`/home/iASL/Arata_repo/EventState`、`source env/bin/activate`後、
  `git pull --ff-only && python -u tools/run_common_depth.py`。追加引数なし。
  pullは`54f6111`→`3465ccd`のfast-forward。該当commitのrunnerをローカルGit objectで照合した。
- 対象はDSECのE0 Encoder（z蒸留）、凍結common Stage 1＋VKITTI初期化4段DPT head。
  出力rootは`outputs/stage2_common_depth_vkitti_20261110`、headは`heads/dsec_E0/stages`。
  Depth head splitはF³公開37train/4val、Stage 1のtrain/統計は35系列。
  head seed=0・50epochは引数なし起動のコード既定。保存configそのものは今回未受領。
- DSEC train37系列・val4系列のfeatures completeが表示され、epoch1〜50の全表示を受領。
  training log-L1 lossはepoch1の0.118059からepoch50の0.048680へ低下。
  この値はMAE/RMSEやvalスコアではなく、epochごとの学習loss。
- `epoch 50/50`は最終epochのval評価・last/best checkpoint保存後の表示。
  その次の`_SUCCESS`書込、standalone公開val採点`continuous.json`、disparity val、
  他条件・最終`Completed: .../summary.json`はこの貼付ログには含まれない。
- 同起動ログでM3ED val target indexの26,611 timestamp・public labels=Trueと、
  公式DSEC test12系列/552枚のpreflight表示を確認した。M3ED学習やtest予測ZIP完了を意味しない。
- 既定runnerはDSEC5条件→DSEC選択条件のtest ZIP→M3ED5条件の直列処理。
  他9条件の完了状況は未受領。既存reportはskipされ得るため、残時間・全体進捗率は断定しない。
  活動5分位評価や新しいDepth精度値は今回未受領。

## 71. 共通Depth DSEC E0の公開valスコア受領（2026-11-11）

- §70と同じ起動ログの続き。ユーザーから「これってまだ続く？」と追加ログを受領。
  原文はMacの`docs/evaluation_records/20261111_common_depth_dsec_E0_metrics.log`（原文logはGit非管理）、
  採点JSON全量は同stemの`.json`へ保存した。frames/pixelsの内訳とpooled MAEの整合を確認。
- 条件はE0 Encoder（z蒸留）、DSEC、凍結common Stage 1から4段readout、VKITTI初期化DPT head。
  seed0は引数なし起動のコード既定、50epoch到達。採点対象はbest.ptだがbest epochは今回未受領。
  Stage 2 split=F³公開37train/4val、評価は公開val4、0.1<GT≤80m、全有効画素pool。
  出力は`/home/iASL/Arata_repo/EventState/outputs/stage2_common_depth_vkitti_20261110/heads/dsec_E0/stages/continuous.json`。
- 以下は受領JSONの丸め値。旧低活動/継続時間別であり、活動5分位ではない。

| 群 | frame数 | 有効GT画素数 | MAE(m)↓ | RMSE(m)↓ |
|---|---:|---:|---:|---:|
| 全体 | 2,975 | 158,944,430 | 2.546841 | 4.210218 |
| low_activity_frames | 197 | 12,335,065 | 2.189689 | 3.766512 |
| other_frames | 2,778 | 146,609,365 | 2.576890 | 4.245435 |
| low_0_100ms | 16 | 1,026,757 | 2.315356 | 3.824801 |
| low_100_500ms | 76 | 5,211,397 | 2.354620 | 3.956648 |
| low_500ms_plus | 105 | 6,096,911 | 2.027550 | 3.585656 |

- 全体の他指標：AbsRel=0.10963351243118039、通常SqRel=0.6480476521718792、
  RMSElog=0.16127174136847883、delta1=0.8704824698795673、
  delta2=0.9778200595012987、delta3=0.9951515318907369。
- 末尾はDINO hub cache読込で、エラー・次条件名・全体Completed表示はない。
  pinned commit3465ccdの呼出し順では、E0公開val採点後に`evaluate_dsec_disparity_window.py`を起動する。
  この視差val再推論へ進んだ表示と推定できる。同scriptは4系列終了まで途中printがなく、
  全RGB間隔を最終GT時刻まで再推論してから視差MAE(px)のJSONを出す。プロセス生存は直接確認していない。
- DSEC残4条件・test552枚ZIP・M3ED5条件・全体完了は未受領。既存reportがあればskipされる。
  この単一条件の結果からモデル間優劣や残時間は結論しない。活動5分位/追加frame平均指標も今回未受領。

## 72. Common Depthの3GPU並列実行へ対応（2026-11-11）

- ユーザーが3GPUサーバーでの全GPU利用を希望。`tools/run_common_depth.py --gpus 0,1,2`を追加した。
  独立した条件を各GPUに1本ずつ、最大3本実行する。Depth headのbatch/loss/seed/epoch/split/best選択は維持する。
  対象はDSEC/M3EDのE0 Encoder（z蒸留）、E1 Encoder＋LSTM（h蒸留）、E2 Encoder＋LSTM（z+h蒸留）、
  E1 Encoder＋LSTM（h蒸留）・旧型DDP／新型DDPの計10条件。DDP表記はStage 1由来で、Depth headは各単GPU。
- 予定出力rootは既存の`outputs/stage2_common_depth_vkitti_20261110`、head seedは既定0。
  DSECのF³公開37train/4val、M3EDの公開車載昼間3train/2val、DSEC val選択後の公式test ZIP生成を維持する。
  並列経路ではDSEC/M3EDを同時に進め得る。`--gpus`なしは既存のDSEC→M3ED直列順を維持する。
- 完了済みheadと正常な評価JSONを再利用。不足した評価だけ行う。学習途中のheadは保全してepoch1から再実行する。
  通常評価JSONの中断・破損は別名に保全して再評価し、入力来歴の不一致は停止する。
  scratch予約を合算し、容量不足時はGPUを待機させる。親がrun lock・最終summary・提出ZIPを管理する。
- 切替手順は`docs/common_depth_parallel.md`。旧runを元ターミナルで停止し、子処理の終了を確認した後、
  pull→`--gpus 0,1,2 --preflight`→同run rootで本実行する。preflightは無推論・無出力の計画確認。
- Mac関連stdlib91件（並列18件を含む）・構文34ファイル・CLI/差分確認通過。
  模擬workerで最大3同時・GPU環境分離・scratch予約/待機・停止時の子孫終了を検証した。
- サーバーでの切替・3GPU使用・所要時間・新しい精度値は未受領。§70/71の受領済み進捗だけを実行証拠として扱う。

## 73. 3GPU版Common Depthのサーバーpreflight成功（2026-11-11受領）

- ユーザーが`/home/iASL/Arata_repo/EventState`、既存envで、`nvidia-smi`→`git pull --ff-only`→
  `python tools/run_common_depth.py --gpus 0,1,2 --preflight`→同引数の本実行を`&&`で連結したコマンドと出力を提示。
  pullは`Already up to date.`。commit hash自体は今回の貼付には含まれない。
- 2026-11-11 01:12:45のnvidia-smiでTesla V100-PCIE-32GB×3（GPU0/1/2、各32768MiB）、
  各GPU使用率0%・使用メモリ5MiB、process欄はXorgのみ。これは本実行前の観測で、並列学習の稼働証拠ではない。
- scratchは`/home/iASL/Arata_repo/dataset/downstream_scratch`、空き1082.1GiB。
  各条件の一時予約量はDSEC残4条件99.6GiB、M3ED5条件119.2GiB、DSEC E0 Encoder（z蒸留）0.0GiB。
  preflightは`Initially feasible parallel conditions: 3/3`と`Preflight completed`を表示して正常終了。
- DSEC E0 Encoder（z蒸留）は`reuse completed reports`。現runnerの判定ではbest.pt・_SUCCESSと正常な
  continuous.json・disparity_val.jsonが揃い、不足する学習/採点がないことを確認できた。
  視差valの数値自体は今回未受領。§71のDepth全体スコアから新しい数値は追加しない。
- 残りはDSECのE1 Encoder＋LSTM（h蒸留）、E2 Encoder＋LSTM（z+h蒸留）、
  E1 Encoder＋LSTM（h蒸留）・旧型DDP／新型DDPの4条件と、M3ED全5条件。
  train/val特徴抽出→head学習→Depth採点（DSECはさらに視差val）の計画が表示された。
  seed0・splitは既存runの既定（DSEC37train/4val、M3ED3train/2val）、
  出力rootは`outputs/stage2_common_depth_vkitti_20261110`。保存configそのものは今回未受領。
- 末尾はpreflight完了までで、workerの`starting`・3GPU実稼働・epoch進捗・全体Completedは未受領。
  コマンドはそのまま本実行へ進む構成で、開始表示前にはcheckpoint hash照合とCPU decoder検証がある。
  この段階で二重起動はせず、次の起動表示または本実行中のnvidia-smiで確認する。

## 74. 3GPU並列の実進捗と速度懸念（2026-11-12受領）

- ユーザーから§73後の親ログと「3台同時にすることで学習が極端に遅くなる可能性」を受領。
  原文はMacの`docs/evaluation_records/20261112_common_depth_parallel_progress.log`へ保存（Git非管理）。
  実行場所・引数は§73と同じ。出力rootは`outputs/stage2_common_depth_vkitti_20261110`、
  workerログは同rootの`parallel_di1h5xdu/{条件名}.log`。
  seed0は起動時のコード既定、splitはDSEC37train/4val、M3ED3train/2valを維持。保存configは今回未受領。
- DSEC E0 Encoder（z蒸留）はGPU0のworkerで完了済み結果を再利用してcompleted。
  GPU1=DSEC E1 Encoder＋LSTM（h蒸留）、GPU2=DSEC E2 Encoder＋LSTM（z+h蒸留）、
  GPU0=DSEC E1 Encoder＋LSTM（h蒸留）・旧型DDPがそれぞれtrain/val特徴抽出→head学習→Depth採点へ進行した。
  head学習child正常終了後のphaseであり、3条件がhead学習を通過した実行証拠となる。
- 旧型DDP条件は視差val採点を経てcompleted。その後GPU0でDSEC E1 Encoder＋LSTM（h蒸留）・新型DDPの
  train特徴抽出を開始。末尾時点ではGPU1のE1は視差val、GPU2のE2はDepth採点。
  M3EDの起動・DSEC提出ZIP・全体Completed・各条件スコアは今回未受領。
- 親ログのcompleted重複はphase更新とworker終了の2表示。二重学習の証拠ではない。
  親はphase変更のみを表示し、epochは個別workerログへ出すため、親出力の頻度を学習速度として扱わない。
- 添付には開始前の2026-11-11 01:12:45 nvidia-smiと、時刻のないphase列しかなく、
  各条件の所要時間・1epoch時間・3並列による低速化倍率は算出できない。
  GPU間の勾配通信を伴うDepth DDPではなく、共有CPU/RAM/ストレージの競合が低速化の候補。
  コードではframe毎に特徴torch.load・GT読込/検査、同期DataLoader（num_workers既定0）、
  epoch末に全valを1frameずつ採点する。runner自身によるCPU thread上限の指定はない（実環境の設定は未確認）。
- PyTorch公式もprocess間のCPU thread過剰割当による効率悪化を説明している：
  https://docs.pytorch.org/docs/stable/notes/multiprocessing.html#cpu-in-multiprocessing 。
  今回その競合が実際に発生したことは未確認。容量1082.1GiBという§73の確認はI/O帯域の測定ではない。
  停止せず稼働中GPU利用率・free・vmstatの後続サンプル（CPU/I/O待ち・swap）で切り分ける方針。
  サーバーへの接続・計測・設定変更・再学習は実施していない。

## 75. 稼働中の資源観測受領と、ログによる時間比較を優先（2026-11-12）

- §74の続きとしてユーザーが`nvidia-smi dmon -s pucm -d 2 -c 10`、`free -h`、`vmstat 2 10`の出力を提示。
  採取時刻・実processとの対応は今回の出力に含まれず、§74末尾と同じphaseが続いているとは断定しない。
  runは既存common Depth、出力`outputs/stage2_common_depth_vkitti_20261110`、既定seed0、
  DSEC37train/4val・M3ED3train/2val。今回新たなepoch・スコア・完了条件は受領していない。
- dmonのGPU0/1/2のSM利用率は各10サンプル平均11.0%/8.9%/2.1%、範囲7–17%/7–14%/0–10%。
  framebuffer使用量は623/537/719MiB。これはVRAM容量の使用率や、1epoch当たりの速度そのものではない。
- RAMはtotal188GiB、used6.5GiB、free101GiB、buff/cache81GiB、available179GiB、swap容量0B。
  vmstatの初回（累積値）を除く9行はr49–73、us86–98%、id1–12%、wa0–1%、si/so0、b0。
  この採取範囲ではCPU使用率が高く、メモリ逼迫・swap・高いI/O待ちの兆候はない。
  当該3jobのCPU負荷か、thread競合か、他jobかはprocess情報がないため未確認。
- ユーザーは利用率より先に、logから学習速度を比較するよう指示。
  確認した旧E0のepochログはepoch番号とlossだけ、並列親ログはphaseだけで時刻なし。
  `train_dense_probe.py`が書くtrain.jsonlもepoch/loss/validationだけで、epoch所要時間を保存していない。
  したがって既存ログ本文から秒/epochや3並列の低速化倍率は直接算出できない。
- 補助案：サーバー上の既存headのconfig.json更新時刻（epoch loop直前）から_SUCCESS更新時刻（loop終了後）までを、
  train.jsonlの完了epoch数で割れば学習＋epoch毎val＋保存の概算平均時間が得られる。
  モデル初期化・特徴抽出・standalone採点は含まない。copy/touchや途中再開があればこの差分は無効になり得る。
  旧E0直列とE1/E2/旧型DDP並列の初期比較に使えるが、条件差もあるため3並列の因果比較とは区別する。
  実ファイル時刻と計算結果は未受領。コードの学習設定・実サーバーのprocessは変更していない。

## 76. 直列E0と並列3条件のhead学習時間を受領（2026-11-12）

- §75のmtime計算コマンドをユーザーがサーバーで実行し、以下の出力を提示。
  config.json→_SUCCESSの更新時刻差とtrain.jsonlの完了epochを使った、50epochのhead学習時間の概算。
  各epochのデータ読込・train・val・checkpoint保存を含み、モデル初期化・特徴抽出・後続Depth/視差採点を含まない。
  file copy/touch・途中再開があった場合は停止期間等が混入し得るが、その操作の報告はない。
- 対象はDSEC共通Stage 1＋凍結4段特徴、VKITTI初期化DPT、Stage 2 split37train/4val、50epoch。
  head seed0は既存runner既定。保存config本体は今回未受領。
  run rootは`outputs/stage2_common_depth_vkitti_20261110`、各headは`heads/dsec_{条件ID}/stages`。
  数値記録は`docs/evaluation_records/20261112_common_depth_head_timings.json`。

| 条件 | 実行方式 | 合計(分) | 平均(分/epoch) | E0比の時間 |
|---|---|---:|---:|---:|
| E0 Encoder（z蒸留） | 旧直列runner | 681.1 | 13.62 | 1.00倍 |
| E1 Encoder＋LSTM（h蒸留） | 3条件並列 | 1797.5 | 35.95 | 2.64倍 |
| E2 Encoder＋LSTM（z+h蒸留） | 3条件並列 | 1818.8 | 36.38 | 2.67倍 |
| E1 Encoder＋LSTM（h蒸留）・旧型DDP | 3条件並列 | 1782.2 | 35.64 | 2.62倍 |
| E1 Encoder＋LSTM（h蒸留）・新型DDP | 並列run | 未完了または未作成 | — | — |

- 倍率は丸め前のepoch秒数を受領していないため、表示された合計分数から算出した。
  各並列headは旧E0の約2.62–2.67倍の時間で、約11.4時間→約29.7–30.3時間。
- 同じDPT head・同じ4段feature形状・同じsplit/epoch/batchのfrozen-feature学習であり、
  Stage 1 LSTMの有無だけでhead計算量がこの倍率に増える構成ではない。
  ただし重み/特徴の条件は異なり、同一条件の1job対3jobの対照実験ではない。
  3GPU化のみに原因を確定せず、§75のCPU観測と合わせて共有CPU資源の競合を第一候補として扱う。
- 3条件の実開始時刻・特徴抽出/後続評価を含むrun全体の所要時間は未受領。
  『3条件全体で何%短縮した』という実測結論は出さない。新型DDPやM3EDの学習完了・新スコアも未受領。
  学習停止・設定変更・完了済みheadの再学習は実施していない。
- 続いてユーザーが高CPU負荷を踏まえ2GPU並列の方がよいか質問。運用変更ではなく比較候補として整理した。
  現在の3並列平均35.99分/epochを同程度のDSEC仕事量の基準とすると、2並列平均が
  `(2/3)×35.99≒24.0分/epoch`未満で定常的な合計epoch処理量は上回る。
  2GPUの実測結果ではなく、M3EDや特徴抽出・後続採点・run全体へそのまま適用する数値でもない。
  GPU数だけでなくprocess毎CPU thread数が調整対象。PyTorch公式のprocess間thread過剰割当の説明を再確認：
  https://docs.pytorch.org/docs/2.15/notes/multiprocessing.html#cpu-in-multiprocessing 。
  現runを強制中断せず、進捗の区切りで同cache/batchの短い2対3並列比較を行う案で、切替・実験は未実施。

## 77. Common Depthを一旦2並列にする方針（2026-11-12）

- ユーザーが「一旦2並列にしてみよう」と明示決定。3GPU要求から、一旦GPU0/1の2条件並列へ変更する方針。
  既存CLIの`--gpus 0,1`で対応でき、ソース変更・依存更新は不要。
  CPU thread数・batch/loss/seed/epoch/splitは現状維持し、今回は並列数だけを変更する。
- 元terminalで3GPU runnerをCtrl+Cで停止し、promptと子処理終了を確認後、
  `python tools/run_common_depth.py --gpus 0,1 --preflight`→同引数の本実行を行うサーバー手順を提示。
  出力は既存`outputs/stage2_common_depth_vkitti_20261110`、headは同rootの`heads/{dataset}_{条件ID}/stages`を維持する。
  seed0は既存runner既定、splitはDSEC37train/4val・M3ED3train/2val、headは50epochを維持する。
- 完了head/正常な採点結果を再利用。不足評価のみ実行し、途中headは保全してepoch1から再学習する。
  詳細は`docs/common_depth_parallel.md`。サーバーでの停止・切替・2GPU実稼働・速度改善や新しい精度値は未受領。

## 78. 2GPU実行でDSEC全5条件とM3ED E0の完了を確認（2026-11-13受領）

- ユーザーが2GPU用コマンドと、その後の親ログを提示。原文はMacの
  `docs/evaluation_records/20261113_common_depth_two_gpu_progress.log`へ保存（Git非管理）。
  実行場所は`/home/iASL/Arata_repo/EventState`、既存env、
  `python tools/run_common_depth.py --gpus 0,1 --preflight`→同引数の本実行。
  出力rootは`outputs/stage2_common_depth_vkitti_20261110`、workerログは`parallel_0_ylh1lm/{条件名}.log`。
  commit hash・保存config本体は未受領。head seed0・50epochは既存runner既定、
  splitはDSEC37train/4val・M3ED3train/2公開valを維持する。
- 切替前のnvidia-smiは2026-11-12 09:59:18で、V100 32GB×3は各0%・5MiB、Xorgのみ。
  scratch空き1023.1GiB、preflightは`GPU(s) 0, 1`、`Initially feasible parallel conditions: 2/2`で成功。
  このsnapshotを学習中のGPU利用率としては扱わない。
- preflightでDSEC E0 Encoder（z蒸留）、E1 Encoder＋LSTM（h蒸留）、
  E1 Encoder＋LSTM（h蒸留）・旧型DDPは`reuse completed reports`。
  E2 Encoder＋LSTM（z+h蒸留）は不足する視差valだけ実行し、completedへ到達した。
  E1 Encoder＋LSTM（h蒸留）・新型DDPはGPU1でtrain/val特徴抽出→head学習→Depth採点→視差val→completed。
  これによりDSEC全5条件のhead/公開val Depth/視差採点が完了したことを親ログで確認した。
- M3ED E0 Encoder（z蒸留）はGPU0でtrain/val特徴抽出→head学習→Depth採点→completed。
  末尾時点ではGPU0のM3ED E2 Encoder＋LSTM（z+h蒸留）、GPU1のM3ED E1 Encoder＋LSTM（h蒸留）が
  それぞれhead学習へ進行。M3ED E1 Encoder＋LSTM（h蒸留）・旧型DDP／新型DDPはまだ起動表示なし。
- 条件単位では6/10完了。重複completed表示はphase更新と親のworker回収の2通知で、二重実行ではない。
  各スコア・best epoch・保存config・完了headの実ファイル時刻は今回未受領。
  時刻付きepoch情報がなく、2並列が3並列より速くなったかはまだ数値で比較できない。
  DSEC新型DDP headのconfig.json/_SUCCESS時刻を既存の方法で読むと、2GPU時の概算学習＋val＋保存時間が得られる。
  M3EDのmin/epochはDSECの既存時間と直接比較しない。
- 最終`Completed: .../summary.json`やDSEC test ZIP生成は未受領。
  現行並列runnerは全workerが完了してから親がsummary保存・選択条件のtest ZIP生成を行うため、
  DSEC5条件完了だけで提出ZIP完了とは判断しない。活動5分位の追加評価も今回未実行。

## 79. 2並列時のDSEC新型DDP headは平均15.35分/epoch（2026-11-13受領）

- ユーザーからsig-gpu5での`stat -c '%y %n'`出力を受領。
  対象は`/home/iASL/Arata_repo/EventState/outputs/stage2_common_depth_vkitti_20261110/heads/dsec_E1_new_ddp/stages`。
  DSEC E1 Encoder＋LSTM（h蒸留）・新型DDP、2GPU並列run（GPU0/1）で学習した完了head。
  head seed0・50epochは既存runner既定、splitはDSEC37train/4val。保存config本体やbest epochは今回未受領。
- config.json更新時刻：`2026-11-12 10:38:58.536786018 +0900`。
  _SUCCESS更新時刻：`2026-11-12 23:26:19.944225332 +0900`。
  差は46,041.407439314秒＝767.356790655分＝**12時間47分21.407秒**。
  50epoch換算で**15.347135813分/epoch（約15分21秒）**。
  数値記録は`docs/evaluation_records/20261113_common_depth_two_gpu_timing.json`。
- この時間は特徴抽出・モデル初期化・standalone Depth/視差採点を含まず、head学習・各epochのval・重み保存を含む。
  file copy/touchや途中再開による停止期間混入の報告はない。
  §76の3並列DSEC E1/E2/旧型DDP平均35.99分/epochに対して、今回の平均時間は約57.36%短く、時間比は約2.345倍。
  直列E0の13.62分/epochに対しては約12.68%長い。
- 比較条件と同時実行相手は異なる。今回のDSEC新型DDPと並行してM3ED E0の処理も進行したため、
  同一モデル・同一負荷の1/2/3GPU対照実験としては扱わない。
  実測した1条件のhead時間が短いことを根拠に、当面2並列を維持する運用判断が妥当と整理した。
  run全体の短縮率や実測合計samples/sec、CPU競合の具体的原因は確定しない。
  M3EDの新しい進捗・スコアや、最終summary/提出ZIPの完了は今回未受領。

## 80. 2GPU Depthが9/10条件完了へ進行（2026-11-14受領）

- ユーザーから§78の続きとなる親ログを受領。原文はMacの
  `docs/evaluation_records/20261114_common_depth_two_gpu_progress.log`へ保存（Git非管理）。
  コマンドは既存envで`python tools/run_common_depth.py --gpus 0,1 --preflight`→同引数の本実行。
  runは`outputs/stage2_common_depth_vkitti_20261110`、workerログは`parallel_0_ylh1lm/{条件名}.log`。
  head seed0/50epochはrunner既定、splitはDSEC37train/4val・M3ED3train/2val。保存config本体は今回未受領。
- DSEC全5条件とM3ED E0 Encoder（z蒸留）の完了は§78から維持。
  新たにM3ED E1 Encoder＋LSTM（h蒸留）、E2 Encoder＋LSTM（z+h蒸留）、
  E1 Encoder＋LSTM（h蒸留）・旧型DDPがhead学習→Depth採点→completedへ到達した。
  completedの重複を除いた完了条件数は9/10。
- 末尾ではGPU0のM3ED E1 Encoder＋LSTM（h蒸留）・新型DDPがtrain/val特徴抽出を終えてhead学習段階。
  GPU1の旧型DDP条件は完了。新型DDPのepoch数・時刻・スコア・残時間はこの親ログからは分からない。
  全体Completed・最終summary・DSEC test ZIPは未受領。親は全worker終了後に最終集計と提出ZIP生成へ進む。

## 81. SemanticとDepthの速度差をコード監査（2026-11-14）

- ユーザーが「Semanticの時よりかなり遅い。headのsizeか」と質問。
  実行中の学習は変更せず、現在のcommon runner・head・dataset・検証コードを読み取り比較した。
  監査JSONは`docs/evaluation_records/20261114_semantic_depth_head_audit.json`（対象ソースSHA付き）。
  MacでTorch・GPU・重い依存テストは実行せず、パラメータ数はConv/ConvTransposeの式からstdlibで算出した。
- Semanticの今回のz/h linear headは384→11の1×1 Conv＋補間で**4,235 parameters**。
  DepthのVKITTI MetricDPTSmallは4段1536ch→多段再構成/融合＋出力Convで**2,728,513 parameters（約644倍）**。
  内訳はprojects277,200＋resize1,401,360＋scratch414,720＋fusion607,488＋output27,745。
  定義上の学習可能parameter数で、最上段skipなし分岐のResidualUnit 73,856 paramsは実forwardで未使用。
  パラメータ比を実時間の倍率とは扱わない。Depthは高解像度上で3×3 Convを実行する点も計算量差になる。
- head以外の確定差：Semanticは既定AMP FP16、batch8、worker4・pinned/persistent読み込み。
  DepthはFP32/AMPなし、batch4、DataLoader worker未指定＝0で同期読み込み。
  これらは現common runnerがtrainer既定を使う構成を照合したもの。実サーバー保存config本体は未受領。
- M3ED Semanticは5epoch毎＋最終epochの検証（50epochで10回）、Depthは毎epoch（50回）。
  Semantic valはbatch8＋worker4＋AMP、Depth valはDataLoaderを使わず1frameずつ推論→CPU指標/hash計算。
  DSEC Semantic開発は毎epochvalなので、検証回数5倍という説明はM3EDに限定する。
  既測15.35分/epochはtrainだけでなく、毎epochのvalと保存を含む。
- Depth sampleは特徴torch.load＋GT読込/検査。DSECではPNG SHA確認と視差→Depth変換を毎sample行う。
  M3EDのframe毎HDF5 open/read/closeやframe別torch.loadはSemanticにもあるため、Depth独自の原因とは扱わない。
  Depth入力feature tensorは1536chでSemantic384chの4倍だが、Semantic保存payloadにz/h両方が入る場合があり、
  物理ディスク読込量が一律4倍とは説明しない。CPU thread競合の寄与率も未測定。
- DSEC headのデータsplitはSemantic6/2選択→全8refitとDepth37/4で異なる。系列数比をframe数や時間の倍率にしない。
  M3EDは双方train3/val2・352×640なので、Depthだけdatasetが多いという一般化もしない。有効frame数は別途照合が必要。
  両taskともcheckpointごとに特徴抽出し、backboneへのbackpropはしない。
- 一次資料：現repoの`event_state/segmentation/head.py`、`event_state/dense/dav2.py`、
  `tools/train_{dsec,m3ed}_semantic.py`、`tools/train_dense_probe.py`、`event_state/dense/runtime.py`。
  DPT構造はDepth Anything V2公式metric headも確認：
  https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/depth_anything_v2/dpt.py 。
  AMP・worker/pin memoryと性能の関係はPyTorch公式：
  https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html 。
- 結論はhead構造と精度/データ供給/検証の複合差。どれが何分を占めるかはtrain/val/data待ちの個別計測がないため未確定。
  今回は構造・loss・精度・worker・検証頻度を変更しておらず、既存結果を別recipeとして扱わない。

## 82. common Depth全10条件・提出ZIP・最終summaryの完了受領（2026-11-15）

- ユーザーが続報ログと「次は何をするべき」を提示。
  原文はMacの`docs/evaluation_records/20261115_common_depth_completed.log`へ保存（Git非管理）、
  完了記録は`docs/evaluation_records/20261115_common_depth_completion.json`。
  実行は`/home/iASL/Arata_repo/EventState`の既存envでcommon Depth `--gpus 0,1`。
  出力rootは`outputs/stage2_common_depth_vkitti_20261110`、workerログは`parallel_0_ylh1lm`。
  head seed0/50epochはrunner既定、splitはDSEC37train/4val、M3ED3train/2公開val。保存config本体は未受領。
- 最後のM3ED E1 Encoder＋LSTM（h蒸留）・新型DDPがhead学習→Depth採点→completedに到達。
  DSEC/M3EDのE0 Encoder（z蒸留）、E1 Encoder＋LSTM（h蒸留）、E2 Encoder＋LSTM（z+h蒸留）、
  E1 Encoder＋LSTM（h蒸留）・旧型DDP／新型DDPの計10条件がすべてcompleted。
- DSEC公式test exportは12系列：interlaken_00_a=57、00_b=80、01_a=113、thun_01_a=9、01_b=53、
  zurich_city_12_a=38、13_a=18、13_b=15、14_a=21、14_b=28、14_c=59、15_a=61、合計552枚。
  `Prepared outputs/stage2_common_depth_vkitti_20261110/submission/submission.zip; run official checker before upload.`と、
  最後の`Completed: outputs/stage2_common_depth_vkitti_20261110/summary.json`まで受領した。
  exporterの内蔵ZIP検査を通過した生成完了の証拠であり、公式checker・提出・公式test採点の完了ではない。
- `summary.json`は各条件の公開val pooled Depth指標と、DSECの公開val視差MAEを格納する。
  提出条件は公開val4系列の平均視差MAE最小から選ぶ。今回の貼付にはsummaryの数値、選択条件、ZIP SHA自体は含まれない。
  次に同runの`summary.json`と`submission/manifest.json`を回収し、既存Semantic結果と合わせた全体比較を行う。
- 次の追加評価は既存`tools/run_semantic_depth_activity.py`で、DSEC/M3ED×Semantic/Depth×5条件の計20評価。
  まず`--depth-run outputs/stage2_common_depth_vkitti_20261110 --preflight`で全入力/完了headを確認し、
  同じ設定で`--output outputs/semantic_depth_activity_20261110`へ実行する手順を提示。
  DSEC train35／M3ED train3由来の共通活動5分位を共有し、head再学習なし。
  Depthはval特徴を一時再抽出する。既存CLIはGPU0で直列実行し、速度別集計はこのCLIには含まれない。
- その後は全体/5分位の比較表と図を整理→最終段Patchwise LSTM対3×3 ConvLSTM→LSTM配置比較の順。
  FlowはSemantic/Depthの後に可能なら行い、Detectionは低優先度を維持する。
  追加評価・公式checker・提出・新しい構造比較の実行は今回未確認。

## 83. common Depth全10条件の公開val指標と提出選択を受領（2026-11-15）

- ユーザーが同runの`summary.json`と`submission/manifest.json`をcatした出力を提示。
  原文はMacの`docs/evaluation_records/20261115_common_depth_metrics.log`へ保存（Git非管理）。
  summary全量は`docs/evaluation_records/20261115_common_depth_summary.json`へ保存。
  manifest受領部分は`docs/evaluation_records/20261115_common_depth_submission_received.json`へ来歴付きで保存した。
  貼付manifestは終端の`}`が1個欠けているため、解析用にだけ補完し、その事実をJSONへ記録。
  サーバー上の元manifestの破損や完全なJSON妥当性を確認したものではない。
- 実行rootは`/home/iASL/Arata_repo/EventState/outputs/stage2_common_depth_vkitti_20261110`。
  各headは`heads/{dataset}_{条件ID}/stages/best.pt`、採点は同dirの`continuous.json`、DSEC視差は`disparity_val.json`。
  head seed0・50epochは既存runner既定で、保存config本体・best epochは今回未受領。
  Stage 2 splitはDSEC37train/4公開val、M3ED3train/2公開val。0.1<GT≤80mの有効画素pool集計。
  SqRelは通常の誤差²/GT、delta1は割合を以下では%表示。F³式frame等重み平均ではない。

### DSEC公開val（全5条件とも2,975frame・158,944,430有効画素）

| 条件 | MAE(m)↓ | RMSE(m)↓ | AbsRel↓ | SqRel↓ | δ1(%)↑ | 公開val視差MAE(px)↓ |
|---|---:|---:|---:|---:|---:|---:|
| E0 Encoder（z蒸留） | 2.546841 | 4.210218 | 0.109634 | 0.648048 | 87.0482 | 1.978426 |
| E1 Encoder＋LSTM（h蒸留） | **2.445824** | 4.088795 | **0.104564** | **0.607859** | **88.1452** | **1.870813** |
| E2 Encoder＋LSTM（z+h蒸留） | 2.496705 | **4.087715** | 0.110115 | 0.629261 | 87.2208 | 1.977571 |
| E1 Encoder＋LSTM（h蒸留）・旧型DDP | 2.532146 | 4.149790 | 0.109152 | 0.623369 | 87.0192 | 2.032522 |
| E1 Encoder＋LSTM（h蒸留）・新型DDP | 2.524865 | 4.160571 | 0.108802 | 0.626324 | 87.0063 | 2.036675 |

- E1単GPU対E0：MAE−0.101017m（−3.966%）、RMSE−0.121423m（−2.884%）、AbsRel−4.624%、
  δ1+1.096934ポイント、視差MAE−0.107613px（−5.439%）。
  RMSEはE2がE1より約0.001081m良く、δ3もE2が最良。E1が全指標で一律最良とは扱わない。
- 新型DDP対旧型DDP：MAEは約0.288%改善するが、RMSEは約0.260%、視差MAEは約0.204%悪化。
  DSECでDDP重みが単GPU E1を上回るという結果ではない。

### M3ED公開val（全5条件とも26,611frame・276,482,385有効画素）

| 条件 | MAE(m)↓ | RMSE(m)↓ | AbsRel↓ | SqRel↓ | δ1(%)↑ |
|---|---:|---:|---:|---:|---:|
| E0 Encoder（z蒸留） | 3.740172 | 6.742528 | 0.213130 | 2.141741 | 71.8627 |
| E1 Encoder＋LSTM（h蒸留） | 3.678082 | 6.766504 | 0.215305 | 2.323548 | 72.5719 |
| E2 Encoder＋LSTM（z+h蒸留） | 3.852991 | 6.700262 | 0.232460 | 2.200021 | 70.8616 |
| E1 Encoder＋LSTM（h蒸留）・旧型DDP | 3.702383 | 6.751806 | 0.221358 | 2.358472 | 72.3905 |
| E1 Encoder＋LSTM（h蒸留）・新型DDP | **3.556542** | **6.495352** | **0.211038** | **2.125645** | **73.1361** |

- 基本3条件ではE1単GPUがMAE最良。E0比MAE−0.062090m（−1.660%）、δ1+0.709167ポイント。
  ただしRMSE+0.356%、AbsRel+1.020%、SqRel+8.489%で、全指標が改善したわけではない。
- 新型DDP対E0：MAE−0.183630m（−4.910%）。対E1単GPU：MAE−0.121540m（−3.304%）。
  対旧型DDP：MAE−0.145841m（−3.939%）、RMSE−0.256454m（−3.798%）、AbsRel−4.662%で全8指標が改善。
  全5条件中、δ2最良はE1単GPU、δ3最良はE0で、新型DDPも全指標一律の最良ではない。

### 提出manifest受領部分と解釈

- 選択は`dsec_E1/stages, public val`で、summaryの公開val視差MAE最小条件と整合。
  12系列552枚、`png_saturated_pixels=0`、RGB interval・左イベントのみの連続状態推論と記載。
  記載ZIP SHA256は`047a4246baf3f25e280fca0fba4aaa2f57cb0a62ef801ff670bdfbef3116cf05`。
  ZIP本体をこちらで再hashしたものではなく、公式checker/提出/公式testスコアも今回未受領。
- manifest上のEventState pretrain train35とstatistics35は一致し、記載holdout16との交差は空。
  これは宣言されたEventState入力・統計の整合で、RGB foundation model上流データの検証ではない。
- 同dataset内で全5条件のframe/画素件数は一致する。ただしsummaryの件数だけで、時刻集合/mask hashまで同一と独立検証したとは扱わない。
  基本3条件では両datasetともE1単GPUがMAE最良で既受領Semanticの傾向と一致。
  全5条件のM3EDではSemanticはE1単GPU、Depthは新型DDPが最良で、DDP順位はtask依存。
  単一seedの全体平均から統計的有意差や低活動時の記憶保持の機序を主張しない。
- 続けてユーザーが`clear`で端末logを消したと報告。端末表示の消去は保存JSON/CSVを消さない。
  活動5分位評価のCompleted行は必須とせず、`outputs/semantic_depth_activity_20261110/summary.json`の
  Semantic10件/Depth10件の結果参照と各reportから完了を確認する。Depth側activity_summary単独は途中でも存在し得る。
  ログ消去を理由とした再学習/再評価は行わない。活動5分位/速度別の結果は今回まだ未受領。

## 84. Semantic・Depth活動5分位の最終indexを受領（2026-11-15）

- ユーザーがサーバーの`outputs/semantic_depth_activity_20261110/summary.json`をcatした結果を提示。
  受領内容は`docs/evaluation_records/20261115_semantic_depth_activity_summary_received.json`へ来歴付きで保存。
  貼付は最後の閉じ括弧が1個欠けているため解析用に補完し、その操作を記録した。サーバー上の元JSON破損とは判断しない。
- `manifests`にDSEC/M3ED各1件、`semantic`10件・`depth`10件の全結果参照を確認。
  各datasetの条件はE0 Encoder（z蒸留）、E1 Encoder＋LSTM（h蒸留）、E2 Encoder＋LSTM（z+h蒸留）、
  E1 Encoder＋LSTM（h蒸留）・旧型DDP／新型DDP。
  Semantic結果は`/home/iASL/Arata_repo/EventState/outputs/semantic_depth_activity_20261110/semantic/{dataset}_{condition}.json`、
  Depth結果は`/home/iASL/Arata_repo/EventState/outputs/stage2_common_depth_vkitti_20261110/heads/{dataset}_{condition}/stages/activity_continuous.json`。
  Depthの参照indexは同Depth rootの`activity_summary.json`、manifestは活動rootの`manifests/{dataset}.json`。
- `tools/run_semantic_depth_activity.py`はSemantic全条件とDepth子処理終了後、Depth10件のJSON/CSVを確認してから最終summaryを保存する。
  この最終indexの受領により一括評価が最後の集計まで到達した証拠を得た。Completed行の再取得は不要。
  各reportの実数値やhashをこちらで独立に確認したという意味ではない。
- 既存headの追加評価で再学習はない。Depth head seed0/50epochはrunner既定（保存config本体は未受領）。
  SemanticはDSEC公式test3系列／M3ED公開val2系列（疑似ラベル）、DepthはDSEC公開val4系列／M3ED公開val2系列。
  共通活動manifestはDSEC train35／M3ED train3で境界を固定する設計。境界の実数値、群別supportと指標は今回のindexには含まれない。
- 次は保存済み20 JSONの`activity_evaluation`だけをstdlibで回収する。frame単位配列は送らず、manifest identity、
  活動群の全指標・F³式frame平均・frame/有効画素/系列別件数・比較用hashを残す。
  回収コマンドは`docs/semantic_depth_activity.md`。GPU・再推論・head再学習・git pullは不要。
  数値を受領後に全体＋活動群の比較表を作る。速度別評価、公式checker・提出・公式testスコアは依然未確認。

## 85. Semantic・Depth共通活動5分位の全20結果と集計順位の反転（2026-11-15）

- ユーザーが保存結果の回収JSONL（23行：index1・manifest2・result20）を提示。全行を補完なしで解析できた。
  原文は`docs/evaluation_records/20261115_semantic_depth_activity_metrics_received.log`（Git非管理）、
  受領数値全量は`docs/evaluation_records/20261115_semantic_depth_activity_metrics.json`、
  件数/hash/再集計監査とMAE改善の加重分解は`docs/evaluation_records/20261115_semantic_depth_activity_audit.json`。
- サーバー出力はSemantic `outputs/semantic_depth_activity_20261110/semantic/{dataset}_{condition}.json`、
  Depth `outputs/stage2_common_depth_vkitti_20261110/heads/{dataset}_{condition}/stages/activity_continuous.json`。
  サーバーrepoは`/home/iASL/Arata_repo/EventState`、回収ファイルは活動rootの`metrics_for_review.jsonl`。
  Stage 1/2とも既存重みを使用し、追加学習なし。seed0は既存runner/既受領記録に基づく単一seedで、今回の回収には保存config本体は含まれない。
- SemanticはDSEC公式test3系列／M3ED公開val2系列・InternImage疑似ラベル。
  DepthはDSEC公開val4系列／M3ED公開val2系列、既存0.1<GT≤80mのGT maskを維持する。
  DSECの両taskは評価系列が別。M3EDは同じ2系列でもSemantic26,617対Depth26,611frameで完全同一サンプルではない。
  群別件数の差はQ1の6frame（Rittenhouse5・ucity small1）。今回の集計だけで欠落時刻や原因までは断定しない。
- 各task×dataset内5条件のmanifest/sample/活動割当/target/support hashesがすべて一致し、Depthのvalidity hashも一致。
  全120群はstatus=ok、全frameに有効GTあり、群別件数と画素数の和がallと一致。train/eval系列の交差なし。
  Semanticの全11classは全群にGT supportがあり、条件間class supportも一致。Depth10件のall pooled値は§83のsummaryと辞書全体で完全一致。
  受領manifest identityからprotocol SHAを再計算して一致。元frame・GT・mask・manifest recordsは未受領なので、
  それらのhashを元データから再計算したという意味ではない。Macではstdlib解析のみでGPU/推論/学習なし。

### 活動境界と評価support

Q1〜Q5は各datasetのtrain固定境界。評価データを見て5等分し直していない。同値統合は今回発生していない。単位は百万events/s。

| dataset | train系列 | fit frame | 20% | 40% | 60% | 80% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DSEC | 35 | 44,488 | 5.933583 | 9.054970 | 12.461568 | 19.043645 |
| M3ED | 3 | 16,430 | 1.549875 | 3.296850 | 5.084100 | 8.072375 |

各セルはframe数（評価集合に占める割合）。

| task/dataset | 全体 | Q1 | Q2 | Q3 | Q4 | Q5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| semantic / DSEC | 2,806 | 817（29.12%） | 823（29.33%） | 620（22.10%） | 468（16.68%） | 78（2.78%） |
| semantic / M3ED | 26,617 | 12,882（48.40%） | 2,516（9.45%） | 3,022（11.35%） | 4,602（17.29%） | 3,595（13.51%） |
| depth / DSEC | 2,975 | 585（19.66%） | 745（25.04%） | 716（24.07%） | 374（12.57%） | 555（18.66%） |
| depth / M3ED | 26,611 | 12,876（48.39%） | 2,516（9.45%） | 3,022（11.36%） | 4,602（17.29%） | 3,595（13.51%） |

DSEC Semantic Q5は78frame・2系列に限られる。DSEC Semantic Q1の78.34%はzurich_city_14_c、
DSEC Depth Q5の94.77%はzurich_city_02_e、M3ED Q1の約72.7%はucity_small_loop。
群間で系列・クラス構成も変わり、連続frame数は独立標本数と同義ではない。活動量だけの因果や自車速度の効果とは解釈しない。

### DSEC Semantic：mIoU（%）↑

| 条件 | 全体 | Q1（最低） | Q2 | Q3 | Q4 | Q5（最高） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 Encoder（z蒸留） | 59.725305 | 55.250081 | 61.080080 | 62.613512 | 56.742226 | 51.438943 |
| E1 Encoder＋LSTM（h蒸留） | **60.482540** | **56.253054** | **61.818061** | **63.319907** | **57.325604** | **51.467778** |
| E2 Encoder＋LSTM（z+h蒸留） | 60.118845 | 55.928628 | 61.484406 | 62.869799 | 56.800383 | 51.032756 |
| E1 Encoder＋LSTM（h蒸留）・旧型DDP | 59.487608 | 55.159913 | 60.925114 | 62.411075 | 56.040738 | 49.610328 |
| E1 Encoder＋LSTM（h蒸留）・新型DDP | 59.457420 | 55.020103 | 60.903705 | 62.411243 | 56.061283 | 49.710646 |

### M3ED Semantic：mIoU（%）↑

| 条件 | 全体 | Q1（最低） | Q2 | Q3 | Q4 | Q5（最高） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 Encoder（z蒸留） | 36.719973 | 25.401320 | 46.964972 | 50.491637 | 49.463110 | **47.505198** |
| E1 Encoder＋LSTM（h蒸留） | **38.700944** | **29.109403** | **49.157411** | **51.422810** | **49.702573** | 47.394163 |
| E2 Encoder＋LSTM（z+h蒸留） | 37.287861 | 27.357291 | 47.605919 | 50.156853 | 48.702600 | 46.540089 |
| E1 Encoder＋LSTM（h蒸留）・旧型DDP | 38.642950 | 29.012532 | 48.295903 | 50.561118 | 48.886796 | 46.591588 |
| E1 Encoder＋LSTM（h蒸留）・新型DDP | 38.223967 | 28.387750 | 48.171655 | 50.523695 | 48.939665 | 46.664967 |

SemanticのE1単GPU−E0差はQ1→Q5へ単調に小さくなる。
DSECは+1.002973/+0.737981/+0.706395/+0.583379/+0.028835ポイント、
M3EDは+3.708084/+2.192439/+0.931172/+0.239463/−0.111034ポイント。
E1はDSEC全5群、M3ED Q1〜Q4で最良。M3ED Q5はE0が最良。
M3ED Q1のE1−E0クラスIoU差はsidewalk+21.069594、car+8.175554、road+5.364846ポイントだがpersonは−3.463261ポイント。
全クラス一律改善やLSTM記憶保持の因果・統計的有意差は主張しない。

### DSEC Depth：pooled MAE(m)↓

| 条件 | 全体 | Q1（最低） | Q2 | Q3 | Q4 | Q5（最高） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 Encoder（z蒸留） | 2.546841 | 2.264666 | 2.362939 | 2.493841 | 2.785279 | 3.243370 |
| E1 Encoder＋LSTM（h蒸留） | **2.445824** | **2.196312** | **2.263113** | **2.413834** | **2.687870** | **3.050876** |
| E2 Encoder＋LSTM（z+h蒸留） | 2.496705 | 2.238175 | 2.299176 | 2.440582 | 2.748050 | 3.179222 |
| E1 Encoder＋LSTM（h蒸留）・旧型DDP | 2.532146 | 2.263236 | 2.336647 | 2.466089 | 2.784357 | 3.242964 |
| E1 Encoder＋LSTM（h蒸留）・新型DDP | 2.524865 | 2.278528 | 2.299123 | 2.472890 | 2.790556 | 3.226135 |

### DSEC Depth：pooled RMSE(m)↓

| 条件 | 全体 | Q1（最低） | Q2 | Q3 | Q4 | Q5（最高） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 Encoder（z蒸留） | 4.210218 | 3.824101 | 3.960365 | 4.140490 | 4.556433 | 5.008919 |
| E1 Encoder＋LSTM（h蒸留） | 4.088795 | **3.718329** | 3.852522 | 4.061566 | 4.475931 | **4.752299** |
| E2 Encoder＋LSTM（z+h蒸留） | **4.087715** | 3.740791 | **3.820018** | **4.015838** | **4.453973** | 4.853646 |
| E1 Encoder＋LSTM（h蒸留）・旧型DDP | 4.149790 | 3.752638 | 3.879594 | 4.068053 | 4.521415 | 4.989800 |
| E1 Encoder＋LSTM（h蒸留）・新型DDP | 4.160571 | 3.813603 | 3.839692 | 4.085028 | 4.575691 | 4.980059 |

### DSEC Depth：pooled AbsRel↓

| 条件 | 全体 | Q1（最低） | Q2 | Q3 | Q4 | Q5（最高） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 Encoder（z蒸留） | 0.109634 | 0.097680 | 0.106144 | 0.110391 | 0.123607 | 0.122287 |
| E1 Encoder＋LSTM（h蒸留） | **0.104564** | **0.093921** | **0.100289** | **0.105375** | **0.118755** | **0.116509** |
| E2 Encoder＋LSTM（z+h蒸留） | 0.110115 | 0.098602 | 0.105501 | 0.110283 | 0.125861 | 0.123928 |
| E1 Encoder＋LSTM（h蒸留）・旧型DDP | 0.109152 | 0.098868 | 0.104597 | 0.108506 | 0.123624 | 0.123398 |
| E1 Encoder＋LSTM（h蒸留）・新型DDP | 0.108802 | 0.099436 | 0.103503 | 0.109279 | 0.122771 | 0.121590 |

### M3ED Depth：pooled MAE(m)↓

| 条件 | 全体 | Q1（最低） | Q2 | Q3 | Q4 | Q5（最高） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 Encoder（z蒸留） | 3.740172 | **4.664813** | 4.075265 | 3.480129 | 3.220871 | 2.975593 |
| E1 Encoder＋LSTM（h蒸留） | 3.678082 | 5.119266 | 3.611621 | 3.152041 | 3.026193 | 2.798025 |
| E2 Encoder＋LSTM（z+h蒸留） | 3.852991 | 4.898726 | 3.969756 | 3.502147 | 3.340657 | 3.123466 |
| E1 Encoder＋LSTM（h蒸留）・旧型DDP | 3.702383 | 4.921661 | 3.694406 | 3.276757 | 3.170233 | 2.883016 |
| E1 Encoder＋LSTM（h蒸留）・新型DDP | **3.556542** | 4.743427 | **3.595002** | **3.119734** | **3.019999** | **2.769607** |

### M3ED Depth：pooled RMSE(m)↓

| 条件 | 全体 | Q1（最低） | Q2 | Q3 | Q4 | Q5（最高） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 Encoder（z蒸留） | 6.742528 | **8.448784** | 7.096091 | 6.201009 | 5.653743 | 5.056398 |
| E1 Encoder＋LSTM（h蒸留） | 6.766504 | 9.369068 | 6.319855 | **5.528171** | **5.228821** | 4.697998 |
| E2 Encoder＋LSTM（z+h蒸留） | 6.700262 | 8.833922 | 6.557009 | 5.778123 | 5.413370 | 5.016767 |
| E1 Encoder＋LSTM（h蒸留）・旧型DDP | 6.751806 | 9.016786 | 6.464775 | 5.773649 | 5.498312 | 4.856045 |
| E1 Encoder＋LSTM（h蒸留）・新型DDP | **6.495352** | 8.662647 | **6.318094** | 5.533385 | 5.252828 | **4.686344** |

### M3ED Depth：pooled AbsRel↓

| 条件 | 全体 | Q1（最低） | Q2 | Q3 | Q4 | Q5（最高） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 Encoder（z蒸留） | 0.213130 | **0.281748** | 0.208543 | 0.185795 | 0.182802 | 0.173263 |
| E1 Encoder＋LSTM（h蒸留） | 0.215305 | 0.310777 | **0.190132** | **0.176767** | **0.177699** | **0.167485** |
| E2 Encoder＋LSTM（z+h蒸留） | 0.232460 | 0.295880 | 0.219222 | 0.207775 | 0.208032 | 0.196787 |
| E1 Encoder＋LSTM（h蒸留）・旧型DDP | 0.221358 | 0.307334 | 0.198480 | 0.186708 | 0.189008 | 0.176461 |
| E1 Encoder＋LSTM（h蒸留）・新型DDP | **0.211038** | 0.290643 | 0.191826 | 0.177828 | 0.181377 | 0.168687 |

DSEC E1は全活動群でpooled/F³双方のMAE・AbsRelが最良。ただしpooled全体RMSEはE2が僅差で最良（§83）。
DSEC E1のE0比MAE改善率はQ1=3.018%、Q2=4.225%、Q3=3.208%、Q4=3.497%、Q5=5.935%で、最低活動の改善が最大とはいえない。
M3ED Depth Q1はpooled/F³双方のMAE/RMSE/AbsRel/SqRelでE0が最良。
pooled Q1 MAEはE1がE0比9.742%、E2が5.014%、旧DDPが5.506%、新DDPが1.685%悪化。
一方、Q2〜Q5のpooled MAEは新型DDPが全5条件で最良。Semanticの低活動優位をDepth全体へ一般化しない。

### DSEC Depth：F³式frame等重み平均（全体）

| 条件 | MAE(m)↓ | RMSE(m)↓ | AbsRel↓ | SqRel(GT²分母)↓ |
| --- | ---: | ---: | ---: | ---: |
| E0 Encoder（z蒸留） | 2.715488 | 4.283770 | 0.113018 | 0.031966 |
| E1 Encoder＋LSTM（h蒸留） | **2.590480** | **4.145879** | **0.107302** | **0.028912** |
| E2 Encoder＋LSTM（z+h蒸留） | 2.656626 | 4.170042 | 0.112997 | 0.031677 |
| E1 Encoder＋LSTM（h蒸留）・旧型DDP | 2.709484 | 4.240697 | 0.112730 | 0.029779 |
| E1 Encoder＋LSTM（h蒸留）・新型DDP | 2.701728 | 4.245921 | 0.112032 | 0.029798 |

DSEC F³式frame平均MAE(m)の群別値：

| 条件 | 全体 | Q1（最低） | Q2 | Q3 | Q4 | Q5（最高） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 Encoder（z蒸留） | 2.715488 | 2.339618 | 2.530136 | 2.648230 | 2.946140 | 3.291818 |
| E1 Encoder＋LSTM（h蒸留） | **2.590480** | **2.233590** | **2.407605** | **2.551977** | **2.848041** | **3.088253** |
| E2 Encoder＋LSTM（z+h蒸留） | 2.656626 | 2.294999 | 2.459055 | 2.595424 | 2.898390 | 3.219046 |
| E1 Encoder＋LSTM（h蒸留）・旧型DDP | 2.709484 | 2.356145 | 2.498382 | 2.635207 | 2.951958 | 3.297722 |
| E1 Encoder＋LSTM（h蒸留）・新型DDP | 2.701728 | 2.345745 | 2.472958 | 2.642716 | 2.961654 | 3.285015 |

### M3ED Depth：F³式frame等重み平均（全体）

| 条件 | MAE(m)↓ | RMSE(m)↓ | AbsRel↓ | SqRel(GT²分母)↓ |
| --- | ---: | ---: | ---: | ---: |
| E0 Encoder（z蒸留） | **3.898916** | **6.812721** | **0.234412** | **0.217624** |
| E1 Encoder＋LSTM（h蒸留） | 4.121049 | 7.184567 | 0.251039 | 0.272129 |
| E2 Encoder＋LSTM（z+h蒸留） | 4.149105 | 7.069455 | 0.254838 | 0.228214 |
| E1 Encoder＋LSTM（h蒸留）・旧型DDP | 4.069386 | 7.086026 | 0.254449 | 0.278897 |
| E1 Encoder＋LSTM（h蒸留）・新型DDP | 3.940380 | 6.888638 | 0.242313 | 0.251483 |

M3ED F³式frame平均MAE(m)の群別値：

| 条件 | 全体 | Q1（最低） | Q2 | Q3 | Q4 | Q5（最高） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 Encoder（z蒸留） | **3.898916** | **4.659016** | 3.682172 | 3.311575 | 3.090488 | 2.856807 |
| E1 Encoder＋LSTM（h蒸留） | 4.121049 | 5.336390 | 3.374407 | 3.032343 | 2.935276 | 2.723778 |
| E2 Encoder＋LSTM（z+h蒸留） | 4.149105 | 5.072307 | 3.686922 | 3.355481 | 3.227893 | 3.012380 |
| E1 Encoder＋LSTM（h蒸留）・旧型DDP | 4.069386 | 5.123863 | 3.432943 | 3.141219 | 3.061055 | 2.809054 |
| E1 Encoder＋LSTM（h蒸留）・新型DDP | 3.940380 | 4.994296 | **3.315334** | **2.987347** | **2.924010** | **2.705276** |

### 集計方法によるM3ED Depth順位の反転

pooled全体MAEは新型DDP3.556542mが最良だが、F³式frame平均MAEはE0の3.898916mが最良。
F³式frame平均ではE0が全10指標で最良。新DDPのframe MAEは3.940380m（E0比+1.063%）、E1は4.121049m（+5.697%）。
MAEは画素内の式が同じなので、この順位反転はSqRelの分母の違いではなく、画素とframeの重みの違いで生じる。
Q1は12,876/26,611frame=48.386%だが、有効画素は79,045,847/276,482,385=28.590%。
Q1は平均6,139 validpixels/frame、Q2〜Q5は約14,274〜14,577。低活動群への重みが集計法で変わる。

以下はMAE改善（E0−比較条件、正が改善）を群の重みで厳密に加重分解した値。群内の集計差も含めて計算する。

| 比較条件 | 集計 | Q1寄与(m) | Q2〜Q5寄与(m) | 全体改善(m) |
| --- | ---: | ---: | ---: | ---: |
| E1 Encoder＋LSTM（h蒸留） | pooled | -0.129927 | +0.192017 | +0.062090 |
| E1 Encoder＋LSTM（h蒸留） | frame_mean_f3 | -0.327754 | +0.105622 | -0.222133 |
| E1 Encoder＋LSTM（h蒸留）・新型DDP | pooled | -0.022475 | +0.206105 | +0.183630 |
| E1 Encoder＋LSTM（h蒸留）・新型DDP | frame_mean_f3 | -0.162229 | +0.120765 | -0.041464 |

全pooled指標とF³式frame平均は群の適切な重みからallへ再構成して数値一致を確認した。
RMSE/RMSElogのpooled再構成は二乗→画素重み平均→平方根。mIoUは混同行列由来で、群別mIoUの単純平均をallとしない。
通常SqRelは誤差²/GT、F³式SqRelは誤差²/GT²で別量。両欄を混同して数値比較しない。
F³欄は公式式とframe等重み平均の互換であり、F³の入力窓/解像度/crop/サンプル選択まで同条件という意味ではない。
全群の通常SqRel/RMSElog/δ1〜3、F³式d1〜3/log10/silog、クラス別IoUとsupportは受領数値JSONに全量保存している。

### 次の比較

現時点では「Semanticでは低活動ほどE1のE0比改善が大きい」「Depthはdataset・集計方法で結論が変わる」と報告する。
境界を結果に合わせて変更せず、このmanifestと両集計を今後の構造比較でも維持する。
次は既定の最終段Patchwise LSTM対1層3×3 ConvLSTMの比較条件を固定し、その後にLSTM配置比較。
低活動の失敗機序を調べる場合は系列別/クラス別・時系列可視化と同一headのcontinuous対resetを追加候補とするが、今回新規評価は起動していない。
公式checker/提出/公式test Depthスコア、速度別評価、追加seedは未確認。Semantic/Depth優先、Flowはその後、Detectionは低優先。

## 86. 最終段Patchwise LSTM対ConvLSTMの比較設定と起動準備（2026-11-15、未実行）

- ユーザーがSemantic・Depthで条件を揃えた構造比較とサーバー用コマンドを希望し、「まずは事前学習から」と確認。
  E1 Encoder＋LSTM（h蒸留）の単GPU recipeを保ち、最終段1層Patchwise LSTM対3×3 ConvLSTMとする。
  input/hidden/outputは各384、h全token cosine＋正規化MSE（各1）、z loss/活動mask/augmentation/event dropoutは無効。
  これは設定・実装の記録で、新しい実験結果の受領ではない。
- Stage 1はDSEC common train35・448×640・Random4+Stream4 joined・clip8、
  M3ED common train3・352×640・Random2+Stream2 joined・clip16。AdamW LR1e-4、encoder倍率0.1、
  WD0.05、warmup999/cosine/min ratio0.01、FP16、seed0、99,999成功更新、予定6,399,936frame/run。
  Stream stateはclipを跨いで保持し境界detach、Randomはzero。最終step固定でStage 1 valは使わない。
  ConvLSTM根拠は[Shi et al.](https://arxiv.org/abs/1506.04214)の畳み込み状態遷移。
  本実装の3×3・384幅・単一層・peepholeなしと蒸留/予算はEventState比較設定で、原論文の完全再現とは扱わない。
- 既存Patchwise側は`outputs/stage1_joined_baseline_full_20261107/{dataset}_E1_w1/checkpoints/step_00099999.pt`を再利用。
  新規学習はConvLSTMのDSEC/M3ED計2本。旧新DDPは今回の主比較に混ぜず、既存重み・head・cacheは保持する。
  新入口`tools/run_temporal_comparison.py`は既存common plannerのE1/w1 recipeを流用し、model種類・run名・出力先だけ変える。
  `--execute`なしはread-only計画、既定`--gpus 0,1`で独立1GPU jobを2本。
  `--architectures patchwise,convlstm`なら両方式を新規4runにできるが、通常の2run手順には不要。
- 統計は上記既存full rootの`dsec_common.json`/`m3ed_common.json`を再利用し、protocol/train系列を検査。
  新しいsmoke rootは`outputs/stage1_temporal_smoke_20261115`、full rootは`outputs/stage1_temporal_full_20261115`。
  サーバーrepoは`/home/iASL/Arata_repo/EventState`。
  smoke各99更新を成功後、同じDINO初期値からfull各99,999更新へ進む。smoke checkpointから継続しない。
  最終重みはfull rootの`{dataset}_E1_convlstm_w1/checkpoints/step_00099999.pt`を予定する。
  実コマンドとStage 2固定条件は`docs/temporal_comparison.md`。
- Semantic/Depthは各dataset・各方式で同じStage 1最終checkpointを共有し、task内で既存head・loss・split・予算を固定する。
  DSEC Semanticは開発6/2→8train refit/公式test3、M3ED Semanticは3train/公開val2疑似ラベル。
  DepthはDSEC37train/公開val4、M3ED3train/公開val2。Depth head選択は従来pooled MAEのまま固定し、
  評価ではpooledとF³式frame平均を併記。既存活動rootの`manifests/{dsec,m3ed}.json`を共有し、境界を変更しない。
- Depth抽出でConvLSTMを拒否していた型制限と、DSEC学習28×40/Depth30×40のgrid差へ対応。
  ViT block3/6/9のz＋最終hの4段readoutを維持し、学習gridを可変stateへ書き換えず実入力gridを渡す。
  異なるgridのcarry stateは暗黙resetせずエラー。矩形grid/末段置換/逐次stateのサーバー用テストを追加。
  既存`run_common_depth.py`/`run_semantic_depth_activity.py`は旧5条件固定であり、新比較用下流runnerは今回未追加。
- 時間モデル＋output projectionはPatchwise1,330,560 params、Conv10,766,208 params（約8.09倍）。
  同じhidden幅・学習recipeでの比較で、等parameter/等FLOPsの比較ではない。計算量・実測時間・VRAMも記録する。
  FP16 overflowによる実frame数/提示順の差はtraining_summaryで確認する。同seedでもprojector初期テンソルの完全一致までは主張しない。
- Macは新stdlib12件＋既存3件が通過し、構文/CLI/差分確認済み。Torch/Hydra/GPU/実データは未実行。
  新wrapperのserver preflightに既存共通テストとConvLSTM/Depth/新比較Hydraテストを含める。
  サーバー同期・smoke/fullの実行成功、新しいスコアはまだ未確認。学習はMacで起動していない。
- 比較コード・テスト・新手順書の8ファイルだけをローカルcommit `d4bb398`へ記録。
  以前からの未コミット台帳・結果受領JSON等はこのcommitへ含めていない。
  `origin/main`へのpushは自動承認レビューが宛先/今回payloadの明示承認不足として拒否した。
  具体的なcommitと送信先を示して確認したところ、ユーザーが「pushは自分で行う」と選択したため、以後こちらからpushしない。
  ユーザーのpush・サーバーpullはまだ未確認。

## 87. ConvLSTM事前学習の同期・smoke起動とM3ED完了を受領（2026-11-15）

- ユーザーが提示済みsmoke→fullコマンドのサーバーログを提示して「これでok?」と確認。
  原文は`docs/evaluation_records/20261115_temporal_smoke_progress.log`（Git非管理）、
  状態/条件記録は`docs/evaluation_records/20261115_temporal_smoke_progress.json`へ保存した。
- サーバー`/home/iASL/Arata_repo/EventState`で`git pull --ff-only`がaf95e6e→039e1adへfast-forward成功。
  ユーザーによる同期と比較コードのサーバー反映を確認。こちらから追加pushはしていない。
  nvidia-smiの表示時刻は2026-11-15 20:12:45で、起動前の3GPUは各5MiB/util0%、Xorgのみ。
  この観測を稼働中GPU利用率として扱わない。
- E1 Encoder＋LSTM（h蒸留）・ConvLSTM、seed0・FP16・単GPU/条件、smoke各99成功更新。
  DSEC common train35、448×640、joined Random4+Stream4、clip8、予定6,336frameをGPU0へ、
  M3ED common train3、352×640、joined Random2+Stream2、clip16、予定6,336frameをGPU1へ起動。
  統計rootは`outputs/stage1_joined_baseline_full_20261107`、新smoke rootは`outputs/stage1_temporal_smoke_20261115`。
  貼付commandに`--skip-preflight`はなく、既存executeはpreflight成功後にworkerを起動するため、server preflight通過と判断。
  個別テスト結果/通過件数は今回未受領。
- `[stage1] complete: m3ed_E1_convlstm_w1`まで受領。これは子処理exit0と
  `m3ed_E1_convlstm_w1/checkpoints/step_00000099.pt`の非空存在確認後の表示で、M3ED smokeの成功証拠。
  学習loss・実入力frame数/overflow回数・所要時間・VRAM量は今回未受領。
  DSECは起動表示があるがcompleteがまだなく、smoke完了は未確認。失敗/Traceback/OOM表示はない。
- 貼付末尾はsmoke段階。両datasetのsmoke成功後、親終了と`&&`により
  `outputs/stage1_temporal_full_20261115`の各99,999更新へ自動で進む構成。
  full開始/完了・新しいSemantic/Depthスコアはまだ未確認。
  このまま継続し、必要なら別terminalでsmoke rootの`logs/dsec_E1_convlstm_w1.log`をtailして更新を確認する。
  同じ起動コマンドの追加実行・中断・recipe変更は行わない。

## 88. Semantic・Depth全20評価の研究上の考察（2026-11-16、再解析）

- 対象は§85の2dataset×2task×5条件＝20評価。新しい学習/推論/スコア受領ではない。
  正本`docs/evaluation_records/20261115_semantic_depth_activity_metrics.json`から数値差を再計算した。
  各条件はseed0の単一試行であり、20件を独立20seedの再現性検証とは扱わない。

### Semantic：低活動群でのE1の優位は仮説と整合する

E1 Encoder＋LSTM（h蒸留）のE0 Encoder（z蒸留）比mIoU差は、
DSEC全体+0.757235ポイント/Q1+1.002973ポイント、M3ED全体+1.980971ポイント/Q1+3.708084ポイント。
両datasetともQ1→Q5へ改善幅が単調に縮むため、イベント観測が少ない条件で時間表現が役立つという仮説と整合する。
ただしE0→E1では時間モデルの追加、蒸留先z→h、下流readout z→hが同時に変わる。
従って「過去stateの保持だけが改善を生んだ」とは断定できない。
M3EDはInternImage疑似ラベルへの一致を測っており、人手GTで同じ改善が出るとは未確認。
またM3ED Q1のクラス差はsidewalk+21.069594、car+8.175554、road+5.364846ポイントに対しperson−3.463261ポイントで、一律のクラス改善ではない。

### Depth：低活動への利益はdataset依存

DSEC E1は全群でMAE/AbsRelが良いが、E0比MAE改善率はQ1の3.018%よりQ5の5.935%が大きい。
M3ED E1はQ2〜Q5でMAEが改善する一方、Q1は4.664813→5.119266m（9.742%悪化）。
Semanticの低活動優位を、そのままDepthへ一般化することはできない。

E0のDepth MAE自体もDSECではQ1 2.264666→Q5 3.243370mと上昇し、
M3EDではQ1 4.664813→Q5 2.975593mと低下する。活動量と難易度の対応はdataset依存である。
M3ED公開valではQ1に約48.4%のframeが入り、境界fit用train poolの約20%に比べ低活動域が多い。
これは参照poolと評価poolの活動率分布の差であり、Hybrid samplerでの実提示割合を直接測ったものではない。
距離分布、系列/物体構成、有効GT点密度の影響を分けるには追加分析が必要。

時間表現がSemanticの分類境界を安定化する一方で、Depthの局所的な距離精度を十分に保たない可能性はある。
Patchwise LSTMは固定patch位置に状態を保持するため、動きに対して古い特徴が混入する可能性もあるが、
今回の集計は時間平滑化・状態の位置ずれ・失敗物体の軌跡を測っていない。いずれも原因を断定する説明ではなく仮説とする。

### E2：現行の等重みz蒸留追加が有益という証拠はない

E2 Encoder＋LSTM（z+h蒸留）はE1と同じLSTM/h readoutにz objectiveを追加した条件。
E2−E1の全体mIoUはDSEC−0.363695ポイント、M3ED−1.413083ポイントで、pooled MAEも両datasetで悪い。
この学習予算・重み付けでは、z/h両方を同時に合わせることが下流性能を高めるという単純な期待は支持されない。
ただしDSEC pooled RMSEはE2がE1より約0.001081m良い等、誤差特性の全てが一様に悪化したわけではない。
「z/hの勾配競合」「encoderの瞬間情報への偏り」は候補であり、追加lossによる全体の勾配規模やclip頻度の変化もあり得る。
loss別勾配や比率を未計測のため原因を断定せず、z蒸留一般が不要とも結論しない。

### DDP：結果はtask依存で、更新規則も異なる

M3ED SemanticのE1単GPU38.700944%対旧型DDP38.642950%の差は0.057994ポイントに留まる。
新型DDPはM3ED Depthのpooled指標を改善するが、SemanticやDSECを一貫して改善しない。
同じ予定frame予算でも、3GPU版はglobal batchが3倍、成功更新数99,999→33,333、Stream担当/提示順も変わる。
したがって「DDPそのものが悪い/良い」という因果的説明や、GPU台数だけの精度比較にはしない。
単一seedで小差の優劣を強く主張せず、学習方式による下流特性の違いとして報告する。

### 集計：M3EDの順位反転は重要な結果

| E0比のMAE改善率（正が改善） | pooled | frame等重み平均 |
|---|---:|---:|
| E1 Encoder＋LSTM（h蒸留） | +1.660% | −5.697% |
| E1 Encoder＋LSTM（h蒸留）・新型DDP | +4.910% | −1.063% |

pooledは有効画素の多いframeが重く、frame平均は各frameを等しく扱う。
M3ED Q1はframe48.386%・有効画素28.590%のため、低活動群での悪化はpooled全体では相対的に小さく現れる。
MAEでも反転すること、§85の厳密な加重分解と整合することから、SqRelの分母差や計算ミスだけの問題ではない。
各モデルは同一GT/support hashで比較されているので、Q1内のモデル差を条件間mask差へ帰属することもできない。
有効画素の精度と、時刻を等重みとした性能は異なる評価対象であり、両方を報告する。
結果を見て有利な集計だけを選ばず、head選択規則も従来のpooled MAEから変更しない。

### 次の比較で確認すること

ConvLSTM比較では、Semantic Q1の改善を維持しつつ、M3ED Depth Q1とframe平均の悪化を軽減できるかを見る。
Q2〜Q5だけの改善と最低活動での弱点解消は区別する。ConvLSTMは約8.1倍の時間モデルparameter数を持つため、
改善を空間的な状態遷移だけへ帰属せず、容量・MAC・実測時間も併記する。
記憶保持の機序を検証する候補は同じcheckpoint/headのcontinuous対frame reset、低活動へ移る時系列と物体軌跡の可視化。
追加seedで再現性、系列別/クラス別で構成の偏りを確認する。これらは提案で、今回新しい実験は起動していない。
20評価の報告にあたっては同task/dataset内のhash一致という強みと、単一seed・群ごとの系列/クラス構成差、
DSEC Semantic Q5の78frameという制約を併記する。

## 89. 活動別の連続シーン比較動画の設計・実装（2026-11-16、実データ未生成）

- ユーザーがSemantic/Depth比較動画を希望し、低活動frameだけを抜いて繋ぐのではなく、連続した数秒のsceneを抽出したいと指定。
  活動の基準について「まず既存5分位による画面全体の活動量」と明示回答した。局所ROIや特定物体の活動量とは区別する。
- 新`tools/select_activity_scenes.py`はサーバーのrecords付き活動manifestを`ActivityIndex.load`で検証し、
  train p20以下を低活動、p80超を高活動として、既定10秒窓・各群の時間占有率80%以上・低/高各1sceneを選択する。
  予測/GTスコアは選別に使わず、RGB event intervalとのoverlapで時間重みを計算。
  区間は元入力timestampからの`[start_us,end_us)`、全native入力時刻を残し、混ざった非Q1/Q5 frameも削らない。
  異系列/欠落interval/250ms超gapを跨がず、同系列内の選択sceneは非重複。
  候補不足は明示し、秒数・活動閾値を自動変更しない。この10秒/80%は可視化の既定で、先行研究の確立閾値とは説明しない。
- 新`tools/render_activity_comparison.py`は既評価のE0 Encoder（z蒸留）、E1 Encoder＋LSTM（h蒸留）、
  E2 Encoder＋LSTM（z+h蒸留）を既定として、RGB/GEP/GT/3予測を同期表示する。
  旧新DDPも明示指定可能。ConvLSTMは対応する下流head完成前には含めない。
  seed/split/headは§85のままで追加学習なし、backbone/head SHAとsource geometryを監査する。
  元系列の先頭から全inputでstateを更新し、scene開始でresetしない。prefix/scene間はheadのみ省略する。
  GPUには一モデルずつ載せ、scene内の予測だけを保存する。完了済みDepth一時cacheの再利用は前提にしない。
- 旧visualizerはGT付きsampleを固定fpsへ詰める経路があり、そのままでは実時間の連続動画にならない。
  新実装は全native frameを元PTSでVFR化し、µs time baseとffconcat durationで実時間を保持。
  末尾frameを指定終了時刻まで表示するためendpointに同画像を一枚再掲する。container長は指定秒数+1µs。
  高い入力time baseがx264の不必要なlevel6.2選択へ繋がらないよう、nominal fps20/force-cfr=0をcodecへ渡す。
  元PTSの再標本化ではなく、実FFmpeg/ffprobeで全native PTSが保持されることを確認した。
- GTはexact timestampだけで、欠損frameも入力/予測を飛ばさずGT unavailable/指標N/Aにする。
  DSEC Semanticは表示440×640/入力448×640、Depthはfull480×640、M3EDは両taskとも中央352×640。
  Semantic paletteとDepth表示0–80mは全モデル/時刻で固定。Depth予測の表示clipはframe MAE計算へ適用しない。
  活動曲線/現在rate/群/占有率/元時刻/実経過秒を表示し、CSV・head/source/GT provenance付きmanifestも保存する。
  動画のframe mIoU/MAEは診断値であり、既報全体のpool指標として扱わない。
- 最初の対象はM3ED公開val2系列。同じscene JSONをSemantic/Depthへ共有するが、GT有効時刻の差は欠損として表示する。
  DSECはSemantic公式test3とDepth公開val4が別系列なのでtask別に選び、rendererでも混同を拒否する。
  Stage 1/対象headのtrain系列と選択sceneの交差を避ける。全体活動が低いsceneだけで同一物体の記憶保持を証明したとは扱わない。
- 手順`docs/activity_comparison_videos.md`。予定scene JSONは`outputs/activity_scenes_20261116/m3ed.json`、
  動画rootは`outputs/activity_videos_20261116/{m3ed_semantic,m3ed_depth}`。
  実行場所は`/home/iASL/Arata_repo/EventState`、実source/選択時刻/候補の有無はサーバーで確定する。
  GPU0/1で事前学習中の場合、空き確認できたGPU2を使う手順で、学習停止・自動GPU確保は行わない。
- Macはstdlib23件（選択11・時刻12）とCLI/構文を検証。合成PNG→FFmpeg→ffprobeでnative PTS/終了時刻/上書き拒否を確認。
  Torch/Hydra/HDF5/Pillow/NumPyを使うbackendと合成描画/統合テストはサーバー用として追加し、Macでは未実行。
  実データ/GPU推論・完成動画はまだ未確認。既存出力/cacheは削除せず、fresh rootへのみ保存する。
- 比較動画のコード・テスト・新手順書13ファイルをローカルcommit `3bc29b1`へ記録。
  既存の未コミット実験台帳・handoff等はこのcommitへ含めていない。ユーザー自身がpushする方針を維持し、こちらからpushしていない。

## 90. 活動5分位の絶対イベント量と時間的継続の確認（2026-11-16、既受領値の再整理）

- ユーザーが「20%〜100%に加えてイベント数という単位でも知りたい。DSECは比較的多い状態が続き、
  M3EDは少ない/多い差が激しい」と指摘。新しい数値ログや実動画の受領ではない。
  5分位の固定境界を維持し、実RGB区間のevent_count・window_us・event_rate_hzを併記する。
- 根拠は§85の受領全量`docs/evaluation_records/20261115_semantic_depth_activity_metrics.json`。
  seed0・既存5条件、SemanticはDSEC test3/M3ED val2、DepthはDSEC val4/M3ED val2のまま。
  サーバー元出力は`outputs/semantic_depth_activity_20261110/`と
  `outputs/stage2_common_depth_vkitti_20261110/heads/*/stages/activity_continuous.json`。
  今回は新規学習・推論・精度再評価を行っていない。
- train p20/p40/p60/p80はDSECが5.933583/9.054970/12.461568/19.043645、
  M3EDが1.549875/3.296850/5.084100/8.072375百万events/s。
  p80/p20はDSEC3.209468倍、M3ED5.208404倍。相対分布幅の比較であり、時間的変化の強さの測定ではない。

受領済みGT評価frameのevent rate範囲（全5条件で同一、百万events/s）：

| dataset/task | 最小 | 最大 |
| --- | ---: | ---: |
| DSEC Semantic | 1.403451 | 38.030602 |
| DSEC Depth | 1.432246 | 41.963889 |
| M3ED Semantic | 0.000600 | 16.225900 |
| M3ED Depth | 0.000600 | 16.225900 |

- M3EDには600events/sまで落ちる評価frameが含まれ、DSECの最低約140万events/sと絶対量が異なる。
  「M3EDの低活動がより深い」はこの範囲で支持されるが、DSEC高活動の継続やM3EDの急変は未検証。
  極値は収録量・シーン構成にも依存し、速度・センサー性能やLSTM保持機構の因果とはしない。
- countはDSEC rectified480×640、M3ED DAGR 2×2縮小＋rectification後360×640全体。
  `event_rate_hz=event_count×1e6/window_us`。実区間長が異なるため、50ms換算値を実測countとして扱わない。
  DAGRやsensor/cropの差があるためrawイベント数の同条件比較ではない。
- 受領JSONにmanifest recordsはなく、正確な件数分布・連続秒数はローカルから復元できない。
  `tools/summarize_activity_counts.py`でサーバーfull manifestを検証・集計する手順を追加。
  GPU不要、既存群のままtrain/task評価系列のcount/window/rate分布・時間占有率・Q1/Q5連続秒数を保存する。
  連続時間はsequence・欠落区間・250ms超のgapを跨がず、長い入力区間の除外を報告する。
  対象はGT supportではなく全prepared入力区間であり、過去の精度評価frame数とは区別する。
- 予定出力`outputs/activity_counts_20261116/{dsec,m3ed}_{semantic,depth}.json`、
  サーバー手順`docs/semantic_depth_activity.md`。既存出力は保持し、再学習/全量cache再生成/20件再採点は不要。
  併せて動画footerと`frames.csv`へ保存countと実区間長を追加。実データ集計と更新後のGPU動画は未実行。
- Macでstdlib30件（新規集計7・既存scene11・時刻12）、CLI、AST構文、`git diff --check`が通過。
  可変RGB窓でのcount/rate差、時間重み、sequence/gap切断、改変manifest拒否、既存出力保護を確認。
  NumPy/Pillowを使う更新後の描画/CSV統合テストはサーバー用で、Macでは依存を追加せず未実行。

## 91. M3ED低活動Depth動画を受領し、GT欠損と予測品質を確認（2026-11-16）

- ユーザーが`/Users/at/Downloads/today/depth_low.mp4`を提示し、「穴埋めされていないがどう思うか」と質問。
  受領記録`docs/evaluation_records/20261116_m3ed_depth_low_video_review.json`へ元動画SHA256・属性・表示数値を保存。
  元動画3,463,746bytes、H.264/1920×926、container10.000001秒・251frame（末尾再掲frameを含み得る）。
  大きな動画本体はGitへコピーしていない。
- 表示はM3ED `car_urban_day_ucity_small_loop`（現行公開val系列）、low、p00_20、Q1時間100.0%・Q5時間0.0%。
  開始source timestamp412,640,000us。E0 Encoder（z蒸留）、E1 Encoder＋LSTM（h蒸留）、E2 Encoder＋LSTM（z+h蒸留）の3条件。
  seed、run root、実checkpoint SHA、元prediction/GT/CSVは動画から確認できないため未確定。
  従来seed0/current runとの同一性を画像だけで断定しない。
- FFmpegで0/2/5/8/9.8秒付近の5枚を元解像度で抽出して目視。以下は**動画の丸め表示の転記**であり、
  元prediction/GTからの再計算、全10秒平均、既報全体指標ではない。

| 条件 | 0秒 frame MAE[m] | 5秒 frame MAE[m] | 9.8秒 frame MAE[m] |
| --- | ---: | ---: | ---: |
| E0 Encoder（z蒸留） | 3.682 | 4.739 | 4.852 |
| E1 Encoder＋LSTM（h蒸留） | 3.820 | 5.491 | 5.852 |
| E2 Encoder＋LSTM（z+h蒸留） | 3.707 | 4.014 | 4.713 |

- 右上GTの黒はinvalid。下段3モデルにはdenseな色出力があり、「モデル出力が穴のまま」という意味ではない。
  青は凡例上の遠距離で、欠損ではない。予測は空間的に滑らかで、RGBに見える車両・建物の輪郭が弱い。
  RGB構図は5時点でほぼ同じだが、青/緑の遠方領域が変形。確認5時点すべてでE1の表示MAEがE0/E2より大きい。
  LSTMが形状を安定保持できている証拠とは扱わない一方、このselected sceneだけでモデル全体の順位も決めない。
- GTのない領域の正誤は現行指標では確認できない。圧縮動画の黒/色から正確なGT coverageや距離値を復元しない。
  疎なGTはぼやけの原因候補だが、極低活動入力・凍結特徴・head等と切り分けておらず、因果は未確認。
- 提案は現行の公式GT評価/比較recipeを維持し、元`valid_pixels`と有効点の誤差overlayを先に確認すること。
  Depth Anything等によるdense擬似教師は教師信号が変わる別実験として検討し、公式val GTは置き換えない。
  今回は再学習・再推論・GT補完・学習設定変更を起動していない。Macで軽量な動画属性/抽出/目視/JSON検証だけを実施。

## 92. M3ED ConvLSTM worker完了の続報とStage 2先行案（2026-11-17）

- ユーザーが「現在1GPUを使っており、その間に別の作業をしたい」と相談。
  実行中の種類について`temporal_compare_e1_convlstm_h_distill`と回答し、
  DSEC GPU0/M3ED GPU1の割当と`[stage1] complete: m3ed_E1_convlstm_w1`を提示。
  受領記録`docs/evaluation_records/20261117_temporal_m3ed_completion_reported.json`。
- E1 Encoder＋LSTM（h蒸留）・ConvLSTMのM3ED worker完了は受領できた。
  一方、出力root・step・seed・split・checkpoint SHA・training_summaryは未提示。
  既定full計画はseed0/train3/99,999更新だが、今回のログだけでsmoke/fullや本番最終重みを断定しない。
  DSEC継続はユーザーの1GPU報告と割当に基づく解釈で、DSEC completeや現在のGPU process一覧は未受領。
- 次の提案はDSEC Stage 1を継続しつつ、M3ED ConvLSTMのSemantic→Depth Stage 2を空きGPUで先行すること。
  前提は本番`outputs/stage1_temporal_full_20261115/m3ed_E1_convlstm_w1/checkpoints/step_00099999.pt`の確認。
  別rootで起動していた場合は実パスへ変更する。Stage 1完了markerは全dataset分を待つため、親markerをM3ED単独の必須条件にはしない。
- Semanticは既存`run_common_m3ed_semantic.py`で任意checkpoint/`--features h`を指定でき、コード追加不要。
  既存Patchwise E1の`outputs/stage2_m3ed_semantic_linear_20261109/E1/targets` viewと共通M3ED活動manifestを再利用する。
  train3/val2・352×640・linear384→11・CE・50epoch/batch8/FP16/seed0・同optimizerとcheckpoint選択を維持。
  新cache予定`/home/iASL/Arata_repo/dataset/downstream_scratch/stage2_m3ed_semantic_convlstm_20261117`、
  新head予定`outputs/stage2_m3ed_semantic_convlstm_20261117/h/`。実行コマンドは`docs/temporal_comparison.md`に追加。
- 当初の空きGPU活用候補だった同一head continuous/reset診断やGT coverage可視化は、主比較を支える追加診断として残す。
  新しいGT補完や学習条件を同時に加えず、まず完了済M3EDの方式比較を得る。
  過去のCPU/I/O競合を踏まえ、最初はStage1＋Semanticの2ジョブを提案。今回、サーバー実行・新精度値はない。

## 93. ConvLSTM両Stage 1とM3ED Semanticの終了ログを受領（2026-11-17）

- ユーザーがDSEC/M3ED双方の`[stage1] complete`と、M3ED Semanticのepoch49および後続の条件名付き
  validation100%→shellプロンプト復帰を提示。例外表示なし。
  受領全数値は`docs/evaluation_records/20261117_temporal_stage1_and_m3ed_semantic_completion_reported.json`へ保存。
- 条件はE1 Encoder＋LSTM（h蒸留）・ConvLSTM。前回提示コマンドのrecipeはseed0、M3ED common Semantic
  train3/public val2（InternImage疑似11class）、凍結h＋linear384→11、CE、50epoch。
  本番Stage1の期待splitはDSEC35/M3ED3だが、今回の貼付にはresolved config/更新数/checkpoint SHAがないため、
  実seed・Stage1更新数・保存先を独立に再確認できたという意味ではない。
  Stage1 completeはworker終了code0と当該planの最終checkpoint非空の確認後に出る。smoke/full識別は保存plan/checkpointを確認する。
- epochは0始まりなので`49`は50epoch目。受領した**最終epoch**のvalidation値：

| 指標 | 値 |
| --- | ---: |
| mIoU | 38.584630% |
| pixel accuracy | 74.119175% |
| mean class accuracy | 49.409771% |
| evaluated pixels | 5,079,348,727 |
| train CE / total loss | 0.2114542203 |
| train Dice loss | 0（無効） |
| LR | 2e-6 |

- 最終epoch validationは3328batch・5:24、続く条件名付き評価は3328batch・26:35。
  現行runnerの後者は`best.pt`を再評価して全体/活動群JSONを書き、最後に親`_SUCCESS`を作る処理。
  新たな学習epochではない。正常終了を強く支持するが、markerと保存best/activity値そのものはまだ未受領。
- 前回コマンドの期待出力は`outputs/stage2_m3ed_semantic_convlstm_20261117/`、
  `h/validation_metrics.json`（best更新時のepoch/mIoU）、`h/activity_groups.json`（bestの全体/Q1〜Q5）。
  旧Patchwise E1のbest全体mIoUは38.700944%。今回のlast epochとの差−0.116314ポイントを
  ConvLSTMの最終的な優劣とは扱わない。正式比較ではbest評価と群別support/各種hashを回収する。
- 次はGPUを使わず保存JSON/markerを確認。その後、既存手順のDSEC SemanticとM3ED Depthを別GPU・新規rootで進める候補。
  DSEC Semanticは既存wrapperで6/2開発→train8refit→公式test3、活動5分位は後続evaluatorで追加できる。
  M3ED Depthは既存target index/統計と同じ4段readout・VKITTI初期化DPT・log-L1・50epochを維持する。
  今回、追加のサーバー学習・推論・GT補完をこちらから起動した事実はない。

## 94. M3ED Semantic ConvLSTMの採用bestと活動5分位：Patchwiseとの比較（2026-11-17）

- ユーザーが保存JSONを読んだ出力を提示。E1 Encoder＋LSTM（h蒸留）・ConvLSTM、採用epoch20、
  best全体mIoU38.601202%とQ1〜Q5のmIoU/frame/valid pixelsを受領。
  受領値・既存Patchwiseとの差・support監査は`docs/evaluation_records/20261117_m3ed_semantic_convlstm_activity_best.json`。
- 前回コマンドのrecipeはseed0、M3ED common Semantic train3/public val2・InternImage疑似11class、
  352×640・backbone凍結・h384ch＋linear head・通常CE、50epoch予算でval最良選択。
  期待出力は`outputs/stage2_m3ed_semantic_convlstm_20261117/h/activity_groups.json`、
  最良epochの元は同rootの`validation_metrics.json`。採用20は1始まりであり、予算を20epochへ変えた実験ではない。
  今回resolved config、checkpoint SHA、sample/GT/活動割当/support hash、親_SUCCESSの値は未提示。
- Patchwise正本は§85の`docs/evaluation_records/20261115_semantic_depth_activity_metrics.json`内`m3ed_E1`。
  差はConvLSTM−Patchwise、単位はmIoUのパーセントポイント。新値はユーザーの%小数6桁の精度を維持する。

| 活動群 | E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM [%] | E1 Encoder＋LSTM（h蒸留）・ConvLSTM [%] | 差 [pt] |
| --- | ---: | ---: | ---: |
| 全体 | 38.700944 | 38.601202 | −0.099742 |
| Q1（下位20%） | 29.109403 | 27.977294 | −1.132109 |
| Q2 | 49.157411 | 48.956439 | −0.200972 |
| Q3 | 51.422810 | 51.017531 | −0.405279 |
| Q4 | 49.702573 | 49.599986 | −0.102587 |
| Q5（上位20%） | 47.394163 | 47.709706 | ＋0.315543 |

- 全体と全5群のframe数・valid pixelsがPatchwiseと一致。全体26,617frame/5,079,348,727画素、
  群別frameは12,882/2,516/3,022/4,602/3,595、画素は2,458,284,942/480,130,796/576,691,282/878,204,262/686,037,445。
  群別合計も全体と一致する。件数一致だけでsample/GT identityまで独立確認したとはしない。
- このM3ED Semantic結果では、全体は近い一方、目的の低活動Q1はPatchwiseが1.132109pt高い。
  ConvLSTMはQ5で0.315543pt高い。空間混合を加えたことによる低活動改善は今回は確認できない。
  各群mIoUは群内混同行列から算出するため、群mIoUのframe加重平均で全体を再構成・差分分解しない。
- 時間モデル＋出力projectionのparameter数はPatchwise1,330,560、ConvLSTM10,766,208（約8.09倍、§86/手順書）。
  この追加容量による全体/Q1の利益は今回得られていない。ただし総モデル容量や実測latencyが8倍という意味ではない。
  単一seed・M3ED Semanticだけで一般的優位性・有意差・記憶保持機構の因果を主張しない。
- 次は同条件でDSEC SemanticとM3ED Depthを進め、その後DSEC Depthも揃える。
  今回Macはstdlibによる差分計算・support整合確認だけを実施し、サーバー再学習・再評価は起動していない。

## 95. 残り3ジョブの空きGPU並列launcherとサーバー手順（2026-11-17、未実行）

- ユーザーがDSEC Semantic・M3ED Depth・DSEC Depthの残り3ジョブを、空いているGPUで並列に進めたいと明示。
  `tools/run_temporal_downstream.py`とSemantic helperを追加し、既存下流CLI/runnerへ接続した。
  既完了M3ED Semanticは再学習・上書きしない。新しい精度結果やサーバー実行の受領ではない。
- 条件はE1 Encoder＋LSTM（h蒸留）・ConvLSTM、seed0、本番Stage1 step99999を凍結。
  DSEC Semanticは既存Patchwise E1 final/config.jsonからラベルrootとrecipeを確認し、
  6/2開発50epoch→最良epoch数でtrain8再学習→公式test3＋共通活動5分位。
  Depthは旧runのdataset別train/val indexと共通train統計を再利用し、4段readout・VKITTI初期化DPT、
  log-L1・50epoch/batch4/FP32・val pooled MAE選択を維持。pooled/F³式frame平均と全活動群を同じheadで評価する。
  DSECは公開val視差評価も実行するが、公式test uploadは起動しない。
- `--gpus 0,1,2 --preflight`は読取確認のみ、`--execute`が実行。指定GPUのcompute processをnvidia-smiで確認し、
  busyを除外、空き数とscratch合計予約に応じて最大3並列または待機する。GPU照会失敗や空き0台なら学習前に停止。
  worker開始直前も空きを確認し、物理GPU IDをSemantic wrapperへ正しく継承する。
  OMP/MKL/OpenBLAS/NumExprのthread1で過去のCPU過剰使用を抑えるが、実速度/I/O競合はサーバーで確認する。
- preflightでは旧protocol/GT/統計/sourceを確認し、元GT hashと入力hashを記録する。
  Depthで最初RGB timestampだけを合法skipする従来仕様も維持。
  workerは実checkpointのConvLSTM最終段1層/384ch/h-only/seed0/full99999を確認する。
  新規output/cacheのみ許可し、親lockを重い子処理まで継承。中断・失敗時の成果物は保持して停止する。
- 予定出力`outputs/stage2_temporal_remaining_20261117/`、集約`summary.json`、`logs/`、
  Semantic `dsec_semantic/`、Depth `heads/{dsec,m3ed}_E1_convlstm/stages/`。
  既存GT indexを新runの`targets/`へコピーし、元runのhead/reportを変更しない。
  手順`docs/temporal_remaining_jobs.md`。ユーザー自身のpush後、サーバーでpull→preflight→executeする。
- Macのstdlib52件（新規launcher/helper22、既存scheduler18、既存Stage1 planner12）・CLI/AST/diff確認通過。
  合成fixtureでbusy GPU除外、初回RGBだけの合法skip、protocol/GT/入力改変拒否、lock FD継承、
  容量不足・既存出力保護、両workerへのdispatchとsummary作成を確認した。
  実GT/HDF5、実checkpoint metadata、CUDA/GPU実行はサーバー未確認。Macで依存追加や重い学習はしていない。
- 起動コード・テスト・新手順書5ファイルをローカルcommit `cc73a0a`へ保存。
  既存の未コミット実験記録・handoff等はこのcode commitへ混ぜていない。pushはユーザー自身が行う。

## 96. 残り3ジョブのサーバー並列起動とDSEC Semantic完了を受領（2026-11-18）

- ユーザーが長いサーバーログを提示。原文`docs/evaluation_records/20261118_temporal_remaining_progress_received.log`はGit非管理で保存し、
  解析記録`docs/evaluation_records/20261118_temporal_remaining_progress.json`に元添付SHA256・起動条件・各job状態を記録。
  今回の実行場所は`/home/iASL/Arata_repo/EventState`、mainはbdd081f→5fb08a9へfast-forward。
- 添付にはStage1のsmoke各99更新と、続くfull各99,999更新の起動引数・両dataset completeが含まれる。
  本番出力は`outputs/stage1_temporal_full_20261115/{dsec,m3ed}_E1_convlstm_w1/`。
  E1 Encoder＋LSTM（h蒸留）・ConvLSTM、seed0、単GPU、DSEC common train35/clip8/batch8、M3ED common train3/clip16/batch4。
  h蒸留・LR1e-4・FP16・勾配蓄積1・validation無効・augmentation/activity mask/event dropout無効を起動引数で確認。
  これで従来のcomplete行だけでは不明だったsmoke/full識別は解消。
  completeは終了code0と最終非空checkpoint確認後の表示だが、training_summaryと実重みSHAの原本は今回未受領。
- M3ED Semanticは保存親marker=True、best採用epoch20、mIoU38.601202%を再確認。全体/5群数値は§94と同じで、追加実験ではない。
- 残り3ジョブのpreflightは26,548file、idle GPU0/1/2、scratch空き983.4GiB、同時実行可能3/3。
  続くexecuteでも再確認してから3workerを開始。2回のpreflight表示は仕様上の確認であり、二重学習ではない。
  全job条件はE1 Encoder＋LSTM（h蒸留）・ConvLSTM、launcher固定seed0・既存split/GT/loss/予算。

| GPU | job | split・処理 | 予約 | 貼付末尾の状態 |
| --- | --- | --- | ---: | --- |
| 0 | DSEC Semantic：E1 Encoder＋LSTM（h蒸留）・ConvLSTM | 開発6/2→train8 refit→公式test3/活動5分位 | 9.8GiB | completed |
| 1 | M3ED Depth：E1 Encoder＋LSTM（h蒸留）・ConvLSTM | train3/public val2、4段特徴→DPT | 119.2GiB | train/val抽出完了、head学習起動 |
| 2 | DSEC Depth：E1 Encoder＋LSTM（h蒸留）・ConvLSTM | train37/public val4、4段特徴→DPT | 99.6GiB | train/val抽出完了、head学習起動 |

- run rootは`outputs/stage2_temporal_remaining_20261117/`、各job logは同rootの`logs/`。
  DSEC Semanticのcompletedはphase更新とworker終了0/result存在確認の2回表示で、再実行ではない。
  このrunで実データの特徴抽出、Semanticのhead学習・refit・test/群別評価まで進んだことを確認。
  DepthのDPT学習は起動段階まで確認できるが、epoch数・学習速度・終了・新スコアは貼付にないため断定しない。
- 例外・worker failure表示はない。親summary.json/_SUCCESSは全3本成功後に生成するので、Depth進行中に存在しなくても正常。
  最新実機の状態をこちらから照会したわけではなく、以上は受領ログ末尾時点の状態である。
- 次は起動コマンドを再実行せず、Depth2本を継続し、完成済み`dsec_semantic/activity_test.json`または`result.json`をCPUで回収する。
  DSEC Semanticの新mIoU/活動5群・hash、Depth両datasetの新精度はまだ未受領。

## 97. DSEC Semantic ConvLSTMの公式test・活動5分位を受領（2026-11-18）

- ユーザーが`dsec_semantic/activity_test.json`のCPU回収出力を提示。正常完了marker=True、
  E1 Encoder＋LSTM（h蒸留）・ConvLSTM、全体mIoU60.594520%と活動5群のmIoU/frame/valid pixelsを受領。
  受領・差分・support監査は`docs/evaluation_records/20261118_dsec_semantic_convlstm_activity_best.json`。
- 実出力は`/home/iASL/Arata_repo/EventState/outputs/stage2_temporal_remaining_20261117/dsec_semantic/activity_test.json`。
  先のlauncher固定recipeはseed0、凍結h384ch＋linear11class・CE・FP16、開発6/2で50epoch→最良epoch数をtrain8でrefit→公式test3。
  Stage1はfull99999・ConvLSTM E1 h蒸留をworkerで確認している。新しい条件やGT補完は加えていない。
  今回の貼付には開発採用epoch、実refit epoch数、元config、head/backbone SHA、sample/GT/割当/support hashは含まれない。
- 比較正本は§85の`docs/evaluation_records/20261115_semantic_depth_activity_metrics.json`内`semantic/dsec_E1`。
  新値はユーザーの%小数6桁を維持。差はConvLSTM−Patchwise、単位はmIoUのパーセントポイント。

| 活動群 | E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM [%] | E1 Encoder＋LSTM（h蒸留）・ConvLSTM [%] | 差 [pt] |
| --- | ---: | ---: | ---: |
| 全体 | 60.482540 | 60.594520 | ＋0.111980 |
| Q1（下位20%） | 56.253054 | 56.643935 | ＋0.390881 |
| Q2 | 61.818061 | 61.687456 | −0.130605 |
| Q3 | 63.319907 | 63.449806 | ＋0.129899 |
| Q4 | 57.325604 | 57.528801 | ＋0.203197 |
| Q5（上位20%） | 51.467778 | 51.220218 | −0.247560 |

- 全体2,806frame/790,169,600画素、群frame817/823/620/468/78、
  群画素230,067,200/231,756,800/174,592,000/131,788,800/21,964,800。
  全体/全群がPatchwiseと一致し、群合計も全体と一致。件数一致をhash/identityの独立確認とはしない。

両SemanticのConvLSTM−Patchwise差（pt）：

| dataset | 全体 | Q1 | Q5 |
| --- | ---: | ---: | ---: |
| DSEC | ＋0.111980 | ＋0.390881 | −0.247560 |
| M3ED | −0.099742 | −1.132109 | ＋0.315543 |

- DSECはConvLSTMが全体/Q1で微増、M3EDではPatchwiseが高い。最高活動Q5の優劣も逆になる。
  この単一seedでは両dataset全体の差は約0.1ptと小さく、ConvLSTMによる一律の低活動改善は確認できない。
  有意差・統計的同等性・普遍的方式優位・記憶機序の因果は主張しない。DSEC Q5は78frameに限られる。
  群mIoUは群内混同行列から計算するため、群mIoUをframe加重平均して全体の差を説明しない。
- ConvLSTM Semanticは両datasetの比較数値が揃った。残りはDSEC/M3ED Depthの2ジョブ。
  Depthの最後の受領状態は§96のhead学習移行で、今回Depth完了/新精度はまだ未提示。
  Macではstdlibで数値・support整合を確認し、サーバー再学習・再評価は起動していない。

## 98. 残り3ジョブすべての最終Completedを受領（2026-11-18）

- ユーザーが`Completed: /home/iASL/Arata_repo/EventState/outputs/stage2_temporal_remaining_20261117/summary.json`を提示。
  受領記録`docs/evaluation_records/20261118_temporal_remaining_completed.json`。
- 現行launcherは`run_parallel`で全workerの終了0とresult存在を確認した後、summary.jsonを保存し、
  親_SUCCESSを書いてからCompletedを表示する。したがって残り3ジョブと追加評価の正常終了を確認できる。
  これは報告行と実装順序に基づく判断であり、summary内容とmarkerをこちらがサーバーで直接読んだという意味ではない。
- 条件はE1 Encoder＋LSTM（h蒸留）・ConvLSTM、seed0、凍結本番Stage1、従来と同じ下流recipe。
  DSEC Semanticの開発6/2→train8 refit→公式test3/活動5分位、M3ED Depth train3/val2、DSEC Depth train37/val4の
  head学習・全体/活動5分位・pooled/F³式frame平均まで終了。DSEC公開val視差評価も成功に含まれる。
  出力rootは`outputs/stage2_temporal_remaining_20261117/`、Depth原本は
  `heads/{dsec,m3ed}_E1_convlstm/stages/activity_continuous.json`。
- 既済M3ED Semanticも合わせ、今回のPatchwise LSTM対ConvLSTM比較用の学習・評価実行はすべて終了。
  Semantic値は§94/97を既受領だが、今回のメッセージに新しいDepth数値はない。
  DepthのMAE/RMSE/AbsRel等、F³式frame平均、活動5群、support/identity hashes、DSEC視差MAEは数値回収待ち。
- 次は保存JSONをGPUなしで読み、既存Patchwise E1との4組（2dataset×2task）の比較をまとめる。
  数値を回収するための再学習・特徴再抽出・再推論は行わない。

## 99. ConvLSTM Depth全量・同一性監査とSemanticを合わせた種類比較の総括（2026-11-18）

- ユーザーが正常完了marker=TrueとDepth2件の回収JSONを提示。全量は
  `docs/evaluation_records/20261118_temporal_depth_convlstm_metrics.json`、原文同日の`temporal_depth_convlstm_received.log`はGit非管理。
  差分/6hash/support/群再集計の監査は`docs/evaluation_records/20261118_temporal_comparison_audit.json`。
  総括表・全指標・5群の両集計は`docs/temporal_comparison_results_20261118.md`。
- 条件はE1 Encoder＋LSTM（h蒸留）・ConvLSTM、seed0、frozen full99999 Stage1、既存4段readout。
  DepthはVKITTI初期化DPT、log-L1、50epoch/batch4/FP32、0.1<GT≤80m、val pooled MAE最良選択。
  DSEC train37/public val4、M3ED train3/public val2。旧Patchwise E1とGT/入力窓/解像度/統計/下流recipeを維持。
  新出力は`outputs/stage2_temporal_remaining_20261117/heads/{dsec,m3ed}_E1_convlstm/stages/activity_continuous.json`。
  両Depth headの採用epochは8。train_dense_probe.pyはepoch+1を保存するため、ここは1始まり。

### 主比較：Depth全体（誤差は低い方がよい）

差の相対率は `(ConvLSTM / Patchwise − 1) × 100`。負が誤差改善。

| dataset/指標 | E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM | E1 Encoder＋LSTM（h蒸留）・ConvLSTM | 誤差変化 |
| --- | ---: | ---: | ---: |
| DSEC pooled MAE[m] | 2.445824 | 2.487786 | ＋1.716% |
| DSEC pooled RMSE[m] | 4.088795 | 4.162017 | ＋1.791% |
| DSEC AbsRel | 0.104564 | 0.106697 | ＋2.040% |
| DSEC frame平均 MAE[m] | 2.590480 | 2.641458 | ＋1.968% |
| DSEC 公開val視差MAE[px] | 1.870813 | 1.888776 | ＋0.960% |
| M3ED pooled MAE[m] | 3.678082 | 3.318846 | −9.767% |
| M3ED pooled RMSE[m] | 6.766504 | 6.236755 | −7.829% |
| M3ED AbsRel | 0.215305 | 0.189963 | −11.770% |
| M3ED frame平均 MAE[m] | 4.121049 | 3.716064 | −9.827% |

### 全活動5群のpooled MAE[m]

| 群 | DSEC Patchwise | DSEC ConvLSTM | M3ED Patchwise | M3ED ConvLSTM |
| --- | ---: | ---: | ---: | ---: |
| Q1 | 2.196312 | 2.246397 | 5.119266 | 4.563695 |
| Q2 | 2.263113 | 2.288793 | 3.611621 | 3.437420 |
| Q3 | 2.413834 | 2.415825 | 3.152041 | 2.868305 |
| Q4 | 2.687870 | 2.777262 | 3.026193 | 2.701145 |
| Q5 | 3.050876 | 3.143762 | 2.798025 | 2.502655 |

- 表の両方式はいずれもE1 Encoder＋LSTM（h蒸留）。DSECは全5群でMAE悪化、M3EDは全5群で改善。
  frame平均MAEでも全5群が同じ方向。M3ED Q1のE1比改善はpooled10.853%、frame平均10.888%。
- DSECは全体/各群の主指標でPatchwiseが有利。M3ED全体では新ConvLSTMが旧E0/E1/E2/旧DDP/新DDPの全報告指標を上回る。
  旧最良に対してもpooled MAEは新DDP3.556542m→3.318846m（6.683%改善）、
  frame平均MAEはE0 3.898916m→3.716064m（4.690%改善）。
- ただしM3ED Q1をE0 Encoder（z蒸留）と比べると、pooled MAEは4.664813m→4.563695mで2.168%改善する一方、
  frame平均は4.659016m→4.755376mで2.068%悪化。低活動の問題が全面的に解消したとはしない。
  主比較のPatchwise E1に対しては両集計で改善している。E0比較では蒸留先/readoutも違うため構造だけの因果とはしない。

### 同一性・集計の監査

- Depth両datasetのmanifest/sample/活動割当/validity support/sample＋GT/validity maskの6hashが旧Patchwise E1と完全一致。
  全体と全5群のframe/valid frame/割合/有効画素/系列数/系列別frame/rate min-maxも一致。
  DSEC全体2,975frame・158,944,430画素、M3ED26,611frame・276,482,385画素。
  新protocol SHAは現repoのds_f3 digestと一致。全群status=ok、群support合計がallと一致する。
- 群から全体を再構成して整合。pooledは画素重み、RMSE系は二乗してから集計、frame平均はframe数重み。
  最大絶対差はDSEC約2.7e-15/M3ED約3.3e-14で浮動小数点範囲。
  受領hash/指標間の照合であり、元GTやpredictionをこちらがサーバーから独立再計算したわけではない。
  旧20件抽出recordにhead/backbone SHAはないため、新旧のモデルSHA差をこの正本だけで確認したとも言わない。
- pooled SqRelは誤差²/GT、F³式frame SqRelは誤差²/GT²であり、同じ式の重み変更だけとして説明しない。
  F³式追加指標は入力・学習・サンプル条件まで原論文と同一という意味ではない。DSEC視差も公開val値であり公式test提出値ではない。

### 4組の比較が揃った時点の結論

- SemanticはDSEC＋0.111980pt/M3ED−0.099742ptと微差、DepthはDSEC悪化/M3ED改善でdataset/task依存。
  時間部＋出力projection約8.09倍のConvLSTMが一律に有利とは結論しない。
  単一seedで有意差・統計的同等性・普遍的優位・記憶機序の因果は主張しない。
- 今回のPatchwise対ConvLSTMの学習・追加評価・数値整理は完了。
  次の研究段階は既定のLSTM配置比較だが、方式選択を全task共通の勝者があるかのように扱わない。
  今回Macはstdlib解析・hash/集計整合確認のみで、新規学習・再推論・依存追加は行っていない。

## 100. LSTM配置6条件のStage 1からSemanticへの移行報告（2026-11-22）

- `sig-gpu5` で `--placement-suite --phase baseline --gpus 0,1,2 --seed 0` を使い、smoke → 本学習 → `--gpu 0` のSemanticを `bash -e` で順次起動。ユーザーから、下流段階に到達しGPU 0を使用中との報告。起動時の親PIDは564753、ログは `outputs/placement_20261118.log`。
- 対象はE1 Encoder＋LSTM（h蒸留）・Patchwise LSTMの3層後、6層後、9層後、9＋12層後、6＋9＋12層後、3＋6＋9＋12層後の6配置。DSEC共通train35、M3ED共通train3。smokeは各99更新、本学習は各99,999更新。出力は `outputs/stage1_placement_smoke_20261118` と `outputs/stage1_placement_full_20261118`。
- 起動スクリプトとユーザー報告に基づく段階判定。Stage 1は両データセット・全6配置の最終checkpointの存在を確認してから次の段階に進む。個別checkpointのSHAや各ジョブの完了ログは受領していない。
- Semantic出力は `outputs/stage2_placement_semantic_20261118`。DSECは開発6/2→全8でrefit→公式test3、M3EDはtrain3/公開val2。実行中の条件名、完了件数、mIoUは未受領。

## 101. 配置6条件のSemantic全12ジョブ完了（2026-11-23）

ユーザーが `Completed 12 requested Semantic jobs: /home/iASL/Arata_repo/EventState/outputs/stage2_placement_semantic_20261118/summary.json` を報告。§100の6配置すべてでDSEC公式testとM3ED公開valの評価が終了した。seed 0、凍結したStage 1の最終重み（99,999更新）、特徴 `h`。DSECは6系列で学習・2系列でepoch選択後、全8系列で再学習し公式test 3系列を採点。M3EDは3系列で学習し、公開val 2系列で最良headを選択・採点。各評価の全体と活動5群のmIoUは同じsummaryの `semantic` に集約される。

- `m3ed_E1_b3_6_9_12` E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM（3・6・9・12層後）の最良headの公開val全体mIoUは **29.519%**（ログ表示精度）。同一splitの既存対照E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM（12層後）の38.700944%に対し、約9.18ポイント低い。
- 同じ条件のepoch 49（50/50）の学習ログはtrain CE 0.21728296364642163、val mIoU 0.29497959547329394、mean class accuracy 0.4063899942459729、pixel accuracy 0.6671723106913978、評価5,079,348,727画素。最良headの採用epoch・mIoUの未丸め値、他11件のスコアは今回の貼付範囲外。
- 前回の種類比較のDepthは両データセットで完了済み（§99）。今回の6配置のDepthは§100の起動対象外。DSEC Detection 9条件は別run `outputs/stage2_placement_detection_20261122`。val・testの完了印と集計は今回未受領。

同日、上記Detection（seed 0、公式train 41／val 6／test 13系列）の状態確認コマンドの出力を受領。val・testとも「0/9 条件, 完了印=False」。このコマンドは集計ファイルが見つからない場合にも0件を表示する。実際のファイル名・親ログ・プロセス・条件別ログは未受領。新たなmAPや終了原因は確定していない。

続く `sig-gpu5` での確認では、ランチャー検索は該当なし、既定の `outputs/stage2_placement_detection_20261122` はディレクトリとして見つからず、`outputs/dsec_detection_20261122.log` もファイルとして見つからなかった。従来の起動手順はPythonの開始前に親ログを開く。既定の場所に学習開始や異常終了を示す記録はなく、計算済みのDetection条件数・mAPは引き続き不明。

2026-11-24に同じDSEC Detectionの学習・評価の終了報告、続いてval・test各9条件の集計値と完了印を受領。全結果は§105に記録した。

## 102. Patchwise LSTMの配置とSemantic mIoU（2026-11-23）

§101で完了を確認した全12ジョブについて、ユーザーが `sig-gpu5` の `/home/iASL/Arata_repo/EventState/outputs/stage2_placement_semantic_20261118/summary.json` から出力した集計表を受領した。各表は新規6配置と既存の12層後の対照を含む。全行がE1 Encoder＋LSTM（h蒸留）・Patchwise LSTM。条件名の数字はLSTMを置くViTブロックの番号で、各ブロックの直後に1個ずつ挿入する。

seed 0、共通Stage 1（DSEC train35、M3ED train3、各99,999更新）の最終重みを凍結し、最終特徴 `h` でSemantic headを学習した。DSECは6系列で学習・2系列でepoch選択後、全8系列で再学習し公式test 3系列を評価。M3EDは3系列で学習し、公開val 2系列の疑似ラベルで最良headを選択・評価。条件別の設定は [配置実験の手順](lstm_placement_semantic.md) を参照。

全体とQ1〜Q5はmIoU（%）。Q1が最低活動、Q5が最高活動で、境界は各データセットのStage 1訓練系列のイベント発生率から決めた。差は元の集計値で計算した全体mIoUのポイント差。表は受領精度（全体と差は小数3桁、分位は小数2桁）で記載した。

![DSEC・M3EDにおける各配置と12層後のみのmIoU差。全体およびイベント活動量5群別。](evaluation_records/20261123_semantic_placement_activity.png)

### DSEC公式test

| 条件ID・LSTM配置 | 全体 | 12層後との差（pt） | Q1 | Q2 | Q3 | Q4 | Q5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E1` 12層後 | 60.483 | +0.000 | 56.25 | 61.82 | 63.32 | 57.33 | 51.47 |
| `E1_b3` 3層後 | 51.218 | -9.265 | 47.70 | 52.27 | 50.75 | 49.46 | 45.64 |
| `E1_b6` 6層後 | 55.398 | -5.084 | 52.23 | 56.46 | 56.03 | 52.52 | 46.41 |
| `E1_b9` 9層後 | 59.220 | -1.263 | 54.77 | 60.62 | 61.81 | 56.67 | 50.72 |
| `E1_b9_12` 9・12層後 | 59.193 | -1.290 | 55.26 | 60.30 | 61.77 | 56.40 | 50.81 |
| `E1_b6_9_12` 6・9・12層後 | 57.210 | -3.272 | 53.20 | 58.64 | 58.82 | 53.94 | 50.00 |
| `E1_b3_6_9_12` 3・6・9・12層後 | 50.990 | -9.492 | 48.11 | 51.29 | 50.19 | 48.91 | 45.82 |

### M3ED公開val

| 条件ID・LSTM配置 | 全体 | 12層後との差（pt） | Q1 | Q2 | Q3 | Q4 | Q5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E1` 12層後 | 38.701 | +0.000 | 29.11 | 49.16 | 51.42 | 49.70 | 47.39 |
| `E1_b3` 3層後 | 30.963 | -7.738 | 22.54 | 38.09 | 41.05 | 39.95 | 37.37 |
| `E1_b6` 6層後 | 33.855 | -4.846 | 25.17 | 41.92 | 44.81 | 43.32 | 41.30 |
| `E1_b9` 9層後 | 37.523 | -1.178 | 26.93 | 47.66 | 50.36 | 48.54 | 45.92 |
| `E1_b9_12` 9・12層後 | 36.122 | -2.579 | 25.74 | 45.99 | 48.98 | 47.30 | 44.83 |
| `E1_b6_9_12` 6・9・12層後 | 33.006 | -5.695 | 24.69 | 41.59 | 43.26 | 41.40 | 39.03 |
| `E1_b3_6_9_12` 3・6・9・12層後 | 29.519 | -9.182 | 23.37 | 34.78 | 37.77 | 35.44 | 33.76 |

**1個の位置を動かす比較。** 両データセットの全体とQ1〜Q5の各群で、3層後 < 6層後 < 9層後 < 12層後の順。新規6配置の全体首位はともに9層後のみで、12層後のみとの差はDSECで−1.263ポイント、M3EDで−1.178ポイント。

**12層後を残して前段にも追加する比較。** 12 → 9・12 → 6・9・12 → 3・6・9・12の順に、両データセットで全体と活動5群すべてのmIoUが低下した。一方、9層後のみを起点に12層後を加えると、DSECは全体で−0.027ポイントながらQ1で約＋0.49、Q5で約＋0.09ポイント。M3EDの同じ比較は全体−1.401ポイントで、全5群も低下した。DSECのQ5は78フレーム。多段化では挿入位置とパラメータ数がともに変わる。ここでの順位はseed 0の凍結Semantic評価に基づく。

### 多段化と時空間情報の保持をどう解釈するか

最初のLSTMを同じ位置にそろえ、そこから後段を加えた条件間の差を求めた。全行がE1 Encoder＋LSTM（h蒸留）・Patchwise LSTM。数値は上表の表示値から計算した全体mIoUの変化（ポイント）で、各構成は独立に学習している。

| 最初の挿入位置 | 比較した条件と配置 | DSEC公式test | M3ED公開val |
| --- | --- | ---: | ---: |
| 3層後 | `E1_b3` 3 → `E1_b3_6_9_12` 3・6・9・12 | −0.228 | −1.444 |
| 6層後 | `E1_b6` 6 → `E1_b6_9_12` 6・9・12 | ＋1.812 | −0.849 |
| 9層後 | `E1_b9` 9 → `E1_b9_12` 9・12 | −0.027 | −1.401 |

3層後に1個の時点で12層後に1個の対照を9.265／7.738ポイント下回る。DSECで6層後に9・12層後を追加すると全活動群で改善し、M3EDの同じ比較では全群で低下する。今回の結果では初回挿入位置と後続ViTへの接続に着目する理由がある。

各LSTMは同じstride 16のパッチ格子で同じ入力時刻を処理し、各位置に固有の状態を持つ。段数に応じて保持できる状態変数が増える。途中に挿入すると、正規化したパッチをLSTMに入力し、線形射影後の出力で次のViTブロックへのパッチ入力を置き換える。入力パッチをそのまま足し戻す経路はこの接続にはない。蒸留と線形Semantic headは12層まで通った最終表現を読む。浅い段の置換によって後続ViTで意味特徴を作りにくくなることは、今回の順位と整合する仮説の一つ。mIoUから境界の再現性、保持時間、途中の状態に残った情報を直接推定することはできない。[再帰接続](../event_state/models/temporal/stages.py)・[最終特徴の選択](../event_state/models/event_state.py)

検証案はまず12層後のみと4段の重み・各headを固定し、同一の現在入力・採点時刻で参照できる過去を変えること。全履歴、現在窓のみ、直前の一定時間から再生の各条件で、全体に加えてクラス境界付近を測る。4段モデルでは特定段の状態だけ毎窓初期化すると、重みと計算経路を保ちながらその段の過去への依存を調べられる。§39の旧Hybrid h-onlyでは履歴保持で毎フレーム初期化よりDSEC開発valが3.832、M3EDの当時のvalが2.891ポイント高かった。今回の配置での介入結果は未測定。RVTのGen1検出実験でも同じモデルの段ごとの状態をリセットして再帰の寄与を比較している。[RVT原論文 §4.2.1・表5](https://arxiv.org/pdf/2212.05598)

## 103. 7配置のStage 1蒸留lossとSemanticの比較（2026-11-23）

sig-gpu5で保存済みの本学習ログを `tools/summarize_training_logs.py --window-steps 10000` で集計した14行をユーザーから受領。対象は全てE1 Encoder＋LSTM（h蒸留）・Patchwise LSTM、seed 0、単GPU、DSEC共通train35系列またはM3ED共通train3系列、99,999更新・Stage 1 validationなし。12層後対照は `outputs/stage1_joined_baseline_full_20261107/logs/{dataset}_E1_w1.log`、6配置は `outputs/stage1_placement_full_20261118/logs/{dataset}_{条件ID}_w1.log`。下流は§102のDSEC公式test・M3ED公開valの全体mIoU。[受領値の全列](evaluation_records/20261123_stage1_placement_train_loss.json)

| 条件ID・LSTM配置 | DSEC 初期loss | DSEC 終盤loss | DSEC mIoU % | M3ED 初期loss | M3ED 終盤loss | M3ED mIoU % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E1（12層後） | 0.2382 | 0.09552 | 60.483 | 0.2320 | 0.06290 | 38.701 |
| E1_b3（3層後） | 0.3713 | 0.1505 | 51.218 | 0.3700 | 0.1065 | 30.963 |
| E1_b6（6層後） | 0.3594 | 0.1461 | 55.398 | 0.3558 | 0.1063 | 33.855 |
| E1_b9（9層後） | 0.3230 | 0.1203 | 59.220 | 0.3211 | 0.08796 | 37.523 |
| E1_b9_12（9・12層後） | 0.3153 | 0.1200 | 59.193 | 0.3022 | 0.08327 | 36.122 |
| E1_b6_9_12（6・9・12層後） | 0.3467 | 0.1254 | 57.210 | 0.3395 | 0.08981 | 33.006 |
| E1_b3_6_9_12（3・6・9・12層後） | 0.3973 | 0.1422 | 50.990 | 0.3961 | 0.1067 | 29.519 |

初期はstep 1・20・…・10,000、終盤は90,000・90,020・…・99,980のログ点の平均。終盤の最後は全14条件ともstep 99,980。下流に利用した重みは99,999更新。log上の `loss` は最終特徴 `h` を蒸留用projectorで変換してRGB教師と比較するh蒸留loss。z側に表示されるlossの学習重みは0。未見系列上の蒸留誤差、各runのoptimizer skip総数は今回の集計からは未確認。

同じ14ログから、成功更新のstepを (0, 10000]、(10000, 20000]、…、(90000, 100000] に分けた10区間の平均も受領した。曲線の最終区間は90,020から99,980までの499点で、表の終盤平均を算出する窓とは90,000の1点だけ異なる。12層後1個のlossは両データセットの全10区間で7配置中最小。4段と12層後1個のloss差は、第1区間から最終区間にかけてDSECで0.159089から0.046709、M3EDで0.164112から0.043779まで縮小した。

![1万更新ごとに平均したStage 1 train loss。各データセットにつき7本が10区間の実測値を示す。](evaluation_records/20261123_stage1_placement_train_curves.png)

![配置別のStage 1終盤train lossとSemantic mIoU。各点は1配置。](evaluation_records/20261123_stage1_placement_loss_vs_semantic.png)

12層後の1個から、9・12→6・9・12→3・6・9・12の順に前段へ追加すると、両データセットで全10区間のそれぞれでtrain lossが順に高く、最終重みでのmIoUは順に低かった。4段は12層後1個よりlossがDSECで48.9%、M3EDで69.6%高い。射影後のhの教師cosineはDSECで0.9682→0.9526、M3EDで0.9790→0.9644。終盤1万更新の前半・後半の平均lossの変化は、4段でDSEC −0.45%、M3ED −0.70%。学習時間を延ばした場合の順位は未測定。

M3EDの9層後→9・12層後では、逆に終盤lossが0.08796→0.08327と改善した一方でmIoUは37.523→36.122%と低下した。Stage 1での最終出力の教師整合は下流差の候補要因。途中のLSTM出力に残る情報や、最終層だけを読むSemantic headの影響は独立に検証する必要がある。

## 104. 2配置のSemantic予測・中間特徴動画を受領（2026-11-23）

seed 0・99,999更新のE1 Encoder＋LSTM（h蒸留、12層後に1個）とE1_b3_6_9_12 E1 Encoder＋LSTM（h蒸留、3・6・9・12層後）を比較するレビュー動画を受領した。出力は `outputs/placement_feature_semantic_review_20261123`、Macで確認したコピーは `/Users/at/Downloads/placement_feature_semantic_review_20261123/`。両予測に使った学習済みSemantic headの入力は12層後のh。各層のPCA表示は同一系列・同一層で両モデルが共通の射影を使う。

DSEC公式testの13_a・14_c・15_aは各378、1,190、1,238時刻。M3ED公開valのRittenhouse・UCity small loopは各9,751、16,866時刻。計29,423入力時刻に両予測と参照ラベル（M3EDはInternImage疑似ラベル）がある。5本のMP4・フレームCSV・投影JSONのSHA-256を各生成manifestと照合した。件数は元の入力時刻に基づき、動画用の末尾複製を含まない。

各系列の時間中央を選んだ目視例。DSEC 14_cの29.750秒（Q2）で、右側の歩行者は両モデルが捉える。その右の柱は12層後モデルで上部まで続き、4段では根元付近の短い断片になる。M3ED Rittenhouseの195.000秒（Q4）では、疑似ラベルの左手前の車領域は歩道内に孤立し、12層後モデルも同じ位置に孤立した領域を描く。4段は車領域を奥までつなげている。この目視例の発生頻度、中間層からのクラス識別性、新規4層headの改善量は未測定。

## 105. DSEC Detectionの9条件とイベント活動量別mAP（2026-11-24）

ユーザーが `sig-gpu5` で表示した集計表で、val・testとも9/9条件、完了印Trueを確認した。集計元は `/home/iASL/Arata_repo/EventState/outputs/stage2_placement_detection_20261122/` の `summary_val.json` と `summary_test.json`。以下は端末に表示された小数第2位までの百分率。val・testのhead SHA一致数を出力する最終行と元JSONは今回未受領。

seed 0。DSEC共通train35系列で99,999更新したStage 1を凍結し、YOLOX型headをDetection公式train 41系列で50 epoch学習する。条件ごとにval 6系列の全体mAPが最高のepochのheadを選び、test 13系列で評価する。対象クラスはcar・pedestrian。E0は最終特徴z、E1各条件は最終特徴hを使う。全体はCOCO mAP@[.50:.95]、AP50とAP75は各IoU閾値のAP。Q1〜Q5は、Stage 1 train35系列から決めたイベント発生率の境界で低い側から高い側へ分け、各群の予測と正解から計算したmAP。[実験プロトコル](dsec_detection_activity.md)

### 検証セット（val、6系列、単位 %）

| 条件ID・条件名（層はLSTMの挿入位置） | 全体mAP | AP50 | AP75 | Q1 | Q2 | Q3 | Q4 | Q5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 Encoder（z蒸留） | 34.85 | 63.87 | 32.94 | 33.18 | 33.60 | 37.36 | 32.75 | 28.07 |
| E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM（12層後） | 35.75 | 65.48 | 34.68 | 33.37 | 36.01 | 37.98 | 34.41 | 26.08 |
| E1_convlstm E1 Encoder＋LSTM（h蒸留）・ConvLSTM（12層後） | 36.63 | 67.34 | 36.06 | 34.43 | 36.51 | 38.05 | 36.90 | 26.29 |
| E1_b3 E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM（3層後） | 21.56 | 44.56 | 17.49 | 15.34 | 20.71 | 24.45 | 20.52 | 21.03 |
| E1_b6 E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM（6層後） | 28.07 | 52.44 | 27.06 | 24.76 | 28.18 | 29.72 | 26.58 | 22.92 |
| E1_b9 E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM（9層後） | 34.25 | 63.66 | 31.61 | 31.14 | 33.71 | 35.25 | 36.98 | 25.26 |
| E1_b9_12 E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM（9・12層後） | 33.76 | 63.13 | 30.61 | 33.09 | 32.66 | 34.04 | 33.64 | 27.04 |
| E1_b6_9_12 E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM（6・9・12層後） | 29.39 | 56.69 | 27.21 | 26.44 | 28.41 | 31.94 | 27.30 | 22.76 |
| E1_b3_6_9_12 E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM（3・6・9・12層後） | 19.00 | 39.38 | 15.39 | 13.16 | 18.38 | 22.16 | 16.95 | 18.41 |

### テストセット（test、13系列、単位 %）

| 条件ID・条件名（層はLSTMの挿入位置） | 全体mAP | AP50 | AP75 | Q1 | Q2 | Q3 | Q4 | Q5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 Encoder（z蒸留） | 38.68 | 68.25 | 38.14 | 33.80 | 38.47 | 41.36 | 40.43 | 45.71 |
| E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM（12層後） | 38.77 | 69.57 | 38.18 | 33.89 | 38.24 | 43.43 | 40.81 | 45.25 |
| E1_convlstm E1 Encoder＋LSTM（h蒸留）・ConvLSTM（12層後） | 38.59 | 68.93 | 38.94 | 33.75 | 39.07 | 42.60 | 40.69 | 46.44 |
| E1_b3 E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM（3層後） | 24.97 | 47.07 | 23.58 | 19.43 | 24.37 | 26.41 | 27.58 | 29.37 |
| E1_b6 E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM（6層後） | 32.16 | 57.72 | 31.67 | 26.22 | 33.06 | 36.53 | 34.05 | 34.57 |
| E1_b9 E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM（9層後） | 36.41 | 65.70 | 36.67 | 31.58 | 37.07 | 40.38 | 36.95 | 39.11 |
| E1_b9_12 E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM（9・12層後） | 37.25 | 66.84 | 37.34 | 32.71 | 37.46 | 41.61 | 38.26 | 43.04 |
| E1_b6_9_12 E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM（6・9・12層後） | 31.90 | 60.73 | 30.19 | 26.49 | 32.29 | 38.00 | 31.53 | 34.24 |
| E1_b3_6_9_12 E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM（3・6・9・12層後） | 21.93 | 42.65 | 20.13 | 15.42 | 21.25 | 25.06 | 26.31 | 26.74 |

![DSEC Detection testの全体・活動量別mAPと、同じ群の12層後Patchwise E1との差](evaluation_records/20261124_dsec_detection_activity.png)

Patchwise LSTM 1個を3→6→9→12層後と深い位置に置く順に、全体mAPはvalとtestの両方で高くなった。12層後のみから9・12、6・9・12、3・6・9・12と前段に追加すると、testは38.77→37.25→31.90→21.93%。4段は12層後のみより全体で16.84ポイント、Q1〜Q5でも順に18.47、16.99、18.37、14.50、18.51ポイント低い。DSEC Semanticで観察した12層後のみと4段の差（§102）に方向が一致する。今回の検出headも最終層だけを直接読むため、中間層を直接読んだ場合の利用可能性は未測定。

基準3条件のtest全体はE0が38.68%、12層後のPatchwise E1が38.77%、ConvLSTM E1が38.59%。単一seedで範囲は0.18ポイント。val全体の最高はConvLSTM E1（36.63%）、test全体の最高はPatchwise E1（38.77%）。test Q1におけるPatchwise E1とE0の差は+0.09ポイントで、今回の最低活動群の集計で大きな改善は観測されなかった。

## 106. 4層連結Semantic headは2/4条件完了、空き容量確保後に残り2件を起動（2026-11-24）

`sig-gpu5` の親ログ `outputs/placement_semantic_readout_20261123.log` を受領した。対象はseed 0・99,999更新のStage 1を凍結し、3・6・9・12層の特徴を連結して学習するSemantic head。DSECは6系列で学習・2系列でepoch選択後に8系列で再学習し、公式test 3系列で評価する。M3EDは3系列で学習し、公開val 2系列の疑似ラベルで選んだheadを同じvalで評価する。

| 条件ID・条件名 | DSEC | M3ED |
| --- | --- | --- |
| E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM（12層後） | GPU 0で完了 | GPU 1で完了 |
| E1_b3_6_9_12 E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM（3・6・9・12層後） | 再開時にGPU 0で特徴抽出フェーズに移行 | 再開時にGPU 1でワーカー起動 |

実行ログのディレクトリは `outputs/stage2_placement_semantic_readout_20261123/logs/498a2d155551407eae8eca523bd9e058/`。この実行の起動時はscratch空き159.4 GiB、全4条件の特徴キャッシュ見積もりは287.2 GiB。最初の2件が完了した時点で空き15.8 GiBとなり、残るDSECの起動に必要な38.6 GiBにも届かず、親が終了した。M3EDの予約は119.4 GiB。親ログに完了2件のmIoUは含まれず、配置による改善幅の差はまだ算出できない。

停止時の再開方針は、同じ `outputs/stage2_placement_semantic_readout_20261123` を使い、残り2件分の空き容量を確保すること。両条件を同時に開始する予約の合計は約158 GiB。

同日、§105のDetection 9条件について、`summary_test.json` の各 `cache` から `official_role=train` の系列を選び、`du -skx` で測った結果を受領した。`dataset/downstream_scratch/dsec-det-676dc4979cee40c29d6eef305e13de1f/<条件ID>/benchmark` のtrain部分は全条件とも41系列・41.0 GiB（表示値）。4条件分の整理で約164 GiBを回収する見込みだった。個別の削除結果は未受領。

同日、親PID `2592352` の再開ログを受領。既定のscratch空きは179.8 GiB、残り2件の特徴キャッシュ見積もりは143.6 GiB。両データセットで12層後のE1は `verified existing head` と表示された。4段配置はDSECがGPU 0で特徴抽出フェーズに移行し、M3EDはGPU 1でワーカー起動まで確認した。個別ログは同じ出力の `logs/6c746ce81ae946a9957aaf7fa662c89b/` にある。貼付範囲に4段配置の完了やmIoUは含まれていない。

## 107. Semanticの4層連結でLSTM配置間の差は約0.2ポイント縮小（2026-11-25）

`sig-gpu5` の親ログで、新規4層head全4件と対応する既存の最終層head全4件の比較完了を確認した。集計元は `/home/iASL/Arata_repo/EventState/outputs/stage2_placement_semantic_readout_20261123/summary.json`。以下は全評価フレームに対する端末表示値で、活動量Q1〜Q5の値は未受領。

seed 0。DSEC共通train 35系列、M3ED共通train 3系列で99,999更新した各Stage 1を凍結。既存の最終層headはブロック12の後の384チャネル、新規headはブロック3・6・9・12の特徴を連結した1,536チャネルを読む。両方とも線形Semantic head。DSECは6系列で学習・2系列でepochを選択後、公式train全8系列で再学習し、公式test 3系列で採点した。M3EDはtrain 3系列で学習し、公開val 2系列のInternImage疑似ラベルでbestを選び、同じvalで採点した。[実験条件](lstm_placement_semantic.md#途中の特徴をsemantic-headが直接読めると配置差は縮まるか)

| 評価split | 条件ID・条件名（Patchwise LSTMの配置） | 最終層head mIoU（%） | 4層連結head mIoU（%） | 変化（ポイント） |
| --- | --- | ---: | ---: | ---: |
| DSEC 公式test | E1 Encoder＋LSTM（h蒸留、12層後） | 60.483 | 60.367 | −0.116 |
| DSEC 公式test | E1_b3_6_9_12 E1 Encoder＋LSTM（h蒸留、3・6・9・12層後） | 50.990 | 51.066 | +0.076 |
| M3ED 公開val | E1 Encoder＋LSTM（h蒸留、12層後） | 38.701 | 39.261 | +0.560 |
| M3ED 公開val | E1_b3_6_9_12 E1 Encoder＋LSTM（h蒸留、3・6・9・12層後） | 29.519 | 30.242 | +0.722 |

4層連結による変化量の差（4段配置の変化 − 12層後のみの変化）は、DSEC **+0.191ポイント**、M3ED **+0.163ポイント**。これらはランチャーが丸める前のmIoUから計算して表示した値を採った。12層後のみが4段配置を上回る幅は、DSECで約9.49→9.30ポイント、M3EDで約9.18→9.02ポイントだった。

4段配置のmIoUは両データセットで上がった。M3EDでは12層後のみの配置にも改善があり、DSECでは4段配置自身の改善は0.076ポイントにとどまった。今回の線形headで中間特徴を直接利用しても、両データセットで約9ポイントの配置差が残った。単一seedの全体集計から、小さな改善の再現性や低活動群への寄与は判断できない。

## 108. 画面全体の低イベントが続く区間の抽出とM3EDの交差点例（2026-11-25）

全編レビュー `full_sequence_review_20261118` のSemantic動画・`frames.csv` を再利用した。DSEC公式test 3系列とM3ED公開val 2系列について、各入力窓のイベント数を実時間で割り、trainで固定したQ1上限以下の窓が、途切れず10秒以上続く区間を数えた。Q1上限はDSEC約593.36万、M3ED約154.99万 events/s。CSVの全入力窓について時刻の連続性と保存されたQ1割当を照合した。以前の「10秒のうち80%以上が低活動」の窓選択とは条件が異なる。[判定条件と全区間](evaluation_records/20261125_semantic_low_activity_intervals.json)

DSECの13_a・14_c・15_aは各0区間。M3EDはRittenhouse 4区間、UCity small loop 12区間だった。件数には系列端に接する区間も含む。前後が観測できる区間のうち、各系列で最も長い1例を予測結果を使わず選び、既存動画から前後各5秒を含めて切り出した。下表の時刻は元動画先頭を0としたイベント窓の開始・終了時刻。各クリップの開始5秒後に低活動区間が始まる。

2026-12-13に§85のSemantic評価窓数と照合した。上記16区間の全長は415.16秒で、Rittenhouse 2,093窓、UCity 8,286窓、計10,379窓。M3ED公開valのQ1全12,882窓の80.57%が10秒以上連続するQ1区間に含まれる。DSEC公式testは0/817窓。各区間の最初の10秒も数えた。長区間だけの精度は未集計。[学習時と推論時のLSTMの寄与](lstm_contribution_20261213.md)に§85・109・116〜117・120・152の全体と活動群別の比較をまとめた。

| M3ED公開val系列 | 元動画での低活動区間（秒） | 継続時間 | 区間平均（events/s） |
| --- | ---: | ---: | ---: |
| car_urban_day_rittenhouse | 255.72–285.76 | 30.04秒 | 464,472 |
| car_urban_day_ucity_small_loop | 257.52–308.16 | 50.64秒 | 361,744 |

Macの `outputs/m3ed_low_activity_review_20261125/` に両クリップとUCityの抜粋画像を保存した。映像はseed 0の既存Semantic評価（E0 Encoder（z蒸留）、12層後のE1 Encoder＋LSTM（h蒸留）のPatchwise LSTMとConvLSTM）。系列先頭から推論した動画を切り出した。参照はInternImage疑似ラベル。動画下端の活動時間割合と時刻は元の全系列に対する表示。

Rittenhouseは横断歩道の手前で背景の位置がほぼ一定になり、人が横断する。UCityでは正面の車の後方で構図が安定し、交差方向の交通が動く。信号待ちの候補として使えるが、信号現示や停止の理由は未確認。UCityクリップ25秒（元動画277.52秒）では、RGBと疑似ラベルに正面の車があり、GEPでは交差方向の動く車が目立つ。E1（Patchwise）の画面全体のframe mIoUは21.16%、E0は16.65%だが、E1も正面の車体中央付近を道路と予測する。この1時刻の目視から個別車両の保持時間や一般的なモデル順位は決まらない。

## 109. UCityの低活動開始時にE1の状態を1回リセットした比較（2026-11-25）

M3ED公開valの `car_urban_day_ucity_small_loop`、§108で選んだ50.64秒。seed 0のE1 Encoder＋LSTM（h蒸留、Patchwise LSTM、12層後）の99,999更新重みと同じ最終特徴h用Semantic linear headを使用した。系列先頭から状態を引き継ぎ、ソース時刻257,560,000 µs直後の最初の低活動入力窓の直前に、片側のh・cを1回だけ初期化した。以後の入力は両側共通で、各条件の状態を更新し続けた。サーバー出力は `outputs/ucity_e1_onset_reset_20261125/`、受領したMacコピーは `/Users/at/Downloads/ucity_e1_onset_reset_20261125/`。

`_SUCCESS` とMP4の実時刻（1,516入力＋終端表示保持、60.64秒）を確認。元の全編レビューと照合し、backbone・head・活動manifestのSHA-256、および表示全時刻の保持側frame mIoU、イベント数、有効画素数が一致した。介入境界までの126コマは予測クラスが全画素で一致し、CSVのリセット印は動画5.04秒の1件だった。

下表の時刻は低活動開始から各入力窓の終端までの経過時間。frame mIoUはInternImage疑似ラベルの有効190,831画素で計算したフレーム別mIoUの算術平均。不一致率は各コマの全225,280画素のうち予測クラスが異なる割合を平均したもの。

| 開始からの経過時間 | 入力窓数 | E1 状態保持 (%) | E1 1回リセット (%) | 保持 − リセット (ポイント) | 予測不一致率 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 最初の40 ms | 1 | 36.37038 | 31.23426 | +5.13611 | 13.41930 |
| 0秒超～1秒 | 25 | 41.50901 | 40.88193 | +0.62708 | 2.54838 |
| 1秒超～5秒 | 100 | 31.95408 | 32.14586 | −0.19178 | 0.48279 |
| 低活動全区間（0秒超～50.64秒） | 1,266 | 24.56830 | 24.56878 | −0.00048 | 0.12056 |

最初の窓では、保持側は疑似ラベルで歩道となる左手前の一部を歩道と予測し、リセット側では道路と予測する範囲が広がった。正面の車は両側とも車と予測した。開始0.72秒後から動画終端までは、すべてのフレームで不一致率が1%未満。開始20.00秒後（動画25.00秒）は両条件が正面の車体中央を道路と予測し、全画面で異なる予測は13画素だった。この1区間では開始前の状態が直後の画面全体の分割精度に寄与した。正面車両を何秒間連続して識別したかは未計測。[最初の低活動窓（動画5.04秒）](evaluation_records/20261125_ucity_reset_5p04s.png)・[開始20秒後（動画25.00秒）](evaluation_records/20261125_ucity_reset_25s.png)

## 110. 4段配置E1のDSEC・M3ED Depth評価が完了（2026-11-26）

`sig-gpu5` の親ログ `outputs/placement_depth_20261126_002222.log` で、`E1_b3_6_9_12` E1 Encoder＋LSTM（h蒸留、3・6・9・12層後）の2ジョブ完了を確認した。seed 0のStage 1最終重み（99,999更新）を凍結し、各位置の特徴を使うVKITTI初期化のDPT headを各データセットで学習した。比較対象は12層後のみにLSTMを置いた既存E1。同じ4位置を読み、同じ公開valを使う。[実行条件](common_depth_parallel.md#4段配置のdepth評価)

| データセット | Depth headのtrain／公開val系列数 | GPU | 完了ログで確認した評価 |
| --- | ---: | ---: | --- |
| DSEC | 37／4 | 0 | 深度全体、活動量5群、公開val 4系列の視差 |
| M3ED | 3／2 | 1 | 深度全体、活動量5群 |

両方の一時特徴キャッシュの削除後、親が `Completed: outputs/stage2_placement_depth_20261126/summary.json` を出力した。個別ログは同じrunの `parallel_cwl2jysi/`。以下は同JSONの `comparison_to_E1` からサーバーで表示され、ユーザーから届いた小数第4位までの値。12層後E1の各pooled MAEは既存の評価記録と表示桁で一致した。差の列には丸め前の値から計算された端末表示を採用した。[12層後E1の活動量別評価記録](evaluation_records/20261115_semantic_depth_activity_metrics.json)

両条件ともE1 Encoder＋LSTM（h蒸留、Patchwise LSTM）。「12層後」は `E1`、「4段」は `E1_b3_6_9_12`。pooled MAEは全有効画素をまとめた平均絶対誤差、フレーム平均は各フレームのMAEを等重みで平均した値。差は4段から12層後を引いた値で、正は誤差の増加。Q1が最低活動群、Q5が最高活動群。

| 公開val | 活動群 | 12層後 pooled MAE (m) | 4段 pooled MAE (m) | pooled差 (m) | フレーム平均の差 (m) |
| --- | --- | ---: | ---: | ---: | ---: |
| DSEC | 全体 | 2.4458 | 3.1025 | +0.6567 | +0.6734 |
| DSEC | Q1 | 2.1963 | 2.7539 | +0.5576 | +0.5353 |
| DSEC | Q2 | 2.2631 | 2.9295 | +0.6663 | +0.7037 |
| DSEC | Q3 | 2.4138 | 2.9816 | +0.5678 | +0.5635 |
| DSEC | Q4 | 2.6879 | 3.3602 | +0.6723 | +0.6467 |
| DSEC | Q5 | 3.0509 | 3.9806 | +0.9298 | +0.9381 |
| M3ED | 全体 | 3.6781 | 5.1697 | +1.4916 | +1.0288 |
| M3ED | Q1 | 5.1193 | 5.6600 | +0.5408 | +0.4238 |
| M3ED | Q2 | 3.6116 | 5.5125 | +1.9009 | +1.4372 |
| M3ED | Q3 | 3.1520 | 4.9597 | +1.8077 | +1.6039 |
| M3ED | Q4 | 3.0262 | 4.5621 | +1.5359 | +1.3540 |
| M3ED | Q5 | 2.7980 | 5.1346 | +2.3366 | +2.0102 |

DSEC公開val 4系列の視差MAEは12層後の1.8708 pxから4段の2.3590 pxに増加（+0.4882 px）。両データセットとも全5群で4段の誤差が大きく、pooled・フレーム平均の両集計で同じ順序だった。pooled MAEの増加幅は両方ともQ5で最大。M3EDで4段自身の誤差が最も大きい群はQ1（5.6600 m）だった。今回のDepthで評価した挿入位置は12層後のみと4段の2配置で、結果はseed 0の比較である。

## 111. 3層後スキップ接続のDSEC Semanticと履歴リセット評価（2026-11-28）

`E1_b3_skip` E1 Encoder＋LSTM（h蒸留、3層後、スキップ接続）は、第4ブロックに元の第3ブロック特徴とLSTM出力の和 `x₃ + αu₃` を渡す。seed 0。DSEC共通train 35系列で99,999更新後にbackboneを凍結。Semantic headは6系列で学習、2系列でepoch選択、全8系列で再学習し、DSEC公式test 3系列で評価した。既存の比較対象は `E1_b3` E1 Encoder＋LSTM（h蒸留、3層後置換）と `E1` E1 Encoder＋LSTM（h蒸留、12層後）。[実験条件](lstm_placement_semantic.md#3層後のスキップ接続)

以下はサーバーで `outputs/stage2_b3_skip_semantic_20261126/dsec_E1_b3_skip/{verified,history}.json` を読んだユーザーの端末出力。mIoUは%、差はポイント。履歴の比較では同じ重み・同じhead・同じ評価時刻を使い、各入力窓の直前にLSTM状態をゼロにした。

| DSEC公式test | E1_b3_skip 履歴保持 mIoU (%) | 対 E1_b3 3層後置換 | 対 E1 12層後 | 履歴保持 − 毎窓リセット |
| --- | ---: | ---: | ---: | ---: |
| 全体 | 60.811 | +9.593 | +0.328 | +1.262 |
| Q1（最低活動） | 56.756 | +9.056 | +0.503 | +1.538 |
| Q2 | 62.251 | +9.985 | +0.433 | +1.410 |
| Q3 | 63.631 | +12.884 | +0.311 | +1.438 |
| Q4 | 57.491 | +8.034 | +0.165 | +1.095 |
| Q5（最高活動） | 51.551 | +5.912 | +0.083 | +0.698 |

3層後置換の全体51.218%から9.593ポイント回復し、12層後の60.483%も全体・各活動群で上回った。毎窓リセット時の全体は表示値から約59.549%。履歴を保持する効果は全5群で正、Q1で最大だった。αは初期値0から0.6751672625541687になった。12層後との差の再現性は単一seedでは未確認。

Stage 1本学習の完了印 `outputs/stage1_b3_skip_full_20261126/_SUCCESS` はTrue。報告時点でM3ED公開valのSemantic・履歴評価の両ファイルは未生成、両データセットを対象とするSemantic親の完了印もFalse。

## 112. 容量確保後、3層後スキップのM3ED Semanticが特徴抽出に進行（2026-11-28）

ユーザー提供の `outputs/all_skip_20261128.log` の23:49 JST以降の出力で、`E1_b3_skip` E1 Encoder＋LSTM（h蒸留、3層後スキップ）、seed 0のM3ED Semantic workerがGPU 0で起動したことを確認。Stage 1は共通train3系列・99,999更新の既存完了重みを使用し、Semanticはtrain3／公開val2系列。scratch空きは20.8から307.9 GiBに増加し、30.0 GiBの予約が可能になった。解放した個別ファイルの一覧は未受領。

特徴抽出は43,047入力窓のうち908窓（2%）から1,979窓（5%）に増加、最新速度35.63 window/s、抽出の終了見込みは11/29 00:09 JST。workerログは `outputs/stage2_b3_skip_semantic_20261126/logs/dispatch-763a69b15f8c4d1b8a57efbff87a3df2/m3ed_E1_b3_skip.log`。新規mIoU・履歴評価結果は未受領。旧23:43 JSTの容量不足Tracebackも追記型の親ログに残る。

## 113. 3層後スキップ接続のM3ED Semantic評価（2026-11-29受領）

ユーザーがsig-gpu5の `/home/iASL/Arata_repo/EventState/outputs/stage2_b3_skip_semantic_20261126/m3ed_E1_b3_skip/verified.json` を提示し、Semantic評価の完了を確認。全条件がE1 Encoder＋LSTM（h蒸留）・Patchwise LSTM。比較は `E1`（12層後・直接接続）、`E1_b3`（3層後・直接接続）、`E1_b3_skip`（3層後・スキップ接続）。seed 0、共通train 3系列でStage 1を99,999更新して凍結。Semantic headはtrain 3系列で学習し、公開val 2系列（car_urban_day_rittenhouse、car_urban_day_ucity_small_loop）のInternImage疑似ラベルで選択・評価した。

- Stage 1重みは `outputs/stage1_b3_skip_full_20261126/m3ed_E1_b3_skip_w1/checkpoints/step_00099999.pt`。
- Semanticのheadは `outputs/stage2_b3_skip_semantic_20261126/m3ed_E1_b3_skip/run-df4b1f7defa3/h/best.pt`。同じ `h/` の `activity_groups.json` が活動量別レポート。
- 3層後直接接続の照合記録は `outputs/stage2_placement_semantic_20261118/m3ed_E1_b3/verified.json`。

全スコアはmIoU（%）、差はポイント。12層後のスコアは受領したスキップ接続のmIoUと `delta_from_final_block_only_pp` から復元し、§102の表示値と照合した。

| M3ED公開val | `E1` 12層後・直接接続 | `E1_b3` 3層後・直接接続 | `E1_b3_skip` 3層後・スキップ接続 | スキップ − 3層後直接 | スキップ − 12層後基準 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全体 | 38.701 | 30.963 | 38.333 | +7.370 | −0.368 |
| Q1（最低活動） | 29.109 | 22.538 | 28.439 | +5.901 | −0.671 |
| Q2 | 49.157 | 38.091 | 48.149 | +10.058 | −1.008 |
| Q3 | 51.423 | 41.052 | 50.727 | +9.675 | −0.696 |
| Q4 | 49.703 | 39.952 | 49.419 | +9.467 | −0.283 |
| Q5（最高活動） | 47.394 | 37.375 | 48.049 | +10.675 | +0.655 |

3層後のスキップ接続はDSEC公式test（§111）とM3ED公開valの全活動群で同位置の直接接続を上回った。12層後の基準に対する全体差はDSECで+0.328ポイント、M3EDで−0.368ポイント。M3EDの履歴リセット評価 `history.json` と親の完了印 `_SUCCESS` は未確認。

## 114. 最終層・4段スキップのStage 1本学習を3 GPUで実行中（2026-12-04）

ユーザー提供の12/04 18:15 JST頃の進捗ログ。全行E1 Encoder＋LSTM（h蒸留）、seed 0、DSEC共通train35／M3ED共通train3、予定99,999更新。出力先は `outputs/stage1_final_skip_full_20261128/{dataset}_{condition}_w1/`。smoke4条件は全て更新完了表示。

| dataset・条件 | GPU | 最後のstep | 最後のtrain loss | 壁時計の実測速度による終了見込み（JST） |
| --- | ---: | ---: | ---: | --- |
| DSEC E1_b12_skip（12層後スキップ） | 0 | 81,500 | 0.095561 | 12/05 02:28 |
| DSEC E1_b3_6_9_12_skip（4段スキップ） | 1 | 81,500 | 0.073586 | 12/05 02:28 |
| M3ED E1_b12_skip（12層後スキップ） | — | 更新完了表示 | 未受領 | — |
| M3ED E1_b3_6_9_12_skip（4段スキップ） | 2 | 32,220 | 0.065246 | 12/05 16:24 |

複数行でstepの増加を確認。表のlossは個別stepの値で、区間平均ではない。各workerの壁時計による残りと、throughputから外挿した全工程表示に差があり、M3ED4段の残りは個別約22.1時間に対して全工程側は約11.8時間。Semanticと履歴リセット評価の完了・新スコアは未確認。

## 115. 最終層・4段スキップのSemantic・履歴評価完了ログ（2026-12-06）

ユーザーから `Completed 4 requested Semantic jobs: /home/iASL/Arata_repo/EventState/outputs/stage2_final_skip_semantic_20261128/summary.json` を受領。対象はE1 Encoder＋LSTM（h蒸留）の `E1_b12_skip`（12層後スキップ）と `E1_b3_6_9_12_skip`（4段スキップ）、DSEC・M3ED各2条件、seed 0。Stage 1は共通train35／train3で99,999更新し、backboneを凍結してSemantic headを学習。DSEC公式test3系列、M3ED公開val2系列を全体・活動5群で評価し、各条件の同じheadで毎窓LSTM状態リセットも採点する。

現行ランチャーは必要な履歴評価とワーカー正常終了後にこのメッセージを出す。3群を順に実行する元の一括スクリプトの最終群に相当し、そのまま継続した実行であれば、先行群も正常終了したことになる。最終群の新規mIoU・履歴効果・α、親の完了印とsummary実体は未受領。Intra/Crossの損失比較は別出力 `outputs/stage2_relation_loss_semantic_20261202/` に属し、今回の完了ログには含まれない。

## 116. スキップ6配置と3段直接接続の全14 Semantic・履歴結果（2026-12-06）

ユーザーがsig-gpu5の3群のsummaryから出力した表と完了印を受領。3層後群2/2、6・9・3+6+9群8/8、最終層群4/4、親の完了印は全てTrue。全行E1 Encoder＋LSTM（h蒸留）、Patchwise LSTM、seed 0、共通Stage 1 DSEC train35／M3ED train3、99,999更新。backboneを凍結して最終h特徴にlinear Semantic headを学習し、DSEC公式test3系列、M3ED公開val2系列を評価。DSECは6 train／2 devでepoch選択後8 trainでrefit、M3EDは3 train／2 valで最良head選択。各スキップ条件は同じbackbone/headで全LSTM状態を毎窓リセットした場合も採点した。

出力先は `outputs/stage2_b3_skip_semantic_20261126/`、`outputs/stage2_skip_placement_semantic_20261128/`、`outputs/stage2_final_skip_semantic_20261128/` の各 `summary.json`。以下は受領した表示値。全体は小数第3位、活動群は第2位、履歴差は第3位までの精度。実ファイルの再hashとαの回収は未実施。[全受領値と条件・出力先](evaluation_records/20261206_skip_placement_semantic_received.json)

| dataset・条件ID | 全体 mIoU (%) | Q1 | Q2 | Q3 | Q4 | Q5 | 履歴保持 − 毎窓リセット (pt) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DSEC `E1_b3_skip` | 60.811 | 56.76 | 62.25 | 63.63 | 57.49 | 51.55 | +1.262 |
| M3ED `E1_b3_skip` | 38.333 | 28.44 | 48.15 | 50.73 | 49.42 | 48.05 | +1.005 |
| DSEC `E1_b3_6_9` | 51.318 | 50.17 | 51.99 | 49.74 | 47.38 | 43.34 | — |
| DSEC `E1_b3_6_9_skip` | 61.081 | 56.89 | 62.63 | 64.01 | 57.30 | 53.03 | +1.676 |
| DSEC `E1_b6_skip` | 60.932 | 56.60 | 62.19 | 64.14 | 57.76 | 51.82 | +1.390 |
| DSEC `E1_b9_skip` | 60.450 | 56.01 | 61.88 | 63.41 | 57.33 | 52.36 | +1.076 |
| M3ED `E1_b3_6_9` | 28.118 | 20.73 | 35.13 | 37.56 | 35.95 | 34.80 | — |
| M3ED `E1_b3_6_9_skip` | 38.529 | 28.77 | 47.65 | 50.18 | 49.55 | 48.07 | +0.642 |
| M3ED `E1_b6_skip` | 37.881 | 28.18 | 47.47 | 50.03 | 49.27 | 47.84 | +0.474 |
| M3ED `E1_b9_skip` | 38.649 | 28.61 | 48.25 | 50.76 | 49.92 | 48.14 | +1.216 |
| DSEC `E1_b12_skip` | 60.601 | 56.62 | 61.77 | 63.26 | 57.74 | 51.73 | +0.598 |
| DSEC `E1_b3_6_9_12_skip` | 61.828 | 57.63 | 63.21 | 65.05 | 58.33 | 53.60 | +2.049 |
| M3ED `E1_b12_skip` | 38.522 | 27.85 | 48.50 | 50.89 | 49.87 | 48.27 | +0.589 |
| M3ED `E1_b3_6_9_12_skip` | 39.855 | 29.68 | 49.08 | 51.99 | 50.22 | 48.41 | +1.400 |

`E1_b3_6_9` は3段の直接接続対照、他の行はスキップ接続。全14ジョブの学習・Semanticと、スキップ12ジョブの履歴評価の完了を報告された。

4段スキップ `E1_b3_6_9_12_skip` が両データセットの全体で最高。各活動群でも今回のスキップ6配置中で最高だった。既存12層後直接接続E1（§102）の60.482540／38.700944%との差は+1.345／+1.154ポイント。既存4段直接接続50.990／29.519%との差は+10.838／+10.336ポイント。M3EDではQ2のみ、4段スキップ49.08%が既存12層後E1の49.16%をわずかに下回る。

| 4段スキップから比較対象を引く全体差 | DSEC (pt) | M3ED (pt) |
| --- | ---: | ---: |
| 対12層後スキップ | +1.227 | +1.333 |
| 対3・6・9層後スキップ | +0.747 | +1.326 |
| 対既存4段直接接続 | +10.838 | +10.336 |

履歴保持効果は全スキップ条件・両データセットの全体で正、4段で最大（DSEC+2.049、M3ED+1.400）。毎窓リセット時の全体mIoUを表示値から計算すると、4段は59.779／38.455%、12層後だけは60.003／37.933%。4段と12層後だけの差は、リセット時には−0.224／+0.522ポイント、履歴効果の差は+1.451／+0.811ポイントで、連続推論時の+1.227／+1.333ポイントになる。DSECの4段の優位はリセット時には維持されず、履歴を使うことが構成間の順位に関わっている。異なる構成は別々に学習した重み・headを使うため、差分の分解を個別層の因果的寄与と解釈することはできない。

このseed 0のSemanticでは、元特徴を残す接続にすると多段化で高い精度が得られた。αゼロ初期化や途中層での正規化位置も含む接続方式全体の比較であり、単一の機序の特定と複数seedでの再現性は未確認。低活動の特定物体の保持時間は今回の全体集計からは決まらない。関係損失比較やDepth・Detectionの新しいスキップモデルの成績は今回の表に含まれない。

単独LSTMを3・6・9・12層後に置く4条件について、スキップありの全体mIoUの最高−最低はDSEC0.482、M3ED0.768ポイント、Q1では0.750／0.760ポイントだった。スキップなしの単独4条件（§102）の全体範囲9.265／7.738ポイントより小さい。全体の単独スキップ最良位置もDSEC6層後・M3ED9層後で一致しない。このseed 0・凍結最終h用linear Semantic headという設定では、接続方式を変えた後の配置による性能差は小さい。「浅い位置の時系列処理そのものが有害」とは一般化せず、元特徴の経路・正規化位置・αゼロ初期化を含む接続方式の影響を考慮する。複数seedがないため統計的な同等性や差の有意性は未判定。

### 信号待ちの定性的な課題と次の回収（2026-12-06）

ユーザーは「信号待ち時の精度は定性的に見ても良くない」と報告した。この発言では対象条件・seed・split・系列・時刻・出力パスは未指定。既存のUCity観察（§108・109）とは区別し、新しい4段スキップの定性検証が済んだとは扱わない。平均精度の改善と、信号待ちで必要な認識の達成度を分けて記録する。

次は保存済み `outputs/stage2_final_skip_semantic_20261128/summary.json` の `semantic[dataset_condition].history` から、`E1_b12_skip` と `E1_b3_6_9_12_skip` のQ1連続mIoU・毎窓リセットmIoU・差を回収する。スキップなしの従来E1（M3ED Q1 29.109%）については、現行共通split・活動5分位での毎窓リセット結果をまだ確認できていない。旧10%活動画素率による低活動群やUCity開始時1回リセットを、現行Q1毎窓リセットの代わりに使わない。

## 117. 12層後1個スキップと4段スキップのQ1履歴効果（2026-12-06）

ユーザーがsig-gpu5の保存済み `outputs/stage2_final_skip_semantic_20261128/summary.json` から表示した4行を受領。§116と同じseed 0、Stage 1共通train DSEC35／M3ED3系列で99,999更新、凍結backboneと最終h用linear Semantic head。DSEC公式test3、M3ED公開val2（InternImage疑似ラベル・val-best head）を評価した。Q1はStage 1 trainで固定したイベント発生率p20境界以下の群。各条件内では同じ重み・head・入力を用い、連続推論と全LSTM h/cの毎窓リセットを比較する。1個側は `E1_b12_skip` であり、従来のスキップなしE1とは別条件。[受領値・条件・出力パス](evaluation_records/20261206_skip_q1_history_received.json)

全行E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM。単位はmIoU百分率、差はポイント。

| dataset・条件ID・配置 | Q1 履歴保持 (%) | Q1 毎窓リセット (%) | 履歴保持 − リセット (pt) |
| --- | ---: | ---: | ---: |
| DSEC `E1_b12_skip` 12層後1個スキップ | 56.615 | 55.651 | +0.964 |
| DSEC `E1_b3_6_9_12_skip` 4段スキップ | 57.633 | 55.046 | +2.586 |
| M3ED `E1_b12_skip` 12層後1個スキップ | 27.845 | 26.815 | +1.030 |
| M3ED `E1_b3_6_9_12_skip` 4段スキップ | 29.679 | 28.064 | +1.615 |

4段−1個のQ1差は、DSECが履歴保持時+1.018、毎窓リセット時−0.605、履歴効果の差+1.622ポイント。M3EDは順に+1.834、+1.249、+0.585ポイント。表示値は各量が独立に小数第3位まで丸められている。DSEC4段の表示mIoU同士の差は2.587ポイントだが、サーバーで計算後に丸めた履歴差は2.586ポイントであり、後者を受領値として保持する。差分の分解にも最大約0.001ポイントの丸め差がある。

DSECでは毎窓リセット時には4段が1個より低く、履歴保持で順位が逆転する。M3EDでは4段はリセット時にも+1.249ポイント高く、連続推論の優位+1.834ポイントを全て履歴効果の増大とは説明できない。両データセットで4段の履歴利用による利得は1個より大きいが、条件間は別々に学習した重み・headであり、パラメータ数や特定段の記憶だけに因果を割り当てない。

M3ED4段のQ1は履歴保持で29.679%、毎窓リセット28.064%からの回復は1.615ポイント。自然な低活動での認識を大幅に回復した結果ではなく、ユーザーが指摘する信号待ち時の課題を解消したとは判断しない。毎窓リセットとの比較には短期的な統合やリセットによる分布変化も含まれる。何秒前の情報が使われたか、同じ物体を保持したか、信号待ちで機能したかは未測定。次の候補は4段スキップで低活動開始時に一度だけ状態をリセットし、同一物体の精度を経過秒数別に測ること。今回新規の学習・推論は実施していない。

## 118. 最終層1個・4段スキップの学習済みα（2026-12-06）

ユーザーがsig-gpu5の `outputs/stage2_final_skip_semantic_20261128/{dataset}_{condition}/history.json` の `evaluation.learned_skip_scales` を表示した値を受領。§116・117と同じE1 Encoder＋LSTM（h蒸留）・Patchwise LSTM、seed 0。Stage 1は共通train DSEC35／M3ED3系列で99,999更新し、出力先は `outputs/stage1_final_skip_full_20261128`。αはStage 1で学習した重みで、凍結Semantic評価中は変化しない。対応する下流splitはDSEC公式test3とM3ED公開val2。[受領値・条件・出力先](evaluation_records/20261206_skip_alpha_received.json)

| 条件ID・配置 | 挿入位置 | DSEC α | M3ED α |
| --- | ---: | ---: | ---: |
| `E1_b12_skip` 12層後1個スキップ | 12層後 | −0.66966021 | −0.91535193 |
| `E1_b3_6_9_12_skip` 4段スキップ | 3層後 | −0.53245300 | −0.54464602 |
| `E1_b3_6_9_12_skip` 4段スキップ | 6層後 | −1.01868987 | −0.96362239 |
| `E1_b3_6_9_12_skip` 4段スキップ | 9層後 | +1.33828747 | +1.49708533 |
| `E1_b3_6_9_12_skip` 4段スキップ | 12層後 | −0.35726804 | −0.58202916 |

αは各挿入位置に1個、初期値0の無制約な学習可能スカラーで、位置・チャネル・時刻で共有される。4段の符号は両データセットとも3・6・12層後が負、9層後が正。絶対値は9層後が最大で、最終層αの絶対値は1個構成より4段が小さい。ただし単一seedの観察で、層の一般的な役割や記憶能力の順位とは解釈しない。

実際の残差は `α * u`、`u = W * h_internal + b` で、`W, b` は `PatchwiseLSTM.output_projection` の学習可能パラメータ。`(α, W, b)` と `(-α, -W, -b)` は推論時に同じ残差を作り、αと射影の間で非ゼロのスケールも交換できる。したがって負のαは「記憶の悪影響」や「忘却」を意味せず、αが1超でも異常ではない。αだけでは枝の実効強度・時系列寄与・保持時間を識別できない。この等価性は推論関数についてであり、学習過程やweight decayが不変という意味ではない。[出力射影](../event_state/models/temporal/lstm.py)・[残差の加算](../event_state/models/temporal/stages.py)

次の診断候補は各層の加算直前の `||αu|| / ||x||` と `cos(x, αu)`、および特定層だけのh/cリセットによる同一headのQ1変化。前者は枝全体の強度・方向で、現在入力の変換と履歴の効果を分離しない。3・6・9層後の `x` は正規化前ViT token、12層後の `x` は正規化済み最終zであり、同じ名前の別テンソルを混ぜない。層ごとの状態介入と低活動開始時1回リセットによる保持時間の測定は未実施。生の重み・hashの再照合も今回行っていない。

## 119. 現行4モデルのencoder-only z Semantic全8件の完了ログ（2026-12-07）

ユーザーから12/07 05:01 JSTの7/8件進捗と、その後の最後のworker正常終了・`Completed 8 encoder-only Semantic jobs: /home/iASL/Arata_repo/EventState/outputs/stage2_encoder_only_semantic_20261206/summary.json` を受領。対象は `E1` E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM、`E1_convlstm` E1 Encoder＋LSTM（h蒸留）・ConvLSTM、`E2` E2 Encoder＋LSTM（z+h蒸留）・Patchwise LSTM、`E1_b12_skip` E1 Encoder＋LSTM（h蒸留）・12層後1個スキップの4条件×DSEC・M3ED。全てseed 0、共通Stage 1の99,999更新重みを固定し、LSTMを実行せずencoder最終zだけで新しいlinear Semantic headを学習・評価した。今回Stage 1の追加学習は行っていない。

Stage 1はDSEC共通train35／M3ED共通train3。重みの出力元はE1・E2が `outputs/stage1_joined_baseline_full_20261107`、ConvLSTMが `outputs/stage1_temporal_full_20261115`、12層後スキップが `outputs/stage1_final_skip_full_20261128`。DSEC Semanticは6 train／2 devで期間選択後8 trainへrefitし、公式test3系列を評価する。M3EDは3 train／公開val2、InternImage由来11クラス疑似ラベル、50 epochのval-best head。出力先は `outputs/stage2_encoder_only_semantic_20261206/`、各 `{dataset}_{condition}/verified.json` と親 `summary.json`。起動ログは `outputs/encoder_only_semantic_20261206.log`、今回dispatchは `logs/dispatch-93b1d37bee7c4fcf904824999566070f/`。

| dataset・条件ID・条件名 | 読み出し | 全体mIoU (%) | 受領状況 |
| --- | --- | ---: | --- |
| M3ED `E1_b12_skip` E1 Encoder＋LSTM（h蒸留）・12層後1個スキップ | encoder-only z | 38.295 | 最後のworkerログの小数第3位までの表示値 |

8件の終了は正常終了ログから確認した。現行ランチャーは全workerの正常終了と比較条件の最終照合後に完了印を作り、このメッセージを表示する。親 `_SUCCESS`・summary実体・hashをこちらから直接再確認したわけではない。残り7条件の値、全条件のQ1〜Q5、E0/z差と自条件h差は未受領で、次はsummaryから回収する。関係損失比較やmask学習の完了をこのログから推定しない。直前の05:09 JSTはETAであり、実際の完了時刻として記録しない。

## 120. 現行4モデルのencoder-only z Semantic全体・活動5群（2026-12-07）

ユーザーが§119のサーバーsummaryから表示したE0対照2件とz再評価8件の全数値を受領。seed 0、Stage 1重み・学習元、下流split・head学習条件・出力先は§119と同じ。Stage 1を追加学習せず、最終層後のLSTMを完全に迂回したz用の新規linear headを各条件で学習した。DSECは公式test3、M3EDはInternImage疑似ラベルによる公開val2。出力は `outputs/stage2_encoder_only_semantic_20261206/summary.json`、各 `{dataset}_{condition}/verified.json`。[全受領値・差分・条件・出力先](evaluation_records/20261207_encoder_only_semantic_received.json)。mIoUと差分は独立に小数第3位まで丸められているため、表示値同士の引き算と最大約0.001ポイントずれる。生JSON・重み・headの再hashは今回実施していない。

全行の推論はencoder-only z。条件名は `E0` E0 Encoder（z蒸留）、`E1` E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM、`E1_convlstm` E1 Encoder＋LSTM（h蒸留）・ConvLSTM、`E2` E2 Encoder＋LSTM（z+h蒸留）・Patchwise LSTM、`E1_b12_skip` E1 Encoder＋LSTM（h蒸留）・12層後1個スキップ。

| dataset・条件ID | 全体 mIoU (%) | Q1 | Q2 | Q3 | Q4 | Q5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DSEC `E0` | 59.725 | 55.250 | 61.080 | 62.614 | 56.742 | 51.439 |
| DSEC `E1` | 59.309 | 54.618 | 60.501 | 62.243 | 56.867 | 51.946 |
| DSEC `E1_convlstm` | 59.416 | 54.841 | 60.668 | 62.180 | 56.997 | 51.921 |
| DSEC `E2` | 59.798 | 55.296 | 61.040 | 62.784 | 56.866 | 52.131 |
| DSEC `E1_b12_skip` | 59.748 | 55.169 | 61.085 | 62.776 | 56.997 | 51.589 |
| M3ED `E0` | 36.720 | 25.401 | 46.965 | 50.492 | 49.463 | 47.505 |
| M3ED `E1` | 38.315 | 28.404 | 47.807 | 50.569 | 49.571 | 47.715 |
| M3ED `E1_convlstm` | 38.818 | 28.359 | 48.038 | 50.575 | 49.439 | 47.760 |
| M3ED `E2` | 37.844 | 27.472 | 47.551 | 50.458 | 49.456 | 47.476 |
| M3ED `E1_b12_skip` | 38.295 | 27.995 | 47.752 | 50.331 | 49.481 | 48.040 |

差分は受領値を保持。以下の「h−z」は受領した「z−自条件h」の符号だけを反転したもの。正なら連続履歴を使うh用headの精度が高い。

| dataset・条件ID | z−E0 全体 (pt) | z−E0 Q1 (pt) | h−z 全体 (pt) | h−z Q1 (pt) |
| --- | ---: | ---: | ---: | ---: |
| DSEC `E1` | -0.417 | -0.632 | +1.174 | +1.635 |
| DSEC `E1_convlstm` | -0.309 | -0.409 | +1.178 | +1.803 |
| DSEC `E2` | +0.073 | +0.046 | +0.321 | +0.633 |
| DSEC `E1_b12_skip` | +0.023 | -0.081 | +0.853 | +1.447 |
| M3ED `E1` | +1.595 | +3.003 | +0.386 | +0.706 |
| M3ED `E1_convlstm` | +2.098 | +2.958 | -0.217 | -0.382 |
| M3ED `E2` | +1.124 | +2.070 | -0.556 | -0.114 |
| M3ED `E1_b12_skip` | +1.575 | +2.593 | +0.227 | -0.150 |

Q1のz/h比較（12/07整理）。「z−E0/z」は訓練方式を変えたときのencoder出力差、「h−z」は同じStage 1モデルで各特徴専用headを使う読み出し差。前者はh生成だけ、後者は過去状態だけの因果効果には分解されていない。hの絶対値は保存済みh評価から読み、丸めたzと差から逆算しない。

| dataset・条件ID | Q1 z (%) | Q1 h (%) | z−E0/z (pt) | h−z (pt) |
| --- | ---: | ---: | ---: | ---: |
| DSEC `E1` | 54.618 | 56.253 | -0.632 | +1.635 |
| DSEC `E1_convlstm` | 54.841 | 56.644 | -0.409 | +1.803 |
| DSEC `E2` | 55.296 | 55.929 | +0.046 | +0.633 |
| DSEC `E1_b12_skip` | 55.169 | 56.615 | -0.081 | +1.447 |
| M3ED `E1` | 28.404 | 29.109 | +3.003 | +0.706 |
| M3ED `E1_convlstm` | 28.359 | 27.977 | +2.958 | -0.382 |
| M3ED `E2` | 27.472 | 27.357 | +2.070 | -0.114 |
| M3ED `E1_b12_skip` | 27.995 | 27.845 | +2.593 | -0.150 |

観測: M3EDは全4条件でzだけでもE0より全体+1.124〜+2.098、Q1+2.070〜+3.003ポイント。E1 PatchwiseのQ1はE0/z25.401%に対してE1/z28.404%、既存E1/h約29.109%で、E0からの改善の大きな部分が推論時に履歴を使わないzにも残る。M3ED ConvLSTMのzは全体38.818%で今回のz4条件中最高、同モデルhより+0.217ポイント。M3EDではhがzを全体・Q1で一律に上回るわけではない。一方DSECのzは全体でE0比−0.417〜+0.073、Q1で−0.632〜+0.046ポイントにとどまり、全4条件でh用headがz用headより全体・Q1とも高い。

解釈: M3EDでは「訓練時に時間モデルを介してencoderを学習し、推論ではzだけを使う」方式の実用候補としての価値が見える。ただしh蒸留からencoderへ戻る勾配、最適化、蒸留対象の変更などを個別に分離した証拠ではなく、「予測不能な教師損失が解消したから」と原因を断定しない。zには実行時の過去状態がなく、Q1の改善を同一物体の長期保持の証拠にしない。h−zも別々に学習したhead・特徴変換の比較であり、同一headでの連続−状態reset差とは異なる。単一seedで小差の有意性は未確認。DSECとM3EDの違いがあるため、一方だけでLSTM推論が不要・有効と一般化しない。

コード監査: 現行 `tools/run_stage1_common.py` はE0/E1ともmixed＋joined、同seed・更新数・train・初期encoder・正規化・AdamWレシピ・入力窓数を設定している。Random/Streamの抽出ロジックにも条件別の分岐はなく、sampling差を交絡として断定しない。一方、E0のz射影とE1のh射影、追加LSTM容量、encoderへの勾配経路、StreamのBPTT、全体gradient clippingの対象は変わる。これらをまとめた訓練方式の比較であり、時間依存の利用だけを分離するには同じ時間モデルを学習中に毎窓resetする等の追加対照が必要。今回は設定コードの確認で、全実checkpointの再hash・再照合を追加実施したものではない。

次候補はM3ED E0/z・E1/z・E1/hの同一自然低活動区間の出力を並べ、train時に得た表現改善と実行時の履歴保持を区別すること。長期保持の主張には同じモデル・headで低活動開始時1回resetの比較と同一物体の経過時間別精度が必要。今回その動画生成や追加学習は実施していない。

## 121. M3EDの観測後mask × Cross比較が全工程終了（2026-12-08受領）

ユーザーから前夜の実行終盤ログを受領。`Completed 8 memory-study Semantic jobs: /home/iASL/Arata_repo/EventState/outputs/stage2_memory_ablation_semantic_20261207/summary.json` と `Completed mask/Cross study` の両方が表示された。最終workerは `m3ed_E1_b12_skip_mem_mask_cross_h`、GPU 1、dispatchは `logs/dispatch-62ecaad479bd47579e8a28344f164860/`。直前の21:50 JSTは全体ETA、21:42 JSTも区間ETAであり、実際の完了時刻として確定しない。

対象は全行E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM・12層後1個スキップ、seed 0。条件IDは `E1_b12_skip_mem_base`（通常）、`E1_b12_skip_mem_mask`（観測後mask）、`E1_b12_skip_mem_cross`（Cross）、`E1_b12_skip_mem_mask_cross`（両方）。元の共通Stage 1 M3ED train3・99,999更新重み `outputs/stage1_final_skip_full_20261128/m3ed_E1_b12_skip_w1/checkpoints/step_00099999.pt` を同じ初期化元としてmodel-onlyで読み、optimizer/scheduler/状態を新規にして各10,000更新を追加する。各99更新のsmokeも同じ元重みから独立に行う。[実行条件](memory_ablation.md)

Stage 1出力は `outputs/stage1_memory_ablation_smoke_20261207/` と `outputs/stage1_memory_ablation_full_20261207/`。Semanticはbackbone凍結・各特徴専用linear CE・3 train／公開val2、InternImage由来11クラス疑似ラベル、50 epochのval-best head。各モデルのz/h計8件を学習・評価し、各h headは同じbackbone/headで毎窓resetも評価する。zはLSTMを実行しないencoder-only読み出し。全体・活動量Q1〜Q5を同じ対象で評価する。

| dataset・条件ID・条件名 | 読み出し | 全体mIoU (%) | 受領範囲 |
| --- | --- | ---: | --- |
| M3ED `E1_b12_skip_mem_mask_cross` E1 Encoder＋LSTM（h蒸留）・12層後スキップ・観測後mask＋Cross | h・履歴保持 | 38.104 | 最終workerの小数第3位までのログ表示 |

出力は `outputs/stage2_memory_ablation_semantic_20261207/summary.json`、各 `{dataset}_{condition}_{feature}/verified.json`、親pipelineは `outputs/memory_ablation_20261207/`、起動ログは `outputs/memory_ablation_20261207.log`。コード上、全smoke・追加Stage 1の正常終了と照合、その後の全h/z worker・h毎窓reset・最終比較照合を経て親の完了印を作り、最後の全工程完了メッセージを表示する。この正常終了ログからM3ED既定比較の完了を確認した。こちらから親 `_SUCCESS` やraw JSON/重み/hashを直接再取得したわけではない。

残り7件の全体mIoU、全条件のQ1〜Q5、通常対照との差・h−z・履歴保持−毎窓resetは未受領。38.104%を追加学習なしの旧h精度とだけ比較してmask/Crossの効果を断定せず、同じ追加学習予算の通常対照と比較する。DSEC別tagの追加run、旧Intra/Cross全4損失比較、自然低活動開始時1回reset・同一物体の保持時間評価は今回の完了ログの対象外。

## 122. M3ED観測後mask × Crossの全体・活動5群・z/h・履歴結果（2026-12-08）

ユーザーが§121のサーバーsummaryから表示した全4条件×5指標×6群を受領。seed 0、M3ED共通Stage 1 train3、同じ最終12層後スキップE1の99,999更新重みから各10,000更新を追加。各99更新smokeも通過済みの全工程終了ログを前節で確認。全行E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM・12層後1個スキップ、基本cosine1＋正規化MSE1、Intra0、Cross有効時係数4。観測後maskはclip確率0.5・空間25%目標・prefix11窓→欠測4窓→回復1窓、学生だけに適用し、教師と全token基本損失重みは固定した。optimizer/scheduler/状態は全条件で新規開始。

下流は各backbone凍結・z/h専用linear CE head、seed0、3 train／公開val2（Rittenhouse・UCity、InternImage 11クラス疑似ラベル）、50 epochのval-best。zはencoder-only、hは履歴保持。同じh用head/backboneで毎窓resetも評価した。出力は `outputs/stage2_memory_ablation_semantic_20261207/summary.json` と各 `m3ed_{condition}_{feature}/verified.json`、Stage 1は `outputs/stage1_memory_ablation_full_20261207/`。主対照は同じ追加学習予算の `E1_b12_skip_mem_base` であり、追加学習前の旧h値を主対照にしない。[全受領値・条件・差分](evaluation_records/20261208_memory_ablation_semantic_received.json)。raw JSON・重み・head・支持数hashはこちらから直接再取得していない。

以下のmIoUは%、差はpt。受領値はいずれも小数第3位まで独立に丸められており、表示値の差と保存済み差分が約0.001ptずれる場合がある。条件IDの接頭辞は全て `E1_b12_skip_mem_`。

| 条件ID・条件名 | 指標 | 全体 | Q1 | Q2 | Q3 | Q4 | Q5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `E1_b12_skip_mem_base` 通常対照 | z (%) | 38.248 | 28.027 | 47.648 | 50.272 | 49.378 | 47.876 |
| `E1_b12_skip_mem_base` 通常対照 | h 履歴保持 (%) | 38.563 | 27.879 | 48.572 | 50.960 | 49.938 | 48.270 |
| `E1_b12_skip_mem_base` 通常対照 | h 毎窓reset (%) | 38.009 | 27.001 | 48.136 | 50.876 | 50.065 | 48.449 |
| `E1_b12_skip_mem_base` 通常対照 | 保持−reset (pt) | 0.554 | 0.878 | 0.436 | 0.085 | -0.127 | -0.179 |
| `E1_b12_skip_mem_base` 通常対照 | h−z (pt) | 0.315 | -0.148 | 0.924 | 0.689 | 0.560 | 0.394 |
| `E1_b12_skip_mem_mask` 観測後maskのみ | z (%) | 38.032 | 27.314 | 47.578 | 50.268 | 49.393 | 47.990 |
| `E1_b12_skip_mem_mask` 観測後maskのみ | h 履歴保持 (%) | 38.106 | 27.215 | 48.338 | 50.887 | 49.826 | 48.208 |
| `E1_b12_skip_mem_mask` 観測後maskのみ | h 毎窓reset (%) | 37.661 | 26.090 | 47.980 | 50.775 | 49.930 | 48.381 |
| `E1_b12_skip_mem_mask` 観測後maskのみ | 保持−reset (pt) | 0.444 | 1.125 | 0.358 | 0.112 | -0.104 | -0.174 |
| `E1_b12_skip_mem_mask` 観測後maskのみ | h−z (pt) | 0.073 | -0.099 | 0.761 | 0.619 | 0.434 | 0.218 |
| `E1_b12_skip_mem_cross` Crossのみ | z (%) | 38.269 | 28.050 | 47.655 | 50.274 | 49.390 | 47.890 |
| `E1_b12_skip_mem_cross` Crossのみ | h 履歴保持 (%) | 38.575 | 27.910 | 48.567 | 50.943 | 49.928 | 48.276 |
| `E1_b12_skip_mem_cross` Crossのみ | h 毎窓reset (%) | 38.067 | 27.061 | 48.186 | 50.941 | 50.142 | 48.516 |
| `E1_b12_skip_mem_cross` Crossのみ | 保持−reset (pt) | 0.509 | 0.849 | 0.381 | 0.002 | -0.214 | -0.240 |
| `E1_b12_skip_mem_cross` Crossのみ | h−z (pt) | 0.307 | -0.140 | 0.912 | 0.669 | 0.538 | 0.386 |
| `E1_b12_skip_mem_mask_cross` 観測後mask＋Cross | z (%) | 38.042 | 27.330 | 47.584 | 50.270 | 49.400 | 48.000 |
| `E1_b12_skip_mem_mask_cross` 観測後mask＋Cross | h 履歴保持 (%) | 38.104 | 27.219 | 48.321 | 50.873 | 49.819 | 48.214 |
| `E1_b12_skip_mem_mask_cross` 観測後mask＋Cross | h 毎窓reset (%) | 37.730 | 26.163 | 48.034 | 50.839 | 50.001 | 48.446 |
| `E1_b12_skip_mem_mask_cross` 観測後mask＋Cross | 保持−reset (pt) | 0.374 | 1.056 | 0.287 | 0.034 | -0.182 | -0.232 |
| `E1_b12_skip_mem_mask_cross` 観測後mask＋Cross | h−z (pt) | 0.062 | -0.111 | 0.737 | 0.603 | 0.419 | 0.214 |

通常対照との差（表示値から計算）:

| 条件ID・条件名 | z 全体Δ (pt) | z Q1Δ | h 全体Δ | h Q1Δ | reset Q1Δ | 履歴差 Q1Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `E1_b12_skip_mem_mask` 観測後maskのみ | -0.216 | -0.713 | -0.457 | -0.664 | -0.911 | +0.247 |
| `E1_b12_skip_mem_cross` Crossのみ | +0.021 | +0.023 | +0.012 | +0.031 | +0.060 | -0.029 |
| `E1_b12_skip_mem_mask_cross` 観測後mask＋Cross | -0.206 | -0.697 | -0.459 | -0.660 | -0.838 | +0.178 |

観測: maskはh全体−0.457pt・Q1−0.664ptで、hの全5活動群も通常対照より低い。両方もh全体−0.459pt・Q1−0.660pt。Crossのみはh全体+0.012pt・Q1+0.031ptの小差で、同seedの順位以外の改善根拠は得られていない。Crossをmaskへ加えたh全体差は−0.002pt、Q1差は+0.004ptで、今回Crossがmaskの低下を回復したとは判断しない。

maskのQ1は履歴保持27.879→27.215%（−0.664pt）、毎窓reset27.001→26.090%（−0.911pt）。保持−reset差は0.878→1.125pt（+0.247pt）へ広がったが、両方の精度が下がりreset側の低下が大きかったための拡大である。これを記憶能力や認識回復の改善とは呼ばない。全4条件でQ1のhはz未満、Q4/Q5の履歴保持−resetは負。状態の過去依存はあるが、全活動域で有益な読み出しとは限らない。古い状態の残留・過平滑化・位置ずれは未検証の原因仮説。

zもmaskで全体−0.216pt・Q1−0.713pt、両方で全体−0.206pt・Q1−0.697ptなので、低下をhの読み出しだけへ限定しない。この設定でのmask／Cross採用を支持する精度向上は未確認。結論は同初期重みから追加10,000更新・今回の観測後mask・Cross4・seed0・M3ED疑似ラベル公開valに限定し、mask一般・TESPEC型tube・関係損失一般を否定しない。

次は新しい学習条件を直ちに増やさず、4条件のStage 1基本h損失・教師cosine・有限勾配・Cross/base勾配比・mask実適用率と適格率を回収する。その後、通常対照とmaskのみで同じ自然低活動区間のz／h保持／同一h-headで開始時1回resetを比較し、同一物体の経過秒数・移動・退出後偽残存を確認する候補。今回、追加学習・動画生成・状態介入の新規実行は行っていない。

## 123. M3ED mask × CrossのStage 1 loss・教師cosine・勾配比・実mask率（2026-12-08）

ユーザーが4条件の保存済みStage 1ログをstdlibで集計した値を受領。条件・seed0・split・元99,999更新から各10,000更新の継続学習・教師・下流出力との対応は§121–122と同じ。全行E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM・12層後1個スキップ、M3ED共通train3。lossと教師cosineは本学習の直近1,000更新内（steps 9001–10000）の50記録点平均、mask率は本学習全501記録点平均。勾配診断はsmoke99更新・99記録点だけであり、本学習後半の比ではない。最初の通常対照の見出しは貼付から欠けているが、full/smoke両ログ名が `mem_base` を明示している。[全受領値・ログパス・集計範囲](evaluation_records/20261208_memory_ablation_training_diagnostics_received.json)

本学習ログrootは `outputs/stage1_memory_ablation_full_20261207/logs/dispatch-082f2a79c2f64d788a5547a569485f18/`、smokeは `outputs/stage1_memory_ablation_smoke_20261207/logs/dispatch-320d39fb92734de3ad7608ccdf14d277/`。各ファイル名は `m3ed_{condition}_w1.log`。生ログとhashはこちらから再取得していない。以下の勾配比は同stepの射影後h予測特徴に対するnorm比を計算してからmedian/p95を取った値。パラメータ勾配比や方向一致の指標ではない。

| 条件ID・条件名 | total loss | 基本h loss | Cross生loss | 係数込みCross loss | 射影後h–教師cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| `E1_b12_skip_mem_base` 通常対照 | 0.0608278 | 0.0608278 | 0 | 0 | 0.979724 |
| `E1_b12_skip_mem_mask` 観測後maskのみ | 0.0633649 | 0.0633649 | 0 | 0 | 0.978879 |
| `E1_b12_skip_mem_cross` Crossのみ | 0.0619427 | 0.0609235 | 0.000254824 | 0.00101929 | 0.979693 |
| `E1_b12_skip_mem_mask_cross` 観測後mask＋Cross | 0.064546 | 0.0634584 | 0.000271917 | 0.00108767 | 0.978846 |

smokeでのCross/base勾配norm比（無次元、係数込みはCross係数4を適用）:

| 条件ID・条件名 | 生Cross median | 生Cross p95 | 係数込み median | 係数込み p95 | 有効記録 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `E1_b12_skip_mem_base` 通常対照 | 0 | 0 | 0 | 0 | 99/99 |
| `E1_b12_skip_mem_mask` 観測後maskのみ | 0 | 0 | 0 | 0 | 99/99 |
| `E1_b12_skip_mem_cross` Crossのみ | 0.018332 | 0.0205009 | 0.0733297 | 0.0820046 | 99/99 |
| `E1_b12_skip_mem_mask_cross` 観測後mask＋Cross | 0.0190155 | 0.0225365 | 0.0760607 | 0.090146 | 99/99 |

maskとmask＋Crossの実mask率は受領した全表示値が一致した。以下は記録点平均であり、全10,000更新の厳密平均ではない。

| 条件ID・条件名 | 適用clip (%) | 空間選択・全clip平均 (%) | prefix適格patch (%) | 全時空間欠測 (%) |
| --- | ---: | ---: | ---: | ---: |
| `E1_b12_skip_mem_base` 通常対照 | NA（無効） | NA（無効） | NA（無効） | NA（無効） |
| `E1_b12_skip_mem_mask` 観測後maskのみ | 50.2994 | 12.509 | 88.2945 | 3.12724 |
| `E1_b12_skip_mem_cross` Crossのみ | NA（無効） | NA（無効） | NA（無効） | NA（無効） |
| `E1_b12_skip_mem_mask_cross` 観測後mask＋Cross | 50.2994 | 12.509 | 88.2945 | 3.12724 |

観測: 適用clip約50.30%、全clip平均の空間選択12.509%、適用clip内の換算約24.87%、全時空間欠測3.12724%は、設定の確率0.5・空間25%・4/16窓と整合する。prefix適格率88.2945%は平均的に広い領域が候補だったことを示す。集計値からはmask未適用や候補枯渇の強い兆候はないが、同じ物体を過去に観測したことやmask座標の妥当性まで保証しない。

Crossはsmokeで非ゼロ勾配を出している。係数込み中央値は基本勾配の7.33297%／7.60607%、p95は8.20046%／9.0146%。本学習のCross加重lossは基本lossの約1.673%／1.714%。この射影特徴・初期99更新の範囲で基本勾配を圧倒した所見ではない。ただし方向・パラメータ空間・本学習後半は未測定で、「Crossが弱すぎる」「係数を何倍にすれば改善する」とまでは言えない。

基本lossはmaskで通常比約+4.17%、Crossのみで約+0.16%、両方で約+4.32%。mask学習時は入力自体が難しくなっているため、この差を通常入力での表現劣化の独立証拠にしない。今回の基本損失はcosine1＋正規化ベクトルの二乗L2和MSE1であり、非零normのtokenでは概ね `Lbase=3*(1-cosine)`。loss増加とcosine低下はほぼ同じ統計の表現で、独立な二つの証拠として数えない。全token・projector込みのcosine約0.98は、低活動の同一物体認識やhのlinear可読性が十分であることも保証しない。

§122の下流結果と合わせ、今回のmask／Crossの設定が通常対照より認識を改善した根拠はない。次の提案は、追加学習の前に共通train内の同じ短い固定clipを全4モデルでmask無効・同じ履歴初期化条件で診断し、射影後hの現在教師整合を比べること。必要なら同じclip・同じmaskを用いる対評価とprefix／欠測patch／その他の分解を追加する。その後、通常とmaskの自然低活動の同一物体をz/h保持/開始時1回resetで比較する。新しい係数sweepやmask条件追加、GPU推論は今回実行していない。

## 124. M3ED系列長・勾配範囲3条件の全工程終了ログ（2026-12-09）

ユーザーから `Completed 6 sequence-length Semantic heads (2 reused)` と `Completed sequence-length study` を受領。数値はまだ受領していない。[終了ログと条件の記録](evaluation_records/20261209_sequence_length_completion_received.json)。実装は `d0c1711`、[実行条件](sequence_length_study.md)。全行E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM・12層後1個スキップ、seed0、mask/Crossなし。

| 条件ID・条件名 | seq len | Random＋Stream | 勾配切断 |
| --- | ---: | ---: | --- |
| `E1_b12_skip_seq16` 通常対照 | 16 | 2＋2 | clip境界 |
| `E1_b12_skip_seq32_d16` 32窓・勾配16窓 | 32 | 1＋1 | 16窓ごと |
| `E1_b12_skip_seq32` 32窓・勾配32窓 | 32 | 1＋1 | clip境界 |

Stage 1はM3ED共通train3、同じ元99,999更新checkpointからmodel-only初期化、optimizer/scheduler/状態は新規、各99更新smokeと独立した追加10,000成功更新。64窓/optimizer試行で、AMP skip時の実入力数はtraining_summaryから別途確認する。Semanticはbackbone凍結・z/h専用linear head、3 train／公開val2、InternImage由来11クラス疑似ラベル。既存T16対照のh/z2件を再利用し、新規4headを含む計6件と、各hの同一head毎窓resetを正常終了したことをログから確認した。親終了メッセージはsmoke/fullの成功印、下流の全成果物・reset・比較の最終照合を経た後に出力される。

集計は `/home/iASL/Arata_repo/EventState/outputs/stage2_sequence_length_semantic_20261208/summary.json`。Stage 1出力は `outputs/stage1_sequence_length_smoke_20261208/` と `outputs/stage1_sequence_length_full_20261208/`、親は `outputs/sequence_length_20261208/`。こちらからraw JSON・hash・完了印を直接再取得したわけではない。

次は全体・Q1〜Q5のz/h/reset/h−z・履歴保持−resetを回収し、同じ32窓の `seq32` 対 `seq32_d16` を中心に勾配範囲の効果を調べる。全体の終了を精度改善の証拠とは扱わない。自然低活動開始時1回reset、同一物体の経過時間別評価は今回の実施範囲外。

## 125. M3ED系列長・勾配範囲3条件の全体・活動5群・z/h・履歴結果（2026-12-09）

ユーザーが§124のsummaryから表示した3条件×5指標×6群の90値と、T32の勾配32窓−勾配16窓のh差6群を受領。[全受領値・独立丸め・派生差](evaluation_records/20261209_sequence_length_semantic_received.json)。全行E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM・12層後1個スキップ、seed0、M3ED共通Stage 1 train3、元99,999更新重みから各追加10,000成功更新、mask/Crossなし。予定64窓/optimizer試行。実optimizer_attempts/skips/input_frames_seen・Stage 1終盤loss・実VRAM/時間は今回未受領。

下流はbackbone凍結・z/h専用linear CE head・50epoch val-best、M3ED 3 train／公開val2（Rittenhouse/UCity）、InternImage由来11クラス疑似ラベル。保持/resetは同じh head、z/hはそれぞれ専用headであり、二つの差は同じ介入ではない。`seq16` 通常対照（T16/R2+S2）、`seq32_d16` 32窓・勾配16窓（T32/R1+S1）、`seq32` 32窓・勾配32窓（T32/R1+S1）。再利用したT16の30値は、前回mem_baseの対応30値と完全一致した。

| 条件ID | 指標 | 全体 | Q1 | Q2 | Q3 | Q4 | Q5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `E1_b12_skip_seq16` | z (%) | 38.248 | 28.027 | 47.648 | 50.272 | 49.378 | 47.876 |
| `E1_b12_skip_seq16` | h保持 (%) | 38.563 | 27.879 | 48.572 | 50.960 | 49.938 | 48.270 |
| `E1_b12_skip_seq16` | h毎窓reset (%) | 38.009 | 27.001 | 48.136 | 50.876 | 50.065 | 48.449 |
| `E1_b12_skip_seq16` | 保持−reset (pt) | 0.554 | 0.878 | 0.436 | 0.085 | -0.127 | -0.179 |
| `E1_b12_skip_seq16` | h−z (pt) | 0.315 | -0.148 | 0.924 | 0.689 | 0.560 | 0.394 |
| `E1_b12_skip_seq32_d16` | z (%) | 38.283 | 28.056 | 47.654 | 50.240 | 49.356 | 47.882 |
| `E1_b12_skip_seq32_d16` | h保持 (%) | 38.595 | 27.938 | 48.589 | 50.923 | 49.913 | 48.255 |
| `E1_b12_skip_seq32_d16` | h毎窓reset (%) | 37.991 | 27.017 | 48.057 | 50.695 | 49.883 | 48.304 |
| `E1_b12_skip_seq32_d16` | 保持−reset (pt) | 0.604 | 0.922 | 0.532 | 0.228 | 0.030 | -0.049 |
| `E1_b12_skip_seq32_d16` | h−z (pt) | 0.312 | -0.118 | 0.935 | 0.683 | 0.557 | 0.372 |
| `E1_b12_skip_seq32` | z (%) | 38.329 | 28.096 | 47.661 | 50.251 | 49.362 | 47.881 |
| `E1_b12_skip_seq32` | h保持 (%) | 38.641 | 27.999 | 48.575 | 50.925 | 49.906 | 48.244 |
| `E1_b12_skip_seq32` | h毎窓reset (%) | 38.027 | 27.058 | 48.056 | 50.701 | 49.882 | 48.302 |
| `E1_b12_skip_seq32` | 保持−reset (pt) | 0.613 | 0.941 | 0.518 | 0.224 | 0.024 | -0.058 |
| `E1_b12_skip_seq32` | h−z (pt) | 0.311 | -0.096 | 0.914 | 0.673 | 0.544 | 0.363 |

同じ32窓の勾配32窓−勾配16窓について、提供されたh差は全体+0.046／Q1+0.061／Q2−0.014／Q3+0.002／Q4−0.007／Q5−0.010pt。Q5は表示済みhを減算すると−0.011ptだが、未丸め値からの差と各スコアは独立に丸められているため、提供差−0.010ptを保持する。その他の±0.001ptのずれも同様に扱い、差の表示を計算値で上書きしない。

観測：T32同士のz差も全体+0.046／Q1+0.040pt。報告されたh−zの差は全体0.312→0.311（−0.001pt）、Q1−0.118→−0.096（+0.022pt）。同一h-headの履歴差は全体0.604→0.613（+0.009pt）、Q1 0.922→0.941（+0.019pt）にとどまる。Q1は全3条件でh<z。T16→T32 fullではh全体+0.078／Q1+0.120pt、z全体+0.081／Q1+0.069ptで、全体の改善はh特有の増加ではない。mask実験とは違い保持側の絶対精度も小さく上がっており、reset側を落としただけの差拡大ではない。

解釈：この単seed・既存重みから追加1万更新・16→32窓の範囲では、勾配範囲を延ばすだけで自然低活動の認識が大きく改善する根拠は得られなかった。統計検定をしていないため「有意差なし」とは記載しない。zの増分と同程度だからといって改善原因をencoderだけへ確定せず、別head選択・小差・AMP skipによる実予算差未確認を残す。同一head reset差は履歴依存性の証拠だがcold startの分布差も含み、何秒同一物体を保持したかの直接証拠ではない。状態値は元からStream clip間で継承しており、今回記憶可能時間が16→32窓へ倍増したという意味でもない。40ms窓なら32窓約1.28秒で、他系列はtimestampで確認し、数十秒のBPTT一般まで否定しない。

次の提案は、seq64/128の大規模sweepより、T16とT32 fullの2モデルで同じ自然低活動の同一物体についてz/h保持/開始時1回resetと経過時間別認識を比較し、保持・更新・読み出しのどこで崩れるかを絞ること。その後必要なら、保持更新則や読み出し、または等予算を再設計した1段階の長さ延長を比較する。未実装・未起動。

出力は `outputs/stage2_sequence_length_semantic_20261208/summary.json`、Stage 1は `outputs/stage1_sequence_length_full_20261208/`。raw JSON/重み/hashは直接再取得せず、受領した表示値を正本記録へ保存した。自然低活動開始時1回reset・物体追跡は今回の評価範囲外。

## 126. T16／T32自然低活動レビュー：前方車の出力保持が崩れる（2026-12-09受領）

ユーザーから `/Users/at/Downloads/sequence_retention_review_20261209/` を受領。サーバー出力は `/home/iASL/Arata_repo/EventState/outputs/sequence_retention_review_20261209/`、完了記録2026-12-09 10:26:54 JST。seed0、`E1_b12_skip_seq16`／`E1_b12_skip_seq32`、共通E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM・12層後1個スキップ。M3ED共通train3で学習した既存checkpoint・z/h専用headを再利用し、公開val2内の既知2区間を再推論した。新規学習は0。参照はInternImage由来11クラス疑似ラベルで、instance GTではない。

親と両run完了印、MP4/CSV/metrics JSON/HDF5計8ファイルのSHA-256、plan、native動画PTS・CSV時計をローカルで照合。Rittenhouse1,001＋UCity1,516＝2,517入力、全入力にRGBと疑似GTがある。表示前にも系列先頭から6,268／6,313入力の状態更新を行ったreceipt。reset前126入力は各系列のkeep/reset予測指標が完全一致し、介入はQ1最初の入力前に各1回だけ。原checkpoint/head本体は転送対象外で、重みSHAは保存receipt間照合まで。

前回未回収だった実学習予算は受領plan内training receiptにあり、両条件とも成功10,000更新、optimizer試行10,001、AMP skip1、実入力640,064窓、world_size1で一致する。[受領plan](evaluation_records/20261209_sequence_retention_plan_received.json)。

以下は対象低活動区間だけの車IoU（%）。Rittenhouseはsource255.84–285.88秒・751入力、UCity257.56–308.20秒・1,266入力。開始前／終了後の別Q1を混ぜず、窓終端 `onset < timestamp <= end` で集計。全画面の混同行列合算から再計算し、保存指標と1e-12未満で一致。

| 系列 | 条件ID・条件名（全行E1 Encoder＋LSTM、h蒸留、12層後スキップ） | z | h保持 | 開始1回reset | 保持−reset (pt) |
| --- | --- | ---: | ---: | ---: | ---: |
| Rittenhouse | `E1_b12_skip_seq16` T16 | 37.905 | 37.935 | 37.618 | +0.316 |
| Rittenhouse | `E1_b12_skip_seq32` T32 | 39.114 | 39.014 | 38.650 | +0.364 |
| UCity | `E1_b12_skip_seq16` T16 | 25.766 | 25.503 | 25.507 | −0.004 |
| UCity | `E1_b12_skip_seq32` T32 | 26.374 | 26.059 | 26.061 | −0.002 |

UCityのh保持車IoUは開始0–1秒のT16 80.133／T32 80.112%から、5–10秒13.942／14.276%、10–20秒16.316／16.566%へ低下。5–10秒のT32は車recall20.411%、車GTの53.010%を道路へ分類する。source277.56秒（動画25秒、開始後20秒）のRGBには前方車が見え、参照も車だが、全6予測の車体大部分は道路。T16→T32の区間全体車IoU差はRittenhouse h+1.079／z+1.209pt、UCity h+0.555／z+0.608ptで、記憶特有の増加とはいえない。

さらに動画を見た後に選んだposthoc固定ROI `[330,390)×[245,305)`（元画像640×352上、車体内部60×60）を整数予測HDF5から再集計。7配列の抽出形状・byte数を照合。開始後 `(5,40]`秒の875入力×3,600＝3,150,000画素は全て疑似GT car。このROIで5–10秒のh保持車recallはT16 0.834／T32 1.489%、車→道路99.166／98.511%。10–20秒も車recall1.176／1.686%。zも低下するが同時間のhよりやや高い。固定領域であり同一物体追跡や車全体の無作為スコアではない。40秒以降は前方車移動でcar支持が減り、recoveryのcar支持は0。

このROIでkeep/resetの予測マスクが最後に異なるのは開始後T16 0.88／T32 0.72秒。その後は各入力・各画素で完全一致。画面内全車recallのkeep/reset差が、それ以降の全Q1入力で0.1pt以下になる時刻はUCity0.44／0.52秒、Rittenhouse5.76／5.12秒。これは出力への開始前履歴の影響で、内部h/cの同一性・忘却時間ではない。完全無イベントでもなく、Q1全入力のイベント数は正。

解釈：すでに認識していた前方車を自然低活動中の出力へ十分維持できない課題を確認できた。現在の輪郭・文脈への依存が強い仮説と整合するが、内部情報消失／zとの混合／head読出し不能は未分離。単seed・2選択区間・疑似ラベルで、LSTMやRGB蒸留一般の不可能性は結論しない。既存の「Semantic誤差を時系列部へ戻す同構造・等予算の履歴あり／reset微調整」や、状態保持と読出し混合の介入を次候補とする。今回追加学習・GPU再推論はしていない。

[全体・時間別の解析と抽出画像](sequence_retention_analysis_20261209.md)、[全受領値・同一性](evaluation_records/20261209_sequence_retention_received.json)、[固定ROI・抽出検証](evaluation_records/20261209_sequence_retention_roi_received.json)。

## 127. 同じh用headのz／再帰枝αu診断：低活動の失敗中は再帰枝も道路支持（2026-12-09受領）

ユーザーから `/Users/at/Downloads/sequence_branch_attribution_20261209/` を受領。サーバー出力 `/home/iASL/Arata_repo/EventState/outputs/sequence_branch_attribution_20261209/`、完了2026-12-09 13:10:47 JST。seed0、`E1_b12_skip_seq16`／`E1_b12_skip_seq32`、共通E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM・12層後1個スキップ。M3ED共通train3で学習した既存重みと各モデル自身のh用linear headを公開val2の既知2区間へ再利用、新規学習0。参照はInternImage由来11クラス疑似ラベル。source受領planで両モデルの追加学習は成功10,000更新、試行10,001、AMP skip1、実入力640,064窓で一致する。

元retentionと同じRittenhouse1,001／UCity1,516入力を系列先頭から更新し、低活動開始時に1回だけresetする比較を維持。親と両run成功印、8成果物SHA-256、元retentionのplan/8成果物とreceipt、native動画PTS・CSV時計を照合した。原重み本体は未転送で、checkpoint/head hashはreceipt間の照合まで。元retentionの実h予測と今回actualは全8系列で全画素一致。native `h=z+αu` 誤差0、特徴丸め/AMP補正込みの全11クラス再構成logit誤差0・argmax不一致0。FP32成分和のみの最大誤差1.144409e−5、near-tieで最大1画素差。実低精度対FP32のargmax差は最大0.049272%／入力。車体崩壊を数値精度差では説明できない。

uは最終PatchwiseLSTM出力射影直後・skip加算前の特徴で、現在入力と過去状態の両方を含む。蒸留projectorや内部cell cではない。同じh用headで車−道路logitへのz、αu、bias一度分、FP32基準、特徴丸め差、AMP差、実評価を分けた。z専用headとの精度比較ではない。以下はUCityのposthoc固定ROI `[330,390)×[245,305)` 内参照car画素のT32・履歴保持。画素の寄与合計／総支持画素数で計算。正は車支持、負は道路支持。実hにはbiasと精度補正も入る。

| 低活動開始後 | z logit | αu logit | bias | 実h logit | 車recall% |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0–1秒 | +4.938 | +2.844 | −0.375 | +7.404 | 99.912 |
| 1–5秒 | −0.961 | +3.326 | −0.375 | +1.988 | 63.687 |
| 5–10秒 | −11.665 | −1.214 | −0.375 | −13.255 | 1.489 |
| 10–20秒 | −11.470 | −1.393 | −0.375 | −13.238 | 1.686 |
| 20–30秒 | −4.251 | +0.958 | −0.375 | −3.670 | 45.010 |
| 30–40秒 | −10.590 | −0.023 | −0.375 | −10.988 | 8.358 |

1–5秒は再帰枝がzの道路支持を補うが、5–20秒は再帰枝自体も道路支持へ変わる。T16も5–10秒のz／αu／実hが−12.089／−1.051／−13.518、10–20秒が−11.911／−1.385／−13.674で同傾向。5–10／10–20秒のT32 αu+bias平均は−1.589／−1.768で、zを単に抑えるだけでは固定headの平均車−道路marginは正にならない。ただし領域平均・2クラス差上の診断で、全クラス予測のgate実験ではない。20–30秒には再帰枝が再び正だがzの負寄与に足りない。ROI内参照car支持は0–1秒87.18%、5–40秒100%であり、支持集合が違う前後差を原因の寄与率へ変換しない。

UCity全画面の参照car画素でもT32 αu平均は0–1秒+2.059、5–10秒−0.415、10–20秒−0.524。RittenhouseのQ1全体はαuがT16 +1.452／T32 +1.320と正で、場面ごとに異なる。UCity ROIの5–40秒におけるαu保持−開始resetの加重平均差はT16 −1.20e−8／T32 −1.61e−7 logit、各入力の平均差の絶対値最大は2.52e−6／9.81e−6。これは開始前履歴が読み出しへ残す影響の小ささで、現在入力からは両状態とも更新され、内部h/cの一致や完全な無履歴を意味しない。学習済みαはT16 −0.94806737／T32 −0.92712146。学習可能な出力射影とheadがあり、αの符号単独では枝の善悪を判断しない。モデル間は別headなのでlogit絶対値をそのまま能力順位にしない。

解釈：今回の失敗は「正しい車の記憶がzに押し負けるだけ」では説明できず、低活動中の再帰出力をタスクへ有用に保つことが次の検証課題。内部cellへの情報消失／出力ゲート／射影／headのいずれが原因かは未確定。単seed・選択2区間・疑似GT・posthoc固定ROI・非追跡であり、RGB蒸留やLSTM一般を否定しない。次候補は同構造・等予算の履歴あり／毎窓reset Semantic共同微調整や、保持・更新・読み出しの介入。改善保証はなく、今回新しい学習や構造変更・追加GPU処理は実施していない。

[解析と画像](sequence_branch_analysis_20261209.md)、[全受領値・整合性](evaluation_records/20261209_sequence_branch_attribution_received.json)、[受領plan](evaluation_records/20261209_sequence_branch_attribution_plan_received.json)、[ローカル再集計script](evaluation_records/20261209_sequence_branch_attribution_recompute.py)。

## 128. Semantic共同微調整の履歴保持／毎窓reset対照を実装（2026-12-09、実測前）

§127の診断後、ユーザー依頼でSemantic CEをencoder＋LSTM＋linear headへ返す比較を実装。[全条件・実行手順](semantic_joint_finetuning.md)。精度結果を受領した記録ではなく、下記は実行可能な実験設計とローカル検証の記録。

| 条件ID・条件名（共通E1 Encoder＋LSTM〈h蒸留〉・12層後スキップ・Semantic共同微調整） | 時系列学習 | 主評価 |
| --- | --- | --- |
| `E1_b12_skip_semft_keep` 履歴保持 | Random clip内BPTT＋Stream系列内carry／32窓境界detach | 連続推論 |
| `E1_b12_skip_semft_reset` 毎窓リセット | 両branchとも毎窓直前にstate=None | 毎窓reset推論 |

M3ED共通train3のみで更新、公開val2評価、InternImage由来11クラス疑似ラベル、seed0。両者同じ追加1万更新済み `E1_b12_skip_seq32` checkpointと既存h headから初期化する。source headは過去のval選択済みであり、未使用holdoutとは扱わない。sourceは `outputs/sequence_retention_review_20261209/plan.json` から取得して元Stage 1／Semantic receipt・hash・データsnapshotまで再照合。Random1＋Stream1のT32、64窓/update。smoke各3更新後、共通初期値へ戻して本学習各1,000更新・64,000入力窓、fresh AdamW、encoder/LSTM LR1e-5／head LR1e-4、weight decay0.01、gradient clip1.0、BF16・GradScalerなし。Randomはラベルを含むclip、Streamは未ラベルも連続更新して32窓未満の系列端数だけ除外。Semantic CEを全有効画素で正規化し、RGB・mask・Crossなし。eval modeでdropout無効・勾配有効、encoder/LSTM/headの勾配と初回実更新量を検査する。

実スケジュール・正規化入力tensor・ラベル／支持・初期値hashが両armで一致し、成功更新＝optimizer試行＝予定更新・入力64×更新数を要求。非有限値はskipせず失敗保存。固定最終checkpointを評価し、新しいval選択はしない。既存成果物は不変、成功工程はhash照合再利用、失敗partialは保全して新attemptを共通初期値から実行する。

評価は全nativeval2の全体・Q1〜Q5／系列別pooled confusion・mIoU・car IoU／recall・車→道路。keep学習には同じheadの毎窓resetと自然2区間の開始1回resetも追加する。既知区間のprefix/Q1/recovery・経過秒bin・固定ROI・参照非car上のcar FP率を保存。主要な学習比較はkeep-trained連続対reset-trained毎窓resetで、同一headの履歴差だけでは保持改善を判定しない。評価は直近retentionと同じFP32 backbone／h特徴FP16丸め／head FP16 AMPでそろえる。旧全val凍結cache評価のAMP backboneとは精度経路が異なり、元mIoUは参考値とする。タスク適応と汎用凍結probeを区別し、instance追跡や内部cell保持を直接立証したとは扱わない。

サーバー同期後 `bash tools/run_semantic_joint.sh --follow --gpus 0,1,2` でCPU数値テスト→smoke→本学習→評価→予算/支持照合まで実行する。空きGPU最大2枚並列、ライブログ・現在工程の実測ETA/JSTを表示。ログ `outputs/semantic_joint_20261209.log`、出力 `outputs/semantic_joint_20261209/summary.json`。Macではclean HEADへ今回の変更だけを重ねた環境で軽量39件、全Python構文・shell構文・plan/CLI表示を確認。Torch数値18ケースと実GPU smoke／学習／精度／時間／VRAMはサーバーでの検証が残る。今回サーバー学習は起動していない。

## 129. Semantic共同微調整の初回preflight停止とSHA照合修正（2026-12-09）

ユーザーから `git pull --ff-only` 後の初回起動ログを受領。PID3157106、ログ `/home/iASL/Arata_repo/EventState/outputs/semantic_joint_20261209.log`。予定は§128のM3ED共通train3／公開val2、seed0、T32 E1 Encoder＋LSTM（h蒸留）・12層後スキップから `E1_b12_skip_semft_keep` 履歴保持と `E1_b12_skip_semft_reset` 毎窓リセットの共同微調整。smoke3・本学習各1,000更新。数値精度や学習lossは未取得。[受領ログ・実行境界](evaluation_records/20261209_semantic_joint_preflight_failure_received.json)。

`run_semantic_joint.build_plan→semantic_joint_protocol.verify_plan_files` が `outputs/semantic_depth_activity_20261110/manifests/m3ed.json` に対し `Joint fine-tuning source changed` で停止。コードの実行順から、plan保存・サーバーCPU数値テスト・smoke・GPU学習より前の失敗であり、今回の起動による学習更新は0。データ破損や元重み変更を確認した結果ではない。

原因はactivity manifestの内容を正規化したcanonical SHAをrawファイルSHAとしてassetsへ格納した実装ミス。`ActivityIndex.identity.manifest_sha256` はcanonical JSON SHA、既存Semantic `data_snapshots[path].sha256` はraw byte SHAであり、正常なpretty JSONでも通常一致しない。修正ではcanonical identityの元reviewとの一致と、raw SHAの元Semantic snapshotとの一致を別々に要求し、plan.assetsにはraw SHA、専用fieldにはcanonical identityを保存する。source検査の無効化・manifestや学習済み重みの変更はない。

同じ不一致を再現するpretty JSON fixtureと、内容identity違い／書式だけ変更したraw不一致の拒否を追加。軽量41件とshell構文検証が通過。実サーバーのpreflight通過・Torch数値テスト・GPU smokeは未確認。今回のtraceはexecute前なので、この起動だけなら成果物削除やkill・新tagは不要で、修正同期後に同じコマンドを再実行する。別にplan/学習成果物が既存の場合は、その照合拒否を回避せず別tagを使う。

## 130. Semantic共同微調整smokeのcuDNN LSTM逆伝播失敗と修正（2026-12-09）

ユーザーから `dispatch→run_parallel` の `RuntimeError: smoke_keep: worker exited with status 1` と、続いて実子ログを受領。子ログは `/home/iASL/Arata_repo/EventState/outputs/semantic_joint_20261209/logs/smoke-65c33ea0dffc4181af53b4658404ebdd/smoke_keep.log`。[受領範囲・例外](evaluation_records/20261209_semantic_joint_smoke_failure_received.json)。M3ED共通train3／公開val2、seed0、§128と同じE1 Encoder＋LSTM（h蒸留）・12層後スキップT32初期重み/head、keep/reset両共同微調整、smoke各3・本学習各1,000更新予定。入力照合と起動前CPUテストを通過し、keep smokeのRandom branch `loss.backward()` で `RuntimeError: cudnn RNN backward can only be called in training mode`。全体evalのままなので最初のLSTM backwardで失敗し、keepのoptimizer更新は開始前。本学習と評価には未到達。`nll_loss2d` のdeterministic警告はwarn_onlyで、停止原因ではない。

原因は`model.eval()`が実`nn.LSTM`もevalにし、cuDNN backwardに必要なtraining reserveを作れなかったこと。`configure_joint_training_mode`でencoder/headなどはevalのまま、実LSTM leafだけtrain modeにし、dropout0を検査する。加えて、引継ぎ§「学習サーバーGPU構成」と現行configにはsig-gpu5=Tesla V100 32GB×3/native BF16なしとあるので、既定をBF16からFP32へ訂正し、GradScaler skipなし・64入力/updateの厳密予算を維持する。今回の受領ログはBF16の起動チェックを通過しており、BF16非対応エラーで停止したとは説明しない。encoder/LSTM/headの学習パラメータ・CE・両条件の同予算という比較軸は変わらない。

実production PatchwiseLSTMを使うCPU keep/reset2caseとCUDA/cuDNN1caseを追加し、小さいLinear再帰だけだったテスト範囲を補う。CUDAケースは起動前CPUテストではskipし、実GPUで別確認する。親ログにはworker失敗時の子ログ末尾60行を出すようにし、次の例外原因を親ログだけでも読める形にした。Macで軽量43件・構文を確認、追加Torch/CUDA数値テストと修正後のサーバー通過は未確認。

今回の失敗はexecute内で、旧planは保存済み。実装SHA・精度・module modeが変わるので旧planを上書きせず、新tag `20261209_fp32` で両armを同じ初期値から実行する。コマンドは `bash tools/run_semantic_joint.sh --follow --gpus 0,1,2 --precision fp32 --tag 20261209_fp32`、集計先 `outputs/semantic_joint_20261209_fp32/summary.json`。旧ログ/partialは保持する。今回のcuDNN例外の原因は確定したが、修正後のサーバーsmoke通過・本学習精度は未確認。

## 131. Semantic共同微調整・履歴保持／毎窓resetの全工程正常終了ログ（2026-12-09）

ユーザーからkeep評価完了と `Completed matched Semantic joint fine-tuning: /home/iASL/Arata_repo/EventState/outputs/semantic_joint_20261209_fp32/summary.json` を受領。[受領ログ・確認境界](evaluation_records/20261209_semantic_joint_completion_received.json)。対象は `E1_b12_skip_semft_keep` E1 Encoder＋LSTM（h蒸留）・12層後スキップ・Semantic共同微調整（履歴保持）と、`E1_b12_skip_semft_reset` 同毎窓リセット。M3ED共通train3で更新・公開val2で評価、InternImage由来11クラス疑似ラベル、seed0、同じT32追加1万更新済みcheckpoint/h-head初期値。案内した予算はFP32・smoke各3更新→初期値へ戻して本学習各1,000更新/64,000窓。raw summary未受領なので実更新数・入力数の表示値は次の回収で確認する。

現行実装でこの親終了メッセージは、起動前CPUテスト、両smoke、両本学習、両全val/自然区間評価、親summary照合、status completeと親_SUCCESS保存後だけ出る。学習の同一初期値・スケジュール・実入力tensor・ラベル/支持hash、成功更新＝optimizer試行＝予定更新と64窓/update、各arm自身の最終重み/headと評価の対応、3readoutの全val時刻・ラベル・活動群・画素支持の4hash一致を要求する。従ってkeepのworker単独完了ではなく、全工程の正常終了ログとして記録する。ただしこちらが生JSON/hash/完了印を直接取得・再計算したわけではない。

keep評価は `/home/iASL/Arata_repo/EventState/outputs/semantic_joint_20261209_fp32/evaluation/keep/attempt-1a96cd3b41cd40fa924de4fd57c42b7d/report.json`、workerログ `logs/evaluation-649ca94afd6f41aab3e0647b0e7b3b66/evaluation_keep.log`。同じ行の複数表示から追加ジョブが走ったとは数えない。CUDA専用fixtureはCPU起動前テストではskipする設計だが、実GPUの共同学習/backwardと評価は正常終了メッセージへ到達した。未受領の精度、所要時間、VRAM、学習lossや勾配値は補わない。

次はsummaryから全体・Q1〜Q5のkeep学習連続／同じhead毎窓reset／reset学習毎窓resetと2種類の差を表示し、自然低活動の固定ROI・経過時間別車認識/偽残存も確認する。タスク適応の成功や記憶改善は数値を見て判定する。今回の終了に新z専用headやDepth/Detectionの微調整は含まれない。完了済みの学習・推論を再実行せず、保存済みJSONを読む。

## 132. Semantic共同微調整の数値：保持学習はreset学習を上回らず（2026-12-09）

ユーザーが§131のsummaryから表示した、3readoutのmIoU18値と2比較の差12値を受領。[全受領値・表示文字列・派生差](evaluation_records/20261209_semantic_joint_semantic_received.json)。条件は `E1_b12_skip_semft_keep` E1 Encoder＋LSTM（h蒸留）・12層後スキップ・Semantic共同微調整（履歴保持）と、`E1_b12_skip_semft_reset` 同毎窓リセット。両者同じT32追加1万更新済みcheckpoint/h-headから、M3ED共通train3だけでencoder＋LSTM＋headをSemantic CE共同更新し、公開val2・InternImage由来11クラス疑似ラベルで評価。seed0、FP32学習、T32 Random1＋Stream1/64窓/update、smoke各3→共通初期値から各1,000更新/64,000窓の案内条件。実予算の表示値・raw summary・CE曲線・勾配・αは今回未受領。

出力は `/home/iASL/Arata_repo/EventState/outputs/semantic_joint_20261209_fp32/summary.json`。同じFP32 backbone→特徴FP16丸め→h head AMP経路を全3readoutへ適用し、親正常終了ログでは入力・ラベル・予算・評価support照合まで通過している。こちらが生JSON/hashを直接取得して再照合したわけではない。

| 条件ID・評価 | 全体 | Q1 | Q2 | Q3 | Q4 | Q5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `E1_b12_skip_semft_keep` 保持学習・連続推論 mIoU% | 37.654 | 26.450 | 48.289 | 51.008 | 49.758 | 48.689 |
| `E1_b12_skip_semft_keep` 同じhead・毎窓reset mIoU% | 37.552 | 26.365 | 48.064 | 50.704 | 49.530 | 48.621 |
| `E1_b12_skip_semft_reset` reset学習・毎窓reset mIoU% | 38.209 | 27.250 | 48.279 | 50.956 | 50.087 | 48.939 |
| 保持学習モデル内：連続−毎窓reset (pt) | +0.101 | +0.084 | +0.224 | +0.304 | +0.228 | +0.069 |
| 保持学習連続−reset学習reset (pt) | −0.555 | −0.801 | +0.009 | +0.052 | −0.329 | −0.250 |

提供された差は未丸め値から別途丸めた値として保存する。表示スコアを減算した履歴差は0.102/0.085/0.225/0.304/0.228/0.068pt、主比較は−0.555/−0.800/+0.010/+0.052/−0.329/−0.250ptとなるが、最大0.001ptの独立丸めのずれであり、提供差を再計算値で上書きしない。

表示値から同じ毎窓reset推論で2学習モデルを比較すると、保持学習−reset学習は全体−0.657/Q1−0.885/Q2−0.215/Q3−0.252/Q4−0.557/Q5−0.318ptで全群負。保持学習モデルへ連続履歴を戻す利益が、全体+0.101/Q1+0.084ptにとどまり、主比較の全体−0.555/Q1−0.801ptを解消しない。ただし同一モデル内のreset介入と、別の学習済み重み/head間の比較は別であり、保持学習にとってreset推論は状態分布の変化を含む。この差をencoderの空間表現の劣化や内部cellの情報消失へ直接帰属しない。

解釈：今回の単seed・同構造・各1,000更新・CEのみの設定では、履歴を使って共同微調整することの主評価上の優位性は確認できなかった。全体とQ1はreset学習モデルが高く、Q2/Q3の保持学習側差は+0.009/+0.052pt。有意差なしや一般的な同等性の統計判定はしていない。reset学習も同じLSTMを毎窓初期化して使うので、LSTMなしencoderやz専用headとの比較ではない。

旧§125 T32凍結h全体38.641/Q1 27.999%との見かけの差は−0.987/−1.549ptだが、旧全val feature cacheではbackboneもAMP、今回評価はFP32 backboneという違いがある。これをCE微調整そのものによる悪化量とは扱わず、厳密な学習前後比較には同じ評価経路で元重み/headを採点する必要がある。自然ROI・時間別車認識の今回値はまだ未受領で、特定の前方車保持まで失敗したとはこの表だけで断定しない。

次は新しい学習条件を増やす前に、保存済み自然2区間の前方車ROI、とくに開始5–20秒のcar recall/車→道路・recovery非car上car FPを旧FP32レビューと照合し、train CE曲線・実更新/勾配・αを確認する。局所改善があるか、適応不足/過適応/読出し・状態更新の問題かを絞る。今回新しいGPU処理や学習は起動していない。


## 133. 長系列Stage1のVRAM探索を実装（2026-12-09、実測前）

ユーザーが系列長を伸ばせるところまで試したいと希望。精度結果の受領ではなく、実行可能な資源測定を追加した記録。[実行手順・制約](sequence_memory_probe.md)。出力 `outputs/sequence_memory_probe_20261209/summary.json`、ログ同名 `.log`、seed0、M3ED共通train3のみ。公開val2は使用しない。

元 `outputs/stage1_sequence_length_full_20261208/m3ed_E1_b12_skip_seq32_w1/checkpoints/step_00010000.pt` のE1 Encoder＋LSTM（h蒸留）・12層後スキップを同じ初期値として、`joined` R/S同時計算、`separate` R/S逐次、`checkpoint_separate` R/S逐次＋ViT再計算の3測定IDを使う。既存完了plan/receipt/重み/正規化/教師metadataと実装を照合、model-only strict load・fresh optimizer/scaler/state/RNG。encoder/LSTM/h-projector全更新・基本h RGB蒸留・FP16、R1＋S1・2T窓/試行・T内detachなし、Stream状態値は継承しoptimizer境界でgraph detach。同じTでは共通native joined loaderを使い、実イベント/教師tensorとclockの共通試行prefix hashを照合する。

既定T32→64→128→256→512→1024、明示CUDA OOM後に16窓刻みで二分探索。各 `(方式,T)` を別プロセスで3成功AdamW更新まで測り、AMP skipは最大12試行内で別記録。encoder/LSTM勾配、各groupのAdamW state、非zero detached状態持越しを検査する。forward/backwardとAdam初回state確保まで含めてpeak allocated/reserved・GPU型/容量/空き/UUID・時間/速度・入力証拠を記録。timeout30分、一般数値/データ異常、hostOOM/exit137をCUDA容量上限に使わず、自分のworkerプロセス群だけ回収する。元重み保存/上書きなし、成功測定はhash照合再利用、partialは保全する。

サーバーCPU数値/プロセス回収テスト→空きGPU最大3枚で並列探索、ライブログと現試行だけの実測ETA/JST。全体終了見込みはadaptive探索のため未確定。全成功なら「測定上限まで成功」で、最大収容長や本学習完走を保証しない。T増大時は入力数も増えるので、これは等予算な精度比較ではない。本学習/Semanticは自動起動しない。MacではTorchを実行せず構文/stdlib検証のみ。実サーバー数値テスト、CUDA収容長/速度・新しい精度結果は未確認。

検証：今回追加のstdlib25件（探索/成果物/GPU予約14、checkpoint6、プロセス回収5）、既存sequence-length9・Semantic joint16件の計50件が成功。プロセス回収5件はMac sandboxのprocess照会制限を避け、fixture自身の子プロセスだけを対象にsandbox外で実施。新規Python11ファイルAST・shell構文・Torch不要plan表示を確認。Torch数値fixtureはサーバーの起動時実行に残しており、これらの軽量成功を実GPU通過とは扱わない。

## 134. 長系列VRAM探索：T512まで成功、T1024はStream分割前提で停止（2026-12-09）

ユーザーから12/09 20:54 JSTの途中snapshotと親/子tracebackを受領。[受領値・確認境界](evaluation_records/20261209_sequence_memory_probe_failure_received.json)、[受領ログ全文](evaluation_records/20261209_sequence_memory_probe_failure_received.txt)。出力 `/home/iASL/Arata_repo/EventState/outputs/sequence_memory_probe_20261209`。§133の固定runnerに基づくM3ED共通train3・seed0・FP16、同じT32追加10,000更新済み `E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・12層後スキップから各3成功更新/最大12試行。raw plan/result/manifest/UUIDはまだ受領していない。

| 測定ID・条件名（共通E1 Encoder＋LSTM〈h蒸留〉・12層後スキップ） | 成功最大T | 観測OOM最小T | 成功時peak allocated / reserved GiB | 状態 |
| --- | ---: | ---: | ---: | --- |
| `joined` R/S同時計算 | 64 | 80 | 26.00 / 26.49 | 16窓刻みの境界到達 |
| `separate` R/S逐次計算 | 128 | 192 | 26.25 / 26.51 | T160測定開始、結果未確認 |
| `checkpoint_separate` R/S逐次＋ViT再計算 | 512 | 未観測 | 25.59 / 28.16 | T1024はloader構築で失敗 |

表示値は丸めたGiBで保存。通常joinedから逐次で少なくともT128、ViT checkpoint併用でT512までforward/backward/AdamW成功条件へ到達した。収容可能な最大長の確定や本学習完走、精度・長期保持改善を意味しない。窓の実時間/速度は今回未受領なので秒へ換算しない。

T1024は `build_runtime→build_dataloaders→segments` で `car_urban_day_penno_small_loop: too few clips for 2 stream segments`。sourceの2分割を長Tにも固定したこちらの実装不備で、GPUのforward/backward前。短い系列から1024窓clipを2本取れないためであり、CUDA OOM・NaN・学習失敗として容量上限へ分類しない。親はworker exit1で全体停止し他の自分のworker群を回収する設計で、同時起動T160の成否は未確認。

修正では各系列のfull Stream clip数=floor((frame_count−1)/T)を先に数え、全系列で元2分割とstate-carryの余地を保てれば維持し、長Tで不足する場合は全profile一律1分割へ切り替える。各系列1clip未満、または分割後どのStreamにも連続2clipがなくstate-carry測定できない場合は入力長制約として記録する。既存Stage1本学習runner・source重み・train poolは変更しない。旧Tの分割と入力順を維持できる成功/明示OOM測定だけ、旧plan/固定実装版92f22b3/成果物/元重み/データを再照合して新tagへ読み取り再利用する。失敗T1024や未完了T160を成功扱いせず、新attemptで測定。旧出力は変更しない。

再開は `bash tools/probe_sequence_memory.sh --follow --gpus 0,1,2 --tag 20261209_streamfix --reuse-from /home/iASL/Arata_repo/EventState/outputs/sequence_memory_probe_20261209`、出力 `outputs/sequence_memory_probe_20261209_streamfix/summary.json`。ログ/現試行実測ETA/JSTを維持。新しい容量境界・修正後のサーバー再開は未確認。手順 `docs/sequence_memory_probe.md`。

修正検証：MacでTorchを読み込まず、探索/分割20件・読み取り再利用11件の計31件が成功。native samplerのmetadata-only fixtureで元のT1024/2分割例外と1分割後の隣接clipを再現し、親が完了joinedを再実行せず未完了T160/T1024を選ぶ統合fixtureも確認。旧実装17ファイルの固定SHAはGitの92f22b3の実byteと照合。変更Python8ファイルAST・shell構文・新tag/reuse付きplan表示も確認。全profileで1分割指定がruntime configへ届くサーバーCPU数値fixtureを3case追加したが、Macでは未実行。修正後のサーバー実データ・CUDA結果は未確認。


## 135. 修正版VRAM探索が再開：T160はCUDA OOM、T1024はGPU測定へ到達（2026-12-09、途中）

ユーザーが新tag `20261209_streamfix --reuse-from .../sequence_memory_probe_20261209` の実行ログを提示。PID3251829、出力 `/home/iASL/Arata_repo/EventState/outputs/sequence_memory_probe_20261209_streamfix`、ログ同名`.log`。M3ED共通train3・seed0・FP16、sourceは同じT32追加10,000更新済み `E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・12層後スキップ、3成功更新/最大12試行の資源測定。[受領値・確認境界](evaluation_records/20261209_sequence_memory_streamfix_progress_received.json)、[全文](evaluation_records/20261209_sequence_memory_streamfix_progress_received.txt)。raw plan/result/manifestは未受領。

サーバー起動前テストは`63 passed, 18 subtests passed in 14.52s`。3profile各5件、計15件の旧測定をhash照合して再利用したログがある。新dispatchは `round-915e9111b8a143798adc8cc1e9749c34`。冒頭に混在する20:54の `round-2e891...` / `attempt-4ea045...` の例外は§134の旧実行で、新dispatchの再発とは数えない。

| 測定ID・条件名（共通E1 Encoder＋LSTM〈h蒸留〉・12層後スキップ） | 成功最大T | 観測OOM最小T | 今回確認した状態 |
| --- | ---: | ---: | --- |
| `joined` R/S同時計算 | 64 | 80 | 旧境界を再利用 |
| `separate` R/S逐次計算 | 128 | **160** | GPU0でT160 CUDA OOM、正常な容量測定として保存。次候補T144 |
| `checkpoint_separate` R/S逐次＋ViT再計算 | 512 | 未観測 | GPU1でT1024がloader/runtime構築を通過し、計算開始phaseへ到達。成功/失敗は未受領 |

T160 allocatorの表示は確保要求218,103,808 bytes、free3,670,016、total34,072,559,616 bytes。`oom`後の`completed`はOOMを測定結果として保存した意味で、T160の学習成功ではない。成功T128のpeak26.25/26.51GiBや成功T512の25.59/28.16GiBを、失敗T160/未完了T1024のpeakとして流用しない。

21:11 JST末尾時点で親はmeasuring。T1024の`forward/backward/AdamW memory measurement`は実計算の直前に出すphaseなので、更新成功を断定しない。以前の2分割loader例外を通過したことは確認できる。親はround単位のためT144はT1024試行終了後の予定で、まだ開始済みとは扱わない。GPU0の待ちだけで全体停止と判断しない。停止/再起動は不要、継続ログまたは `--watch --tag 20261209_streamfix` で確認する。今後の探索数・T1024初回試行の速度が未確定なので全体ETAを補わない。最終成功印・T1024の容量・本学習/精度/長期保持改善はまだ未確認。


## 136. VRAM探索全体完了：ViT再計算併用で成功T592／OOM T608（2026-12-09）

ユーザーが新tagの再実行と `Completed sequence memory probe: /home/iASL/Arata_repo/EventState/outputs/sequence_memory_probe_20261209_streamfix/summary.json` を提示。PID3256672、サーバーテスト`63 passed, 18 subtests passed in 14.54s`、旧3profile各5件（計15件）を照合再利用し、親phaseはcomplete。[全受領値・確認境界](evaluation_records/20261209_sequence_memory_probe_completed_received.json)。M3ED共通train3のみ・seed0・FP16、同じT32追加10,000更新済み `E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・12層後スキップ、encoder/LSTM/h-projector共同RGB h蒸留、各Tで3成功更新/最大12試行の資源測定。公開valは測定入力に使わない。

| 測定ID・条件名（共通E1 Encoder＋LSTM〈h蒸留〉・12層後スキップ） | 成功最大T | 観測OOM最小T | 成功最大Tのpeak allocated / reserved GiB |
| --- | ---: | ---: | ---: |
| `joined` R/S同時計算 | 64 | 80 | 26.00 / 26.49 |
| `separate` R/S逐次計算 | 128 | 144 | 26.25 / 26.51 |
| `checkpoint_separate` R/S逐次＋ViT再計算 | **592** | **608** | **29.54 / 31.04** |

全て`observed_oom_bracket`、成功TとOOM Tの差は16窓。未測定のT593〜607等を含むので、厳密な最大値ではなく16窓刻みの観測境界。CPUテスト/元source・再利用・実入力hash/各trial結果を検証し、最終source照合・status complete・親_SUCCESS保存後に出す親正常終了ログへ到達した。ただしこちらがraw summary/result/manifest/SHA/成功印を直接取得して再計算したわけではない。再実行ログには新worker起動がなく、既存の完了測定を検証して終了した形である。

逐次化で少なくともT128、ViT checkpoint併用でT592まで実forward/backward/AdamW更新の収容条件に到達した。T592のreserved31.04GiBとT608 OOMから限界付近であり、本学習候補は余裕を取ったT512とする提案。旧成功T512はallocated25.59/reserved28.16GiB。元T32に対し系列長16倍だが、本学習完走・速度・精度/長期保持改善は保証しない。窓の実timestamps/速度は今回未受領なので秒数・所要時間へ換算しない。

今回は測定用の更新を破棄するprobeの完了で、長系列本学習・Semantic評価の完了ではない。本学習ではR1S1の入力が2T窓/updateで、T32=64に対しT512=1024窓となる。同じ10,000更新なら実入力が16倍なので、入力/更新数・LR schedule・detach対照を明示した比較予算を別に設計する必要がある。T512本学習は候補のみで、新規実装・学習起動はこの受領では行っていない。§135の途中状態は今回の完了ログで更新された。

## 137. T512本学習・Semanticまでの同予算3条件を実装（2026-12-09、実測前）

§136の収容確認後、ユーザーが実行コマンドを依頼。[設計・実行手順](long_sequence_study.md)。新規精度を受領した記録ではない。`bash tools/run_long_sequence.sh --follow --gpus 0,1,2` でサーバーCPU数値テスト→各smoke3更新→同じT32元重みへ戻す→各625更新→6個の新z/h Semantic head→3個の同h-head毎窓resetまで一括。出力 `outputs/long_sequence_20261209/summary.json`、ログ同名`.log`。M3ED共通train3/公開val2・seed0・基本RGB h蒸留・最終12層後スキップ・FP16。元は `stage1_sequence_length_full_20261208` の追加10,000更新済みT32で、モデルのみstrict load、optimizer/scaler/RNG/stateは初期化する。旧headは流用しない。

| 条件ID・条件名（共通E1 Encoder＋LSTM〈h蒸留〉・12層後スキップ） | T | 勾配蓄積 | 時間勾配 | 更新/入力予算 |
| --- | ---: | ---: | --- | --- |
| `E1_b12_skip_long32_a16` T32短系列対照 | 32 | 16 | clip内32窓、境界detach | 625更新/640,000窓 |
| `E1_b12_skip_long512_d32` T512・勾配32窓 | 512 | 1 | 実LSTM内部32窓detach | 同左 |
| `E1_b12_skip_long512` T512・全区間勾配 | 512 | 1 | clip内512窓接続 | 同左 |

全条件R1＋S1を逐次計算、1,024窓/update、ViT checkpoint有効。native汎用trainerのdetach指定はencoderまで32窓に分割するため、専用trainerで全clip encoder計算を保ち、実PatchwiseLSTMの内部だけでcutを変える。主比較は同一T512・実入力/教師/時計hash一致のdetach32対full512。T32対512は更新/入力予算をそろえるが、Random初期化数/サンプリングの違いも含む。全3条件の初期tensor hash一致と成功更新=試行=625、skip0、640,000窓を要求する。

元AdamW/baseLR・625更新cosine/warmup6、FP16 scale128/growth10^9を共通化。旧probeのscalerと同設定とは扱わない。非有限loss/勾配やskipは失敗保存し、入力予算を黙って延ばさない。完了成果物はhash照合再利用、partialは保持して新attemptで元重みからやり直す。元source/旧出力は不変。凍結Semanticは全体/Q1〜Q5のz/連続h/reset hとh−z・履歴効果を保存。自然ROI/動画やSemantic jointFTは含まない。

空きGPU最大3枚で独立条件を並列。ログを表示し、現在の学習速度/T512 probe実測参考から工程限定ETA/JSTを出す。Semanticは表示中区間のETA、全pipelineは未計測工程を区別する。Macでは軽量検証のみ。実GPUのsmoke/625更新・新Semantic精度/実時間は未確認で、今回サーバー学習は起動していない。

検証：新規stdlib20件＋既存sequence-length9件の計29件、Python8ファイルAST、shell構文、Torch不要plan/CLIが成功。初期値・実入力/時計・実予算の不一致拒否、3GPU配布、成功artifact再利用/改変拒否、smoke-only停止、Semantic完了前に親成功印を出さないこと、CPU工程中GPU予約を確認。Torchの512窓勾配/切断・実更新数値fixtureとGPU smokeはサーバー起動時に実行する設計で、Macでは実行していない。静的独立監査で既知の実行阻害は未検出。


## 138. T32/T512同予算実験：全Stage1・6 Semantic head・3履歴リセット評価の完了ログ（2026-12-10）

ユーザーから `Completed 6 long-sequence Semantic heads and three same-head resets: .../outputs/long_sequence_20261209/semantic/summary.json` と、親の `Completed matched long-sequence study: .../outputs/long_sequence_20261209/summary.json` を受領。[完了行・確認範囲](evaluation_records/20261210_long_sequence_completion_received.json)。出力 `/home/iASL/Arata_repo/EventState/outputs/long_sequence_20261209`。§137のM3ED共通train3／公開val2、seed0、E1 Encoder＋LSTM（h蒸留）・12層後スキップ。`E1_b12_skip_long32_a16` T32蓄積16、`E1_b12_skip_long512_d32` T512時間勾配32、`E1_b12_skip_long512` T512全区間を比較。案内した既定予算はsmoke各3更新→共通初期値へ戻して本学習各625更新/640,000窓、FP16 scale128・元T32追加10,000更新済みcheckpointのモデルだけから初期化。実数のraw plan/summaryはまだ未受領。

現行親コードでは、サーバーCPU数値テスト・全3smoke・全3本学習のcheckpoint/manifest、全3初期tensor hash一致、同T512の実入力/時計hash一致、計画した更新数＝試行数・skip0・入力数照合を通過後にSemanticへ進む。子Semantic完了行は6個の新z/h headと3個の同h-head毎窓reset、h/zの元重み・headレシピ・評価支持一致を確認した後に出る。親の最終行はさらに最終source検証・親summary/status complete/_SUCCESS保存後だけ出る。従ってrequested full workflowの正常終了ログとして記録する。こちらが生JSON/hash/成功印を直接取得して再計算したわけではない。

今回は精度数値・実予算表示・所要時間・Stage1 loss/cosine・α・VRAMの値は未受領。学習・評価を完走できたことと、長系列で精度/長期記憶が改善したことを分け、改善の判定は保留する。次は保存済みJSONから全体/Q1〜Q5のz、連続h、毎窓reset h、h−z、履歴効果と、主比較であるT512全区間−T512勾配32の差を回収する。単なるT32対T512はRandomの初期化数/サンプリング差も含む。自然ROI・動画・同一車両の保持/退出評価は今回完了の範囲外。完了した学習を再実行しない。


## 139. T32/T512同予算結果：512窓勾配は32窓切断を上回らず（2026-12-10）

§138の続きとして、ユーザーから全体/Q1〜Q5の3条件×5指標＝90値と、T512全区間−勾配32の2指標×6群＝12値を受領。[全102値・表示文字列・丸め照合・派生差](evaluation_records/20261210_long_sequence_semantic_received.json)。先頭ブロックの条件見出しは省略されていたため、直前に提示した表示コマンドの順序から `E1_b12_skip_long32_a16` として整理した。

M3ED共通train3／公開val2、seed0、共通E1 Encoder＋LSTM（h蒸留）・12層後スキップ。同じT32追加10,000更新済みcheckpointからモデルのみ初期化し、各625更新/640,000窓、R1S1逐次・1,024窓/update・FP16 scale128・ViT checkpointの案内条件。§138の親完了ログで実予算・初期値・同T512入力/時計hash照合へ到達しているが、raw summary/hashや実予算表示行・学習lossはまだ未受領。出力 `/home/iASL/Arata_repo/EventState/outputs/long_sequence_20261209/summary.json`。

| 条件ID・条件名 | h全体% | h Q1% | 履歴効果 全体pt | 履歴効果 Q1pt | h−z 全体pt | h−z Q1pt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `E1_b12_skip_long32_a16` T32・蓄積16 | 38.594 | 27.884 | +0.620 | +0.984 | +0.354 | +0.020 |
| `E1_b12_skip_long512_d32` T512・勾配32窓 | 38.693 | 28.000 | +0.671 | +0.959 | +0.354 | -0.004 |
| `E1_b12_skip_long512` T512・全区間勾配 | 38.646 | 27.951 | +0.565 | +0.802 | +0.292 | -0.189 |

主比較（同じT512入力・encoder512一括、LSTM内cutのみ変更）の提供差は、全区間−勾配32でh_keepが全体−0.048/Q1−0.049/Q2+0.000/Q3−0.027/Q4−0.020/Q5−0.015pt、履歴効果は−0.105/−0.157/−0.039/−0.033/−0.026/−0.019pt。全6群で履歴効果が小さく、h精度も上回る群はない（Q2は表示上同値）。このseed/予算では、名目上のBPTTを32→512窓へ延ばす優位性は確認できなかった。小差・単seedなので有意な悪化や同等性の統計判定はしない。

表示値でT32→T512d32を比較するとh_keepは全体+0.099/Q1+0.116pt、zも+0.100/+0.140pt。h−zは全体+0.354ptで変わらず、Q1+0.020→−0.004pt。履歴効果は全体+0.051/Q1−0.025ptで、長い入力条件の微増をhの記憶読み出し強化へ帰属できない。この比較はRandom初期化数/サンプリングも異なるので純粋な入力長だけの因果差とも扱わない。

T512fullのQ1はz28.141%に対しh_keep27.951%、提供h−z−0.189pt。h_reset27.149%からは+0.802pt改善するが、zを超える読み出しには至っていない。全体ではh−z+0.292ptの利益が残るため、hの有用性を全活動域で否定しない。Q2〜Q5でfullのh−zがd32より大きいことも、h絶対精度の向上とは限らず、fullのzが低いことを含む。z/hは独立に学習したheadでの評価なので、h−zだけを残差枝αuの因果的な悪影響へ帰属しない。

履歴効果の縮小を内部記憶の消失と同一視しない。fullはd32よりh_keepが低い一方、h_resetは表示差で全体+0.058/Q1+0.108pt高い。keep/reset差の縮小にはreset側の改善も入る。また毎窓resetは状態分布を変える介入で、長期保持時間や同一物体の保持を直接測る指標ではない。

丸め：提供差を正本として保存した。表示スコアからの減算ではfull−d32の全体h差−0.047（提供−0.048）、履歴差−0.106（提供−0.105）、full Q1 h−z−0.190（提供−0.189）など最大0.001ptずれるが、独立丸めの範囲。表示値からの派生差と元の提供差を分け、元値を上書きしない。

解釈・次：現在のRGB h蒸留/同構造/625更新では、系列や名目上の勾配接続を長くするだけで狙った大幅改善は得られなかった。構造一般の保持容量やRGB蒸留一般の限界はこの結果から決めない。候補は、遠い履歴を使わず下がる損失、実効的な遠距離勾配の減衰/低精度での消失、状態更新/射影/読出しの問題で、未切分け。追加の長系列学習を増やす優先度は下げ、保存済みStage1 loss・教師cosine・group勾配/scaleを確認し、必要なら新3モデルの同じ自然低活動ROIで保持/退出と時間別勾配を測る。実時刻別勾配や内部cの情報は既存ログにない。新規学習や追加GPU診断は今回起動していない。


## 140. 長系列3条件のStage1診断：LSTM勾配は非ゼロ、全区間勾配で蒸留改善なし（2026-12-10）

ユーザーから成功済み本学習の `train.jsonl` を読むサーバー表示結果を受領。[全72表示値・実予算・ログパス・派生差](evaluation_records/20261210_long_sequence_stage1_diagnostics_received.json)。M3ED共通train3（penno_big_loop／penno_small_loop／city_hall）、seed0、E1 Encoder＋LSTM（h蒸留）・12層後スキップ、基本RGB h蒸留。下流は§139の公開val2。出力 `/home/iASL/Arata_repo/EventState/outputs/long_sequence_20261209/full`。今回は全3条件で625/625更新、skip0、入力640,000窓が表示された。元T32追加10,000更新済みモデルからfresh optimizerで行った追加学習であり、「最初」はStage1全体の学習開始ではなく、この比較の追加更新1–50を指す。

各区間50記録点、初期1–50と直近576–625の算術平均。lossとh損失は全6区間で同じだった。

| 条件ID・条件名（共通E1 h蒸留・12層後スキップ） | 追加更新 | loss＝h損失 | 教師cos 射影後 | 教師cos 射影前 |
| --- | --- | ---: | ---: | ---: |
| `E1_b12_skip_long32_a16` T32・勾配蓄積16 | 1–50 | 0.061356 | 0.979548 | 0.723689 |
| 同上 | 576–625 | 0.060503 | 0.979832 | 0.720460 |
| `E1_b12_skip_long512_d32` T512・32窓ごと勾配切断 | 1–50 | 0.061181 | 0.979606 | 0.725235 |
| 同上 | 576–625 | 0.059920 | 0.980027 | 0.724147 |
| `E1_b12_skip_long512` T512・全区間勾配 | 1–50 | 0.061335 | 0.979555 | 0.725330 |
| 同上 | 576–625 | 0.059975 | 0.980008 | 0.723972 |

勾配normはAMPスケール解除後・clip前のparameter群L2 norm。下表は50記録点のmedian／inclusive p95で、時間遅延別の勾配ではない。

| 条件ID・条件名 | parameter群 | 初期median／p95 | 直近median／p95 |
| --- | --- | ---: | ---: |
| `E1_b12_skip_long32_a16` T32・勾配蓄積16 | 全体 | 0.045221 / 0.052468 | 0.027077 / 0.032075 |
| 同上 | encoder | 0.035239 / 0.043937 | 0.021088 / 0.027078 |
| 同上 | LSTM | 0.01068 / 0.015394 | 0.0053113 / 0.0056825 |
| 同上 | h射影器 | 0.025698 / 0.027946 | 0.015912 / 0.01712 |
| `E1_b12_skip_long512_d32` T512・勾配32窓 | 全体 | 0.076805 / 0.10896 | 0.03843 / 0.047404 |
| 同上 | encoder | 0.058741 / 0.091947 | 0.032089 / 0.041347 |
| 同上 | LSTM | 0.02152 / 0.037088 | 0.0066926 / 0.0086326 |
| 同上 | h射影器 | 0.041254 / 0.052568 | 0.019677 / 0.0221 |
| `E1_b12_skip_long512` T512・全区間勾配 | 全体 | 0.084149 / 0.19088 | 0.041045 / 0.052426 |
| 同上 | encoder | 0.065642 / 0.16635 | 0.034203 / 0.046612 |
| 同上 | LSTM | 0.026392 / 0.04802 | 0.0075075 / 0.011851 |
| 同上 | h射影器 | 0.040301 / 0.055436 | 0.019772 / 0.022103 |

成功artifactは各条件の下で順に `attempt-f15be6ccd752447488218cc7dbf69e84`、`attempt-74255e7becee4aa0b775d5c91fbe7b40`、`attempt-5ffddfd9e62d407a9ba8b56ae4f8b46d`。全て同`train.jsonl`。生JSONL／summary／hashを直接取得して再計算したわけではなく、受領した集約表示を保存した。scale値自体は今回の表示に含まれない。

事実：初期→直近のloss低下は表示値からT32 −1.39%、T512d32 −2.06%、T512full −2.22%。主比較full−d32の直近lossは+0.000055（約+0.092%）、射影後cosは−0.000019、射影前cosは−0.000175。全区間勾配の方が良い蒸留結果は得られておらず、§139の下流で優位性がない結果と整合する。単seed・微小差なので有意差や同等性は判定しない。

LSTM・encoder・射影器の勾配は全条件の両区間で非ゼロ。fullの直近LSTM勾配はd32よりmedian約12.18%、p95約37.28%大きい。full初期の全体p95も大きいが、両区間の集約とskip0から発散やLSTMの学習停止を示す証拠はない。勾配normの大きさは更新量・保持能力・遠距離勾配の到達を意味しない。毎窓の局所lossも共有LSTM parameterへ流れるため、遠距離経路だけの消失やFP16 underflowはこの結果で除外できない。

現行 `DistillationLoss` は正規化特徴のcosine距離＋二乗L2で、重み1＋1なら概ね `loss = 3 × (1 − projected_cosine)`。全6表示行も丸め誤差内で一致するため、lossと射影後cosを独立した2つの証拠とは扱わない。射影後約0.98／射影前約0.72の差は学習した座標変換を含む。射影器だけが学習した、射影器が全て吸収した、あるいは射影前cos低下がSemantic表現の悪化を証明した、とは解釈しない。全体平均なので低活動ROIだけの未解決誤差も分からず、蒸留が飽和したとは断定しない。

次の提案：追加の系列長学習より、既存重みと同一clipで末尾だけの損失から過去入力z／観測可能な状態への時間別勾配を測り、直前・32・128窓前・clip先頭などで減衰を見る診断を優先する。ゼロが出る場合は小規模FP32対照で低精度の影響を分け、同じ自然低活動ROIの保持／退出も確認する。これは診断候補で、内部状態の観測には追加実装が必要な場合がある。今回新規学習・GPU診断は実装／起動していない。


## 141. 通常／重み付きCE×履歴保持／リセットの4条件を実装（2026-12-10、実GPU前）

ユーザーの依頼により [4条件の実行手順](semantic_class_weight_study.md)を追加。新しい精度結果ではない。`bash tools/run_semantic_class_weight.sh --follow --gpus 0,1,2` でサーバーCPU数値テスト→smoke各3更新→元の共通初期値へ戻す→各1,000更新のSemantic共同微調整→全native公開val／全体・Q1〜Q5／全11class評価と自然区間／ROIまで実行する。出力 `/home/iASL/Arata_repo/EventState/outputs/semantic_class_weight_20261210`、同名`.log`。M3ED共通train3／公開val2・seed0、E1 Encoder＋LSTM（h蒸留）・12層後スキップ。元モデルとh-headは旧jointFTと同じ完了済みT32 `E1_b12_skip_seq32` のsource chainから取得し、旧jointFTの学習済み重みやT512の重みは初期値に使わない。

| 条件ID・条件名 | 学習CEの重み | 学習時履歴 |
| --- | --- | --- |
| `E1_b12_skip_semft_ce_keep` 通常CE・履歴保持 | 全11class1.0 | clip内保持／Stream境界detachで継承 |
| `E1_b12_skip_semft_ce_reset` 通常CE・毎窓リセット | 全11class1.0 | 毎窓初期化 |
| `E1_b12_skip_semft_weighted_keep` 重み付きCE・履歴保持 | background(0)／road(5)だけ0.5、他1.0 | 通常CE keepと同じ |
| `E1_b12_skip_semft_weighted_reset` 重み付きCE・毎窓リセット | 同上 | 通常CE resetと同じ |

T32・R1＋S1を逐次backward、FP32既定（V100向け）、1,000成功更新×64窓＝各64,000入力窓。encoder／LSTM／h-headを更新、蒸留projector固定、RGB蒸留・mask・Crossなし。全4条件の同入力tensor／ラベル支持／時計schedule／元重みhead hashと実更新・入力数を照合し、各armの損失重み／正規化をcheckpointと評価でも検査する。通常CEを含めR/S全有効GTの重み和を共通分母とし、ignore255は分子／分母から除く。クラス別画素数／無重みCE総量／重み付きCE総量と勾配を各更新のtrain.jsonlへ保存する。

評価側はクラス重みを変更せず混同行列から通常の全体・活動量群別・全class IoUを計算する。keepモデル2条件は連続と同head毎窓reset、resetモデル2条件は毎窓reset。全6読み出し×全6群、クラス名付きIoU／precision／recall／支持と車→road／車偽陽性、既存自然2区間／固定ROIの保持・recoveryを保存する。union0のIoUは未定義のまま、mIoUのクラス集合・平均方法は旧native評価と同じ。損失ごとの履歴効果／keep−reset学習差、重み付き−通常とその差の差をsummary.jsonへ保存し、comparison.txt/csvも出力する。

空きGPU最大3枚で条件単位に並列、4条件目は待機。親/子logを追跡でき、現工程の実測ETA/JST、同じ履歴方針を持つ待機条件の推定を表示。外部GPU待ち・初期照合・最終書出しは除き、後続未計測工程がある間は全体ETAを確定しない。成功済みartifactだけplan/manifest/SHA照合再利用し、partialと旧2条件の出力は保持する。実装SHAの変わった旧planを新コードへ付け替えない。

Macで新4条件18件を含むSemantic系stdlib63件、Python10ファイルAST、shell構文、4条件のplan-only表示が成功。4armの重みidentity・同入力/予算hash照合・3GPU配布・旧2arm契約、summaryの2×2差、6読み出し×6群×11class CSV、smoke-only停止、評価失敗時に親成功印を出さないこと、follow/新logprefix・待機条件の実測ETAを確認した。重み付きCEのR/S合同平均と逐次勾配一致、all-one通常CE一致・一律重み倍率相殺、ignore／無ラベルStream、実encoder/LSTM/head更新、新4条件のnative評価fixtureはサーバーCPU数値テストへ追加した。新4条件の実GPUsmoke・学習・所要時間・精度はまだ未測定で、今回Macから学習は起動していない。


## 142. M3ED UCityのRGB・event・hあり／なし4分割動画（2026-12-11、既存予測の編集）

ユーザーが再転送した `~/Downloads/sequence_retention_review_20261209/` から、既存UCity動画のT32パネルを選んで2×2へ再配置した。[入出力・SHA・配置・時計照合](evaluation_records/20261211_m3ed_four_panel_video.json)。新しい実験精度や推論結果ではない。対象は `E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・12層後スキップ・T32、M3ED共通train3／公開val2、seed0。T512や重み付きCE共同微調整のモデルではない。

| 上段左 | 上段右 |
| --- | --- |
| RGB参照（モデルへ入力しない） | GEPイベント入力 |
| 下段左：hあり、推論でもLSTM状態保持＋h専用head | 下段右：hなし、encoder-only z＋z専用head |

同じStage1モデルからの読み出しであることをbackbone SHAで確認した。z/hのheadはそれぞれ別に学習したもの。元は `runs/m3ed_semantic_ucity_small_loop_sequence_retention/render-53ab4f2acba442ae807a5fbaefe5af81/comparison.mp4`、元動画SHA `435f15c6723fc62096a0b19061dc36847d9fa78ab8f51a41ba716daced549c90` とplan SHAをmanifest照合した。RGB/eventは各上段640x418、T32 h/zはy836の中央／左640x418を使い、元の条件名・フレーム指標見出しを維持する。旧onset-reset比較の「両枝が状態更新」文言を含むfooter第1行は除き、活動量・色凡例・グラフを残した。

出力 `/Users/at/project/research/EventState/outputs/sequence_retention_four_panel_20261211/m3ed_ucity_T32_rgb_event_h_vs_z.mp4`、1280x932、H.264、60.68秒、1,517フレーム、50,397,660 bytes。SHA `828cde947c2daa723ba1881d8d463646fb77be6d8646003e1b7b0a38573c1ed8`。元の全packet PTS／frame数と一致、15秒の書出しframeを目視確認。内容のnative入力区間はsource252.56–313.20秒（60.64秒）で、元動画の終端frame込みcontainer長60.68秒を維持した。ffmpegによるcrop／再圧縮のみ、新しい推論・学習・定量再評価は行っていない。元フォルダーは不変、編集レシピとmanifestも出力先へ保存した。

同日、ユーザーのRGB/BGR順の指摘を受け、RGB参照パネルのみR/B交換した `_rgb_corrected.mp4` を追加した。イベント／Semantic予測／凡例にはチャンネル交換を適用せず、元3x3動画から再編集。修正版も1280x932・60.68秒・1,517フレーム、元全PTSと一致し、1秒frameを目視確認。[記録JSON](evaluation_records/20261211_m3ed_four_panel_video.json)の `preferred_output` を修正版とし、元出力と補正内容・SHAを両方保存した。今回の原HDF5／prepared PNGは未取得のため、raw色規約や準備時の取り違えまでは確定しない。学習・教師・予測値の再計算は行っていない。


## 143. M3ED RGB/BGR監査：教師抽出・Stage1へ波及するコード経路を確認（2026-12-11、実cache照合待ち）

ユーザーが動画表示に限る問題か、教師特徴／Stage1へ影響しないかを確認依頼。[詳細監査](m3ed_rgb_color_audit_20261211.md)、[根拠・source SHA・確認境界](evaluation_records/20261211_m3ed_rgb_color_audit.json)。新しい精度結果ではない。参照は `E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・12層後スキップ・T32、M3ED共通train3／公開val2・seed0、教師cache `/home/iASL/Arata_repo/dataset/m3ed_cache/dinov3_vits16_640x352` を使う共通Stage1系統。対象原画像とtoken実体はMacにない。raw HDF5はユーザー回答で現在参照不可、sig-gpu5のSSH認証も通らないため実cache由来の直接判定は未了。

コード／一次情報：公式M3ED converterはcv_bridgeの既定passthrough/OpenCVの3ch BGRをHDF5へ無交換保存する。現 `prepare_m3ed.py:380–393` はそれをremap後、同249行でPIL PNGへ無交換保存する。教師generatorは `aligned_rgb` の同PNGを `cache_dinov3_features.py:500–509` でRGBとして読み、RGB mean/stdで正規化してDINOへ入力する。`m3ed.py:357,495` から実cacheのpatch_tokensを読み、`engine.py:219–226,569` でStage1の蒸留targetへ渡す。オンライン教師も同画像経路に交換処理がない。よって当標準経路で作ったcacheには表示以外へ波及する欠陥がある。既存各cacheがこの作り方か、教師差／精度差がどの程度かまでは未実証。

metadataの `color_space=RGB` は固定宣言で画素由来の検査ではない。このM3ED cache生成器はsource画像pathを保存するが入力画像hashやR/B変換履歴がなく、通常のモデル／grid／正規化照合だけでは検出できない。既存の高い教師cosineもそのtargetとの一致を示すだけで、正しい色順の保証にはならない。原画像修正だけで既存cacheやStage1重みが直るわけではない。

| 対象 | 今回の範囲判定 |
| --- | --- |
| M3ED教師token／Stage1 E0/E1/E2・配置／skip／mask／系列長等 | 影響cacheを使えば蒸留targetへ波及。既存Stage1由来の下流・追加学習も初期値依存が残る |
| 学生GEP／活動量・正規化統計 | 生イベントx/y/t/pから独立に作るためカメラRGBの色順から直接変わる経路なし |
| M3ED Semantic／Depth／pose target | 公式整数predictions／配列を整合・変換する経路。誤ったprepared RGBから今回生成していない |
| DSEC | cv2.imread→cv2.imwrite→PILの規約が対応し、同じM3ED固有の保存欠陥は未検出。全DSEC cacheの実体監査済みという意味ではない |

実体照合用に `tools/audit_m3ed_teacher_color.py` を追加。実checkpoint configからprepared/cache/教師重みを取得し、train3の非初期中間frame各1枚で、現PNG／R-B交換PNGを同じDINOへ入力して実tokenとのRMSE/MAE/cosを測る。既定CPU4threads、既存pinned DINO checkout／重みだけ使用しネット取得禁止、Stage1 checkpointはmmapでconfigを読む。教師SHA／metadata／timestamp／sourcepathと入力前後hashを照合。出力 `outputs/m3ed_teacher_color_audit_20261211` のreportと候補画像だけを書き、既存画像/cache/checkpointは不変、既存出力への上書きも拒否する。

Macで18件のstdlib検査（候補一致4分類・閾値・固定sample・metadata・既存出力／symlink保全・ML未import）と2ファイルAST、helpが成功。実特徴抽出／cache数値照合は未実行。`as_stored_png_match` は現PNG由来との整合、`rb_swapped_png_match` は交換候補との整合で、rawがないままの正色認定や全cache保証ではない。

研究上の扱い：M3EDの結論を正しいRGB教師条件の証拠とする解釈は実体監査まで保留する。同cacheを共有した相対比較の記録は残るが、正色教師での順位／効果量は未確認。この件だけでLSTM長期保持の不調の全原因と断定しない。旧結果は消さず、影響が確認された場合だけ新rootのRGB／教師cacheと基準条件からの再評価を設計する。今回は既存データ修正・再学習・実行中ジョブ停止はしていない。


## 144. クラス重み×履歴方針4条件完了：keepの全体/Q1改善は履歴リセット時にも残る（2026-12-11）

ユーザーから6読み出し×6群＝36スコア、5比較×6群＝30差、計66表示値と親完了行を受領。[全提供値・条件・丸め照合・派生差](evaluation_records/20261211_semantic_class_weight_results_received.json)。出力 `/home/iASL/Arata_repo/EventState/outputs/semantic_class_weight_20261210/summary.json`、クラス別CSVは同`comparison.csv`。M3ED共通train3（penno_big_loop／penno_small_loop／city_hall）／公開val2（rittenhouse／ucity_small_loop）、seed0。全条件E1 Encoder＋LSTM（h蒸留）・12層後スキップ・Semantic共同微調整、共通元 `E1_b12_skip_seq32` model／h-head、T32・R1S1・FP32、CEのみ。案内した予算はsmoke各3→共通初期値に戻して各1,000更新／64,000窓。今回実予算・hash・class／ROIのraw JSONは未受領で、案内条件と表示の実数を混同しない。

親の `Completed matched Semantic joint fine-tuning: .../summary.json` は現コードでは全4smoke／本学習／native評価と同予算・初期値・入力／ラベル・評価支持の照合、summary／comparison.txt／csv・親_SUCCESS保存後に出る。requested workflow正常終了のログとして記録するが、こちらが生JSONや成功印を直接取得して検証したわけではない。

| 条件ID・条件名 | 推論 | 全体% | Q1% | Q2% | Q3% | Q4% | Q5% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `E1_b12_skip_semft_ce_keep` 通常CE・履歴保持学習 | continuous | 37.652 | 26.479 | 48.344 | 51.028 | 49.763 | 48.710 |
| 同上 | 同head frame_reset | 37.505 | 26.359 | 48.070 | 50.688 | 49.507 | 48.623 |
| `E1_b12_skip_semft_ce_reset` 通常CE・毎窓リセット学習 | frame_reset | 38.204 | 27.203 | 48.297 | 50.997 | 50.126 | 48.959 |
| `E1_b12_skip_semft_weighted_keep` 重み付きCE・履歴保持学習 | continuous | 37.932 | 26.940 | 48.213 | 50.998 | 49.809 | 48.807 |
| 同上 | 同head frame_reset | 37.903 | 26.928 | 47.857 | 50.584 | 49.487 | 48.634 |
| `E1_b12_skip_semft_weighted_reset` 重み付きCE・毎窓リセット学習 | frame_reset | 37.890 | 26.810 | 48.026 | 50.918 | 50.024 | 48.915 |

通常CEは全11class重み1.0、重み付きCEはbackground(0)／road(5)だけ0.5、他1.0。R/S全有効GTの重み和で正規化する。評価mIoUにはこの学習重みを使わない。

| 提供された差（pt） | 全体 | Q1 | Q2 | Q3 | Q4 | Q5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 通常CE・同keepモデルのcontinuous−frame_reset | +0.147 | +0.120 | +0.274 | +0.339 | +0.256 | +0.087 |
| 通常CE・keep学習主評価−reset学習主評価 | -0.552 | -0.724 | +0.047 | +0.031 | -0.364 | -0.249 |
| 重み付きCE・同keepモデルのcontinuous−frame_reset | +0.029 | +0.012 | +0.356 | +0.414 | +0.323 | +0.173 |
| 重み付きCE・keep学習主評価−reset学習主評価 | +0.042 | +0.130 | +0.187 | +0.080 | -0.215 | -0.108 |
| 重み付き−通常CE・keep連続主評価 | +0.280 | +0.461 | -0.131 | -0.029 | +0.047 | +0.097 |

事実・解釈：重み付きkeepの全体／Q1は通常keep比+0.280／+0.461pt改善する。一方、同keepモデルをframe_reset推論しても改善は表示値差で+0.398／+0.569pt残り、continuousより大きい。同モデルの履歴効果は通常CE+0.147／+0.120から重み付き+0.029／+0.012ptへ縮小した。改善を推論時の記憶利用強化へ帰属できない。reset介入は状態分布を変え、瞬時のLSTM処理も残るので、「空間encoderだけが良くなった」「内部記憶が失われた」とまでは限定しない。

重み付きkeep−重み付きreset学習の+0.042／+0.130ptも分けて見る。同じframe_reset推論でkeep学習モデルはreset学習モデルより表示差+0.013／+0.118pt。この差と同headの履歴効果+0.029／+0.012ptで主評価差になる。特にQ1の小さい主評価優位の大部分は、推論時に履歴を切っても残る差である。

4条件の主評価で最も高い全体／Q1は通常CE reset学習38.204／27.203%。重み付きkeepは表示差で−0.272／−0.263pt下回る。Q2／Q3の主評価最高は通常CE keep、Q4／Q5は通常CE resetで、重み付き条件が4主評価のいずれかの群で最高になったわけではない。重み付きresetは通常reset比で全体−0.314／Q1−0.393pt、全6群で低い。

2×2の学習方針差は通常CE−0.552／−0.724→重み付き+0.042／+0.130pt、差の差は+0.594／+0.854pt。これはこのseed／予算で重みの効果が学習時の履歴方針によって異なる観測であり、keep側改善とreset側悪化の両方を含む。長期記憶の強化を直接示す交互作用とは呼ばない。

Q2〜Q5の履歴効果は重み付きで提供差から+0.082／+0.075／+0.067／+0.086pt大きい。ただしQ2／Q3ではkeep絶対精度が−0.131／−0.029ptで、reset読み出しがさらに低下した結果も含む。Q4／Q5に小さいkeep絶対改善はあるが、単seed・小差で有意差／同等性は判断しない。重み付きCEが全活動域で無効、あるいは全活動域で記憶が悪化した、という一般化もしない。

提供差を正本として保存し、表示スコアからの再計算は別欄に置いた。通常CE Q3履歴差は表示減算+0.340に対し提供+0.339、keepの重み効果Q3は表示−0.030に対し提供−0.029、Q4は表示+0.046に対し提供+0.047など最大0.001pt。全30比較をDecimalで検証し独立丸めの範囲で一致した。

次：クラス別IoU／車precision・recall／クラス別CE寄与と自然ROIの保持・退出値は未受領なので、車／人が改善した、roadがlossを支配した、偽残存が増えたかはまだ判断しない。新学習より、保存済みcomparison.csv／train.jsonlとRGB/BGR教師cache監査の回収を優先する。jointFT本体はSemantic CEのみでRGB教師を直接使わないが、元Stage1初期値の色順問題は未解決である。今回の結果だけでそれを修復した／説明できたとは扱わず、旧数値を保存したまま留保する。

## 145. 現在窓の空間的補完と低活動移行後の物体認識の保持（2026-12-11、定性的考察）

ユーザーは、イベント分布に沿う特徴マップに対し、RGB教師で蒸留したencoderの可視化では、輪郭付近にイベントが偏る場合にも、車体内部や空などで同じ領域内の特徴が類似して見えると報告した。現在窓の輪郭や周囲の文脈から、局所的にイベントが疎な領域の特徴を推定するという解釈と整合する。可視化の比較条件、層、射影、対象系列・時刻、seed、split、出力パスは今回未提示であり、特徴の見た目だけから蒸留の因果効果や画素単位の認識精度は確定しない。M3EDの教師cacheの色順については§143の監査が継続中である。

既存のM3ED公開val2では、seed0の `E1` E1 Encoder＋LSTM（h蒸留）・Patchwise LSTMをエンコーダのみで推論しても、低活動群Q1のmIoUは28.404%で、`E0` E0 Encoder（z蒸留）の25.401%を上回った。E1のh読出しは29.109%で、z/hのheadは別学習である。DSEC公式test3では同じE1のz単独がE0を下回るため、訓練時のLSTMを介した改善の再現範囲はデータセットと設定に依存する。条件・seed・split・出力 `outputs/stage2_encoder_only_semantic_20261206/summary.json` は§119–120参照。

一方、M3ED UCityの自然低活動区間では、seed0・共通train3／公開val2の `E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・12層後スキップで、RGB上に見える前方車の内部が道路と予測された。開始前履歴の保持と開始時1回リセットの固定車体ROI内の予測差は開始後0.72秒までで、5–10秒の継続推論でも参照車画素の98.511%が道路と予測された。選択した固定ROIと疑似ラベルに基づく出力の結果である。観察区間は完全無イベントではなく、内部状態の保持時間は測っていない。条件・出力 `outputs/sequence_retention_review_20261209/` は§126、再帰枝の出力診断は§127、4分割動画は§142参照。

## 146. 局所活動ゲートのM3ED推論比較が正常終了（2026-12-11、指標未受領）

ユーザーから `env/bin/python -m tools.eval_sequence_activity_gate --follow --gpus 0,1,2` の[完了ログ](evaluation_records/20261211_sequence_activity_gate_completion_received.txt)を受領。PID 3738545、サーバーCPUの小テンソルテスト4件が2.78秒で通過し、UCityはGPU 0で7,829入力（表示前6,313＋表示1,516）、RittenhouseはGPU 1で7,269入力（表示前6,268＋表示1,001）を処理した。親の最終行は `Completed: /home/iASL/Arata_repo/EventState/outputs/sequence_activity_gate_20261211/summary.json`。

§125–126のM3ED共通train3／公開val2・seed0の `E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・12層後スキップと既存h-headを使用。同じ系列・入力時計で通常更新／局所活動ゲートを比較する。ログの起動コマンドには設定の上書きがなく、現行の既定は3×3パッチ近傍、更新候補の重みが50%になるGEP発火画素率1%。新規学習はなく、両条件とも収録系列の最初の入力から状態を更新した。保存plan本体は未受領。

親の最終行は、両workerの成功印、時系列CSVと指標JSONのSHA-256、元plan・場面・ゲート設定の照合、元の重みと評価資料の最終再照合、親summaryと成功印の保存を通過してから出る。今回、こちらからサーバーの生成物を再取得する試行はSSH認証で拒否された。このログで確認できた範囲はサーバー推論の正常終了までで、車の再現率・車→道路・偽陽性率などの値と全体所要時間は未受領。

次は保存済みの親 `summary.json` と2系列の `metrics.json` を回収する。全画面Q1の車IoU、UCity固定ROIの低活動開始後5–10秒・10–20秒の車再現率と道路への誤分類率、回復区間の非車画素上の車偽陽性率を同じ参照画素で比較する。固定ROIとInternImage疑似ラベルに基づく出力評価であり、回復区間の偽陽性率は同一物体の退出を追跡した値ではない。

## 147. 局所活動ゲートで車IoUは上昇し、UCity前方車の認識改善は限定的（2026-12-11）

§146の[受領フォルダー](evaluation_records/20261211_sequence_activity_gate_results_received.json)を照合した。サーバー出力は `/home/iASL/Arata_repo/EventState/outputs/sequence_activity_gate_20261211/`。M3ED共通train3／公開val2・seed0、`E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・12層後スキップ、同じ学習済みバックボーン・h-head。通常更新と、3×3パッチ近傍・発火画素率1%で更新候補を50%混ぜる局所活動ゲートを系列先頭から比較した。新規学習は0。対象の低活動区間はUCity 50.64秒／1,266入力、Rittenhouse 30.04秒／751入力。支持はInternImage疑似ラベル。

親・子の成功印、worker結果と親summaryの両CSV・両指標JSONのSHA-256、元plan、チェックポイント／headの記録上のSHA、表示2,517入力の時計と活動数を照合した。保存された整数混同行列から両条件の指標を再計算し、1秒別集計の和が低活動区間全体と一致することを確認した。通常更新は、§126のh保持と全画面の各区間・低活動中の全1秒ビン、UCity固定ROIの既存区間の混同行列が一致した。実際の重みファイルは今回の受領範囲外。

### 全画面の低活動区間と回復区間

全行 `E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・12層後スキップ。割合は%、差はパーセントポイント。矢印は通常更新 → 局所活動ゲート。

| 系列 | 低活動 車IoU | 低活動 車再現率 | 低活動 車偽陽性率 | 低活動 全クラスmIoU | 回復 車偽陽性率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| UCity | 26.059 → 28.748 | 39.082 → 40.259 | 7.155 → 5.732 | 22.930 → 22.836 | 1.12848 → 1.12869 |
| Rittenhouse | 39.014 → 41.886 | 63.225 → 63.463 | 2.193 → 1.820 | 28.786 → 32.980 | 0.55798 → 0.54610 |

低活動区間の車IoUの差はUCity +2.690ポイント、Rittenhouse +2.872ポイント。車IoUを `車TP / (参照車画素 + 車FP)` として、先にTPだけ変え、次にFPだけ変える順で差を計算すると、UCityはTP +0.785／FP +1.905ポイント、RittenhouseはTP +0.147／FP +2.725ポイント。両系列とも、この順での算術分解では偽陽性の減少が主成分。車IoUの改善をそのまま前方車の保持効果とは解釈しない。

### UCity固定車体ROI

座標は§126と同じ `[330,390)×[245,305)`。全行は同じT32条件で、1秒ビンの整数カウントを合算してから割合を計算した。5–20秒の1,350,000画素はすべて参照車画素。

| 低活動開始後 | 参照車画素 | 通常更新 → ゲートの車再現率 (%) | 通常更新 → ゲートの車→道路 (%) |
| --- | ---: | ---: | ---: |
| 5–10秒 | 450,000 | 1.489 → 6.378 | 98.511 → 93.622 |
| 10–20秒 | 900,000 | 1.686 → 4.170 | 98.314 → 95.830 |
| 5–20秒 | 1,350,000 | 1.621 → 4.906 | 98.379 → 95.094 |

5–20秒の車TPは21,878から66,235画素に増えたが、ゲートでも95.094%が道路と予測された。既存の同バックボーンz読出し（別学習head）の再現率は5–10秒4.376%、10–20秒4.084%。ゲートとの差は順に+2.002／+0.087ポイント。ここで確認されたのは前方車の車体領域における部分的な出力改善で、保持に寄与した観測時刻は分離していない。

高活動に戻った回復区間では、同ROIの車偽陽性は両条件とも75／446,400非車画素（0.01680%）。ただし、低活動開始40秒後から低活動終了50.64秒までのROIでは、同じ298,379非車画素上で車偽陽性が16,030→17,703画素（5.372%→5.933%）に増えた。ROIは固定で、対象の移動・退出を追跡した値ではない。比較は単seed・同じ2場面に限る。ゲート係数の因果や他系列での一般化について追加計測はしていない。

## 148. UCityの固定マスク／Flow追跡が正常終了（2026-12-11、指標未受領）

ユーザーから `env/bin/python -m tools.eval_ucity_mask_tracking --follow --gpus 0,1,2` の[完了ログ](evaluation_records/20261211_ucity_mask_tracking_completion_received.json)を受領。PID 3928187、サーバーCPUの小規模テスト10件が0.65秒で通過。GPU 0で `E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・12層後スキップの既存エンコーダとz専用ヘッドを使い、`z` 単体／`z_fixed_mask` 固定マスク／`z_flow_mask` Flow追跡を再学習0で比較した。元モデルはseed0、M3ED共通train3／公開val2。評価は公開valの `car_urban_day_ucity_small_loop` 1区間、入力はGEPイベント、採点はInternImage疑似ラベル。先行6,313窓は時計を照合し、表示1,516窓を推論した。worker最終表示は入力7,829／7,829。

親最終行は `Completed: /home/iASL/Arata_repo/EventState/outputs/ucity_mask_tracking_20261211/summary.json`。現行のlauncherではCSV・指標JSONのハッシュ、元planと成果物、設定、両必須スコープの処理フレーム数の照合後に親summaryと `_SUCCESS` を保存する。今回、こちらからの成果物取得はSSH認証で止まったため、数値と成果物の生データは未受領。ログの23:02 JSTは推論工程の終了見込みで、全体の実測終了時刻・所要時間は未受領。

次は保存済み `summary.json` で初期マスクと前方車の固定ROIの重なり、低活動開始5–20秒の車再現率／車→道路、開始40秒以降と回復区間の旧位置での偽陽性率、Flowの移動・保持判断数を比較する。旧位置での偽陽性は参照非車画素へ車と予測した割合で、物理的な発進時刻や物体の退出を直接計測した値ではない。再推論は不要。

## 149. UCityの固定マスク／Flow追跡は前方車の初期化を確認できず（2026-12-11）

§148の出力 `/home/iASL/Arata_repo/EventState/outputs/ucity_mask_tracking_20261211/` を受領した。[受領結果・再集計](evaluation_records/20261211_ucity_mask_tracking_results_received.json)。M3ED共通train3／公開val2・seed0の `E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・12層後スキップの既存z-head、公開valのUCity 1区間。新規学習0。保存なしの `z`、`z_fixed_mask` z＋固定マスク、`z_flow_mask` z＋Flow追跡を、同じGEP入力と近傍のイベントで支持されたz車マスクから比較した。親成功印、CSVと指標JSONのSHA、元plan、既存z-headとバックボーンの記録上のSHA、表示1,516入力の時計・活動数、混同行列からの再計算を照合。z単体の全画面の混同行列と1秒別指標、および固定車体ROIの集計は§126のzと一致した。採点にはInternImage疑似ラベルを使用。学習済み重み本体と追跡マスク画像は今回の受領対象外。

**前方車のマスクの初期化は確認できなかった。** 初回保存は低活動開始5秒前の252.56秒、6,953画素中5,433画素が参照車で、既存固定車体ROIとの重なりは0。ただし、この初回はROI自体に参照車画素がない。低活動開始257.56秒には同ROI内の参照車2,586画素中2,585画素を `z` が車と分類した。この窓で両追跡枝は保持を選び、固定側の保存マスクは右端の `[547,640)×[165,352)` 内で、ROIと0画素重複だった。固定マスクの総4,370画素中、有効参照は1,277画素、そのうち車は108画素。Flow側は1,792画素と記録されているが、座標や物体IDは保存していない。固定側の右端領域を前方車の旧位置としては扱わない。

### 固定車体ROIの比較

全行 `E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・12層後スキップ。割合は%、同じ参照支持で整数集計から計算。低活動開始からの経過秒を示す。

| 指標・区間 | `z` 単体 | `z_fixed_mask` 固定マスク | `z_flow_mask` Flow追跡 |
| --- | ---: | ---: | ---: |
| 5–10秒 車再現率 | 4.376 | 5.005 | 4.976 |
| 10–20秒 車再現率 | 4.084 | 5.216 | 5.919 |
| 5–20秒 車再現率 | 4.181 | 5.146 | 5.604 |
| 5–20秒 車→道路 | 95.819 | 94.854 | 94.396 |
| 40–50.64秒 車偽陽性率 | 8.761 | 9.183 | 8.761 |
| 高活動への回復 車偽陽性率 | 0.00605 | 0.00605 | 0.00605 |

5–20秒は375窓・1,350,000参照車画素で、車TPは56,445／69,466／75,660。Flowがzより再現率を上げたのは23窓、最長で5窓連続だった。車体ROIの参照車の半分以上を分類できたのは全条件で3窓。40–50.64秒の同ROIの非車298,379画素に対し、偽陽性は26,140／27,400／26,140。Flowと固定との差1,260画素は45.68–45.88秒の6窓に集中し、Flowはzと同じ件数だった。回復区間の非車446,400画素上では全条件が27偽陽性。右端の固定側保存マスク領域では40–50.64秒の偽陽性が固定75,864／Flow81,110画素（同じ非車332,846画素）だった。

Flowの移動推定は571／1,516窓で受理、489窓でワープ適用（うち396窓は再観測による更新も実施、ワープのみ93窓）。全画面の低活動区間の車IoUは26.374／25.963／26.535%。今回の差は自動で選ばれた追跡対象を含む出力の変化であり、前方車の同一性・継続保持・発進後の残像除去は確認できていない。次の診断候補は低活動直前に前方車を捉えたzマスクを同じ窓で両条件へ与え、保存したマスクの位置を各枝で記録してから比較すること。指定した初期位置を使う場合は診断条件として明示する。新規学習・追加推論は行っていない。

## 150. UCityの車予測を画素ごとに残すと再現率と偽陽性率がともに上がる（2026-12-13、保存予測の再集計）

§126の `E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・12層後スキップ・T32、seed 0、M3ED共通train3／公開val2。99,999更新から10,000更新を追加した重みのz専用headとh専用head（履歴保持）を使用。UCity 1区間の事後選択した固定ROI `[330,390)×[245,305)` のみ。参照はInternImage疑似ラベル。元出力は `outputs/sequence_retention_review_20261209/runs/m3ed_semantic_ucity_small_loop_sequence_retention/render-53ab4f2acba442ae807a5fbaefe5af81/predictions.h5`。今回は[前回の抽出](evaluation_records/20261209_sequence_retention_roi_recompute.py)で残っていた3配列を使い、HDF5本体の再取得・モデルの再推論・学習は行っていない。

各時刻の未加工の車予測に、指定した過去の車予測を画素単位の論理和で重ねた。出力を次の入力には戻さない。`last_Ns` は両端を含む直近N秒で、先頭の−5秒より前は参照しない。`onset_union` は低活動開始の境界257.56秒の予測だけを毎窓の予測に重ねる。開始時刻を指定した診断である。どちらも移動推定・連結成分選択・再観測による置換を行わず、§149の自動追跡とは異なる。

全行 `E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）。割合は%。開始後 (5,20] 秒は全1,350,000画素が車、(40,50.64] 秒は298,379画素が非車、回復 (50.64,55.60] 秒は全446,400画素が非車。窓終端で区分し、画素を合算した。偽陽性率は参照非車画素に占める車予測の割合。

| 読み出し | 条件ID・条件名 | 5〜20秒 車再現率 | 40〜50.64秒 車偽陽性率 | 回復時 車偽陽性率 |
| --- | --- | ---: | ---: | ---: |
| z | `last_0s` 追加保持なし | 4.181 | 8.761 | 0.006 |
| z | `last_1s` 直近1秒 | 26.868 | 46.169 | 0.080 |
| z | `last_5s` 直近5秒 | 65.533 | 98.344 | 46.173 |
| z | `last_10s` 直近10秒 | 82.857 | 100.000 | 98.936 |
| z | `last_20s` 直近20秒 | 100.000 | 100.000 | 100.000 |
| z | `onset_union` 開始時の1窓 | 81.944 | 68.629 | 81.944 |
| h | `last_0s` 追加保持なし | 1.621 | 5.372 | 0.017 |
| h | `last_1s` 直近1秒 | 13.260 | 39.114 | 0.157 |
| h | `last_5s` 直近5秒 | 51.764 | 94.322 | 44.046 |
| h | `last_10s` 直近10秒 | 74.525 | 100.000 | 96.311 |
| h | `last_20s` 直近20秒 | 100.000 | 100.000 | 100.000 |
| h | `onset_union` 開始時の1窓 | 79.667 | 62.581 | 79.667 |

開始時のzの車予測2,950画素は正解2,585画素と偽陽性365画素を含む。(5,20] 秒と回復区間では、現在のzの車予測がこの2,950画素からはみ出さず、重ねた結果がどちらも2,950/3,600となった。参照クラスが反転するため前者は再現率、後者は偽陽性率である。20秒保持でも両指標が100%になる。これらは旧位置に同じ出力を残すだけで再現率を高くできることを示す。物体の同一性、輪郭の正確さ、自動で保持を開始・解除する能力は測っていない。

[再集計コード](evaluation_records/20261213_ucity_hold_recompute.py)・[整数値と抽出配列SHA-256](evaluation_records/20261213_ucity_hold.json)・[文献調査と次の比較案](event_silence_object_permanence.md)。受領記録間のHDF5ハッシュ、1,516窓の時計、§126の全区間・時間別の車支持／TP／予測画素数と照合した。各画素で最後に車と判定した時刻を使う独立の再計算でも両枝×6条件×3集計の整数36件が一致した。

## 151. 提案Dの2系列の診断評価が完了（2026-12-13、比較結果は§153）

### 初回の進捗確認

サーバー `/home/iASL/Arata_repo/EventState` で `outputs/sequence_memory*20261213*` を読み取った[ユーザー出力](evaluation_records/20261213_sequence_memory_status_received.txt)を受領。表示された出力は `outputs/sequence_memory_20261213/` の1件で、親 `_SUCCESS` はFalse、`summary.json` と `comparison.txt` は存在しなかった。精度値は未受領。D5学習・評価用ディレクトリもこの検索結果には表示されていないが、別名出力やプロセスの有無は未確認。

計画上の条件は `E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・12層後スキップ・T32（元重みseed 0、M3ED共通train3／公開val2）を凍結し、UCity・Rittenhouseの2区間でD0/D0h/D1/D2/D3/D4を比較する追加学習なしの診断。今回の出力だけでは実際のplan、起動引数、条件、seed、splitを再照合できていない。

親集計は全系列workerの成功と成果物検証後に保存する実装なので、欠落だけで異常終了とは断定しない。次は親 `outputs/sequence_memory_20261213.log`、`logs/<scene_id>.log` とstatus、実行プロセス、系列ごとの成功印を読み取り、実行中・待機・停止を区別する。既存出力の削除・再起動・新規推論は行っていない。

### 追加ログで2 GPUの評価進行を確認（同日）

[親・workerログとstatusの受領原文](evaluation_records/20261213_sequence_memory_running_received.txt)では、CPUの小規模テスト12件が5.30秒で通過し、親PID 4908と2 workerが存在した。実行条件はD0/D0h/D1/D2/D3/D4、`--teacher-source auto --occupancy 0.01 --stability 0.95 --gpus 0,1,2`、元planのSHA-256は `fde9bfbf2c42badc46ad5ee2cb49ee97861c36a1f1c642ea6d5851424b2d8824`。出力は上記と同じ。モデル表記は `E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・12層後スキップ・T32。元重みseed 0・M3ED共通train3／公開val2という計画との対応は既存記録に基づき、重みとplan本体は今回未受領。

| 系列 | GPU / worker PID | 全入力の進捗 | 現工程の進捗 | 現工程の推定残り |
| --- | --- | ---: | ---: | ---: |
| UCity small loop | 0 / 5023 | 4,811 / 7,829（61.45%） | 履歴再生 4,811 / 6,313 | 140.65秒 |
| Rittenhouse | 1 / 5028 | 6,925 / 7,269（95.27%） | 評価 657 / 1,001 | 31.50秒 |

ログの各入力数は継続増加し、提示範囲に例外はない。受領時点ではGPU待機や異常終了ではなく評価中だった。`remaining_seconds` は現工程の残りで、UCityには後続評価1,516窓がある。Rittenhouseの評価実測10.92窓/sを後続にも暫定適用すると、UCityの推論残りは約279秒（4.7分）、ログ上の履歴再生終了14:41 JSTから全推論は12/13 14:43〜14:44 JST目安。2 GPU並列を前提とし、UCity評価速度と最終成果物照合時間は未計測。親・系列別完了印はまだなく、精度値は未受領。再起動は不要で、正常終了後に親comparison.txtを回収する。D5学習・評価はこの起動には含まれない。

### Rittenhouse完了、UCityは評価区間へ移行（同日）

同じ条件・seed・split・出力の[追跡ログ抜粋](evaluation_records/20261213_sequence_memory_rittenhouse_completed_received.txt)を追加受領。RittenhouseのGPU 1 workerは7,269/7,269入力と親側のworker completed行を確認。UCityのGPU 0 workerは履歴再生を完了し、`evaluating memory policies` の6,314/7,829入力（評価1/1,516窓）へ進んだ。表示範囲に例外はない。残る1,515窓に先のRittenhouse実測を暫定適用すると推論残り約139秒、ログ時点から約2〜3分（12/13 14:43〜14:44 JST目安）。残る評価workerは1本で、UCity自身の評価速度と最終照合時間は未計測。親の最終Completed行・成功印・精度表はまだ未受領で、実験全体の完了とは区別する。

### 親プロセスの完了ログを受領（同日）

[受領した最終行](evaluation_records/20261213_sequence_memory_completed_received.txt)の出力先は `/home/iASL/Arata_repo/EventState/outputs/sequence_memory_20261213/summary.json`。先の起動ログと同じ出力先で、`E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・T32・12層後スキップを凍結し、D0 現在窓z、D0h 毎窓リセットh、D1 既存LSTM、D2 局所活動、D3 現在の教師との類似度、D4 保存時からの教師変化を比較した。元重みseed 0、M3ED共通train 3系列／公開val 2系列のうちUCity・Rittenhouseの既知区間という対応は既存記録に基づく。追加学習はなく、D5 学習済みゲートは対象外。

[評価コード](../tools/eval_sequence_memory.py)では、両系列の成果物と入力条件の照合、親の `summary.json`、`comparison.txt`、`_SUCCESS` の保存後にこの行を出力する。親の正常終了として記録した。SSH認証が通らず、ファイル実体と数値は直接確認できていない。次はUCity固定車体ROIの5〜20秒の車再現率、40秒以降と回復時の車偽陽性率をD0h・D1とD3・D4で比較する。保持の改善は未判定。

## 152. Depthの4段skipは置換型4段から大幅に改善し、M3ED Q1で従来E1も上回る（2026-12-13）

ユーザーから `/home/iASL/Arata_repo/EventState/outputs/stage2_skip_placement_depth_20261211/summary.json` の `comparison_to_no_skip` を表示した4ジョブ分の値を受領した。[全24群・150表示値、条件、丸め照合、派生比較](evaluation_records/20261213_skip_depth_results_received.json)。各ジョブは全体・Q1〜Q5について画素集計MAEとフレーム平均MAEの対照／skip／差を含み、DSECは視差MAEも含む。今回の貼付では親完了印・親Completed行は省かれ、元JSON、実モデル／supportのハッシュ、予測そのものは未受領。4ジョブの結果値が揃ったことと親全工程の正常終了は区別する。

[実行条件](common_depth_parallel.md#lstm残差スキップのdepth比較)はseed 0、99,999更新済みStage 1を凍結、VKITTI初期化DPT・50 epoch・batch 4、3・6・9・12層位置の特徴を入力。DSECはtrain37／公開val4、M3EDは共通train3／公開val2。スキップなしの同配置対照とhead recipe・入力時計・正解・有効画素・活動群を照合する実装だが、そのraw provenanceは今回直接再確認していない。条件数・実予算・splitは現行手順との対応であり、貼付の数字自体から再証明したものではない。M3EDの教師色順の留保は§143のとおり。

### 全体のDepth MAE

全行E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM。単位m、小さいほど良い。

| 条件ID・配置 | DSEC 画素集計 | DSEC フレーム平均 | M3ED 画素集計 | M3ED フレーム平均 |
| --- | ---: | ---: | ---: | ---: |
| `E1` 12層後1個・スキップなし | 2.4458 | 2.5905 | 3.6781 | 4.1210 |
| `E1_b12_skip` 12層後1個・skip | 2.5155 | 2.6955 | 3.9252 | 4.2422 |
| `E1_b3_6_9_12` 4段・スキップなし | 3.1025 | 3.2639 | 5.1697 | 5.1499 |
| `E1_b3_6_9_12_skip` 4段・skip | 2.3949 | 2.5685 | 3.6881 | 3.8366 |

同じ4段のスキップなし対照に対する4段skipの全体画素集計MAE差はDSEC −0.7075 m（約22.8%減）、M3ED −1.4816 m（約28.7%減）。全活動群で画素集計・フレーム平均とも改善した。一方、12層後1個へskipを付けると、全体画素集計はDSEC +0.0696 m／M3ED +0.2472 m、全活動群・両集計とも悪化した。skipの一律の有効性ではなく、複数配置時の接続方法に依存する結果である。

### 従来の12層後1個E1に対する4段skipの差

次は表示済みの丸めた値から計算した `E1_b3_6_9_12_skip − E1`。負が改善。単位m。Q1は `p00_20`、以下順にQ5まで対応する。

| データ・集計 | 全体 | Q1 | Q2 | Q3 | Q4 | Q5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DSEC 画素集計 | -0.0509 | -0.1051 | -0.0501 | -0.0404 | -0.0938 | +0.0468 |
| DSEC フレーム平均 | -0.0220 | -0.0629 | -0.0136 | -0.0016 | -0.1120 | +0.0439 |
| M3ED 画素集計 | +0.0100 | -0.5467 | +0.3679 | +0.2266 | +0.1529 | +0.2463 |
| M3ED フレーム平均 | -0.2844 | -0.7454 | +0.1513 | +0.1722 | +0.1197 | +0.1606 |

DSECでは全体画素集計が約2.1%減、Q1〜Q4で改善しQ5で悪化。M3EDでは全体画素集計は約0.3%増でほぼ同程度、フレーム平均は約6.9%減。Q1は画素集計5.1193→4.5726 m（約10.7%減）、フレーム平均5.3364→4.5910 m（約14.0%減）と両集計で改善し、Q2〜Q5は両集計で悪化した。全体を群平均とはみなさない。画素集計は有効画素の多いフレームを強く重み付けし、フレーム平均とは異なるため、M3EDの全体評価は集計によって変わる。今回、有効画素数そのものの分布は未取得。

### DSEC視差MAE

| 条件ID・配置 | MAE (px) |
| --- | ---: |
| `E1` 12層後1個・スキップなし | 1.8708 |
| `E1_b12_skip` 12層後1個・skip | 1.9588 |
| `E1_b3_6_9_12` 4段・スキップなし | 2.3590 |
| `E1_b3_6_9_12_skip` 4段・skip | 1.8435 |

4段skipは同配置対照比 −0.5155 px、従来E1比 −0.0273 px（約1.5%減）。

### 解釈と確認範囲

同じ4個のLSTMを持つ置換型4段に対しskipで大幅に改善したことは、LSTMの個数だけでなく接続方法が重要であるという解釈と整合する。空間特徴の保全、多層の特徴融合、下流headとの適合が改善した可能性がある。従来E1に対してもM3ED Q1の改善は観測されたが、全活動群の改善ではない。今回のDepth評価に同headの履歴保持／毎窓リセット比較はないため、長期記憶や同一車両の保持へは帰属しない。単seedで統計的不確実性とパラメータ数を揃えた対照は未評価。

提供された対照／skip／差は小数4桁で、丸め済み2値の差と提供差に最大0.0001 mの違いがある。提供差をそのまま保存し、48組のMAE差を丸め許容内で照合した。派生比較は表示された値から計算した。新規学習・推論は行っていない。

## 153. 提案Dの特徴選択で低活動時の車IoUが向上し、UCity後半の偽陽性も増加（2026-12-13）

§151の完了後、ユーザーから `/home/iASL/Arata_repo/EventState/outputs/sequence_memory_20261213/comparison.txt` の2系列・6条件の比較表を受領した。[全82表示値と条件](evaluation_records/20261213_sequence_memory_results_received.json)。同じディレクトリの `summary.json`、各窓のCSVと混同行列は未受領。起動ログの元planのSHA-256は[保存済みplan](evaluation_records/20261209_sequence_retention_plan_received.json)と一致した。

`E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・12層後スキップ・T32、seed 0。M3ED共通train 3系列で学習済みの重みとz/h専用linear headを凍結し、公開val 2系列の既知の低活動区間を評価した。参照はInternImageの11クラス疑似ラベル。元の99,999更新済み重みからのT32追加蒸留は640,064窓、10,000成功更新。今回はUCity 7,829窓とRittenhouse 7,269窓の計15,098窓を2 GPUで並列処理し、先行履歴の再生後に1,516＋1,001＝2,517窓を集計した。**今回の学習更新は0回**。D5 学習済みゲートの学習・評価は含まれない。

系列先頭から各条件の状態を更新した。低活動開始時の強制初期化は行っていない。D0はz専用head、D0h以降は共通のh用head。D2はパッチ発火画素率1%未満で保持する。D3は現在のRGB教師に近い候補を選び、D4は保存時と現在の教師のコサイン類似度が0.95以上なら保持する。D3・D4は推論時にRGB教師を参照する診断条件。教師入力指定は `auto` で、系列別の実際の入力経路と物理的な色順は未確認。

### UCity small loop

Q1は区間の全画面、再現率と偽陽性率は事後選択した固定車体ROIでの値。時間は低活動開始からの経過秒。単位は%。

| 条件ID・条件名 | Q1 mIoU | Q1 車IoU | (5,20] 車再現率 | (40,50.64] 車偽陽性率 | 回復時 車偽陽性率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| D0 現在窓z | 23.687 | 26.374 | 4.181 | 8.761 | 0.006 |
| D0h 毎窓リセットh | 21.660 | 26.247 | 4.720 | 10.818 | 0.022 |
| D1 既存LSTM | 22.930 | 26.059 | 1.621 | 5.372 | 0.017 |
| D2 局所活動で選択 | 25.947 | 42.198 | 27.422 | 10.520 | 0.009 |
| D3 現在の教師との類似度で選択 | 42.104 | 73.417 | 100.000 | 20.825 | 0.038 |
| D4 保存時からの教師変化で選択 | 30.644 | 54.815 | 94.861 | 18.561 | 0.031 |

### Rittenhouse

すべて全画面の値。単位は%。Q1は30.04秒までで、開始40秒以降の集計はない。

| 条件ID・条件名 | Q1 mIoU | Q1 車IoU | (5,20] 車再現率 | 回復時 車偽陽性率 |
| --- | ---: | ---: | ---: | ---: |
| D0 現在窓z | 29.074 | 39.114 | 67.761 | 0.519 |
| D0h 毎窓リセットh | 27.234 | 37.794 | 67.846 | 0.623 |
| D1 既存LSTM | 28.786 | 39.014 | 65.236 | 0.558 |
| D2 局所活動で選択 | 32.838 | 45.906 | 68.417 | 0.625 |
| D3 現在の教師との類似度で選択 | 45.176 | 56.421 | 80.291 | 0.480 |
| D4 保存時からの教師変化で選択 | 36.422 | 43.963 | 67.568 | 0.668 |

### 解釈と次の検証

イベントのみで動くD2の全画面Q1車IoUはD1比でUCity +16.139 pt、Rittenhouse +6.892 pt。D3は同じ比較で+47.358 pt、+17.407 pt。D4はRittenhouseで車IoUがD2を下回った。単一seedの既知2区間であり、全valの性能やイベントのみでのD3相当の性能は未確認。

UCityの(5,20]秒は、D2の過去の寄与が99.287%でも車再現率は27.422%。D3・D4はともに過去の寄与が表示上100.000%で再現率は100.000%と94.861%。寄与は各窓の直前の記憶を使う重みの平均で、同じ特徴を保持した時間を示さない。D2の値は375窓でROIの画素位置あたり平均約2.67回の書き換えに相当する。低活動に入る前の保存内容と少数の上書きの影響を切り分けるには、既存の `--reseed-onset` で同じ時刻の特徴から開始する比較が使える。

§150の同じ時刻・ROIでは(5,20]秒の1,350,000画素すべてが車だった。D0・D1の再現率と後半・回復時の偽陽性率の6値は§150の未加工z/hと表示精度で一致する。D3の再現率100.000%だけでは車の輪郭や同一性を評価できない。D3は後半の偽陽性率がD1より15.453 pt高い一方、回復時は0.038%まで下がった。解除の遅れや位置ずれは候補であり、原因や発進時刻は集計値だけでは特定できない。D5でイベントのみの選択を学習した場合は、D1とD2の双方に対して低活動時の認識と旧位置の誤検出を併せて比較する。

### 2026-12-14 追加受領した完了ログの照合

`outputs/sequence_memory_20261213.log` の[受領抜粋](evaluation_records/20261214_sequence_memory_completion_excerpt_received.txt)でUCity 7,829/7,829窓、Rittenhouse 7,269/7,269窓と親の完了を確認した。上記の同一条件・seed・split・出力先について、2系列12行の全82表示値が保存済みの比較表と一致した。同じ評価の再掲として扱う。D5の学習・評価の実行状況はこのログからは判定できない。

## 154. D5の学習完了とイベントのみの評価結果（2026-12-14受領）

[受領ログと比較表](evaluation_records/20261214_d5_training_evaluation_received.txt)・[学習末尾3更新、全59表示値と条件別の差](evaluation_records/20261214_d5_training_evaluation_received.json)。動作確認と本学習はGPU 0でそれぞれ親の完了行まで到達した。評価では2系列の比較表が出力されている。§153と共通のD0、D0h、D1、D2の46表示値はすべて一致した。

### 学習条件と確認範囲

`E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・12層後スキップ・T32のエンコーダ、LSTM、h用射影器、Semantic headを固定し、D5のパッチごとの読み書きゲートを学習した。学習時にRGB教師特徴を利用し、推論時はイベントと過去の記憶だけで選択する。共通分割 `m3ed_semantic_common_v1` のtrain 3系列（Penno big loop、Penno small loop、City Hall）で学習し、公開val 2系列（UCity small loop、Rittenhouse）の既知区間で評価した。

- 動作確認はseed 0、CPUテスト13件通過、96/96窓完了。出力は `outputs/sequence_memory_train_20261213_smoke/controller.pt`。
- 本学習は1 epoch、16,430/16,430窓、1,028更新。出力は `outputs/sequence_memory_train_20261213/controller.pt`。案内条件はseed 0、AdamW、学習率0.001、TBPTT 16窓、教師入力auto。本学習の引数と分割は実装・案内コマンドとの対応で、受領した本学習末尾にはseedの直接表示がない。
- 最終更新はCity Hallの末尾11窓。loss 0.782505、特徴蒸留0.053576、読み出しBCE 0.322124、書き込みBCE 0.406805。記録された勾配ノルム5.823は上限1でクリップする前の値。受領した3更新では損失の和が丸め誤差内で一致した。全学習の収束はこの3行だけでは判定できない。
- 評価出力は `/home/iASL/Arata_repo/EventState/outputs/sequence_memory_20261213_event_with_controller/comparison.txt`。現行コードは両系列の結果を照合し、親の `summary.json` と比較表を保存後、評価の `_SUCCESS` を作成する。今回は評価の成功印、元のJSON、時刻別CSV、実際の重みのハッシュを直接照合していない。学習時の教師の色順は§143の留保がある。

### 低活動時の認識と偽陽性

全行でQ1 mIoUと車IoUは選択区間の全画面。残りの列はUCityでは固定車体ROI、Rittenhouseでは全画面。単位は%。後半はUCityの低活動開始後 (40,50.64] 秒、回復は低活動区間終了後を指す。偽陽性率の分母は各区間の参照非車画素数である。

| 系列 | 条件ID・条件名 | Q1 mIoU | Q1 車IoU | (5,20]秒 車再現率 | (5,20]秒 過去の寄与 | 後半 車偽陽性率 | 回復時 車偽陽性率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UCity | D1 既存LSTM | 22.930 | 26.059 | 1.621 | — | 5.372 | 0.017 |
| UCity | D2 局所活動で選択 | 25.947 | 42.198 | 27.422 | 99.287 | 10.520 | 0.009 |
| UCity | D5 学習済みゲート | 29.868 | 47.745 | 99.658 | 94.097 | 14.127 | 0.022 |
| Rittenhouse | D1 既存LSTM | 28.786 | 39.014 | 65.236 | — | — | 0.558 |
| Rittenhouse | D2 局所活動で選択 | 32.838 | 45.906 | 68.417 | 86.642 | — | 0.625 |
| Rittenhouse | D5 学習済みゲート | 37.664 | 47.214 | 83.013 | 43.401 | — | 0.633 |

表示値から求めたD5−D2の差は、UCityでQ1 mIoU +3.921 pt、車IoU +5.547 pt、ROI車再現率 +72.236 pt、後半の偽陽性率 +3.607 pt。RittenhouseはQ1 mIoU +4.826 pt、車IoU +1.308 pt、全画面の車再現率 +14.596 pt。回復時の偽陽性率は順に +0.013 pt、+0.008 pt。D1に対するQ1車IoUの差は順に +21.686 pt、+8.200 ptであった。

両区間ともD5ではD2より過去の寄与が低く、車再現率は高かった。寄与は各パッチ・各窓の出力に対する直前の記憶の重み `r(1-w)` の平均であり、保存時間を示さない。どの特徴を保存または読み出したかと、連続値による混合の効果は未分離である。§150でUCityの (5,20] 秒は固定ROI内の全参照画素が車であった。D5の再現率は§153のD3 RGB教師による選択（100.000%）に近いが、同じUCityの全画面Q1車IoUには25.672 ptの差がある。同一車両の追跡や公開val全体での改善は未確認である。

次は既存の `metrics.json` と `frames.csv` を使って、UCity後半の各時刻で非車の分母、車偽陽性、書き込み、過去の寄与、記憶の経過時間を突き合わせる。保持解除の遅れと位置ずれは集計値からは区別できない。一般化の検証には同一headでの公開val全系列評価と複数seedでの追試が必要になる。

## 155. 選択的Memoryを含むStage 1の4条件で本学習完了（2026-12-15受領）

[受領した端末ログ4行](evaluation_records/20261215_stage1_selective_memory_completion_received.txt)にGPU 2のE0完了と親の `Completed full` がある。出力は `/home/iASL/Arata_repo/EventState/outputs/stage1_selective_memory_20261214/full/summary.json`。[実行プログラム](../tools/run_selective_memory_stage1.py)は検証済みの再利用を含む全条件の結果を照合し、集約JSONと `full/_SUCCESS` を保存してからこの行を出す。現行手順に基づき、各99,999成功更新の本学習は全4条件で完了と記録する。

- [実行設定](stage1_selective_memory.md)はE0 Encoder（z蒸留）、E1 Encoder＋LSTM（h蒸留）、M1 Encoder＋Memory（y蒸留）、M2 Encoder＋LSTM＋Memory（y蒸留）。E1・M2は12層後スキップ。M3ED共通train3、seed 0、T32、Random 1＋Stream 1で1試行64窓。公開val2とtestは学習・選択に使わない。設定と分割は現行コードからの対応で、端末の抜粋には直接表示されていない。
- E0 Encoder（z蒸留）の学習lossは99,900更新で0.072206、99,980更新で0.073556。後者の100.0%は丸め表示で、最終更新まで19回残っている。22:40 JSTは終了見込み。実際の終了時刻は未確認。
- SSH認証が通らず、集約JSON・成功印・重み本体を直接照合できていない。実入力窓数、スキップ数、最終蒸留損失、α、読み書きと過去の寄与は未受領。次は `training_summary` と `last_update` を回収する。M1・M2の総損失にはゲートの補助項を含む。車の保持・退出後の偽陽性と公開valでのSemantic性能は別途評価する。

## 156. 選択的MemoryのStage 1最終更新と学習予算（2026-12-15受領）

§155の [full/summary.jsonの受領値](evaluation_records/20261215_stage1_selective_memory_full_summary_received.json) を保存した。サーバー出力は `/home/iASL/Arata_repo/EventState/outputs/stage1_selective_memory_20261214/full/summary.json`。重みは同階層の各条件の `checkpoints/step_00099999.pt`。ファイルパス、SHA-256表示値、学習ログパスは受領JSONに記録。実ファイルのハッシュは直接照合していない。

現行の[実行設定](stage1_selective_memory.md)に対応するM3ED共通train3、seed 0、T32、Random 1＋Stream 1、12層後にスキップ付きLSTMを置くのはE1・M2。公開val2・testを除外。seed・分割は設定に基づく。全条件で `world_size=1`、`resume=null`、成功更新99,999、試行数−スキップ数＝成功更新数、入力窓数＝試行数×64を確認。スキップ数の差により最終試行の入力が同じとは限らない。

| 条件ID・条件名 | 入力窓数 | 試行数 | スキップ | 総損失 | 特徴蒸留損失 | 射影cos | Encoder勾配ノルム | LSTM勾配ノルム | α |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 Encoder（z蒸留） | 6,402,240 | 100,035 | 36 | 0.075608 | 0.075608 | 0.97480 | 0.10271 | — | — |
| E1 Encoder＋LSTM（h蒸留） | 6,402,304 | 100,036 | 37 | 0.063406 | 0.063406 | 0.97886 | 0.093982 | 0.016612 | −0.86975 |
| M1 Encoder＋Memory（y蒸留） | 6,403,008 | 100,047 | 48 | 1.5191 | 0.41585 | 0.86138 | 15.585 | — | — |
| M2 Encoder＋LSTM＋Memory（y蒸留） | 6,402,432 | 100,038 | 39 | 0.31797 | 0.12857 | 0.95714 | 2.6631 | 0.33455 | −0.49765 |

| 条件ID・条件名 | 読み出し平均 | 書込率 | 過去の寄与 | 非書込時の読み出し平均（概算） | 読出BCE | 書込BCE | 補助教師有効率 | Memory勾配ノルム |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M1 Encoder＋Memory（y蒸留） | 58.741% | 33.176% | 45.900% | 68.69% | 0.32106 | 0.78221 | 41.078% | 2.9256 |
| M2 Encoder＋LSTM＋Memory（y蒸留） | 64.277% | 34.647% | 57.469% | 87.94% | 0.090028 | 0.099375 | 22.476% | 0.17322 |

損失・cos・勾配・ゲートは最終成功更新の学習バッチ1件の値。αは更新後の係数で、符号や絶対値だけからLSTMの寄与率は求められない。現行の特徴蒸留はコサイン距離と単位正規化後の二乗L2距離の和で、各表示値は概ね `3 × (1 − 射影cos)`。M1・M2の総損失は特徴蒸留と2つのBCEの和に丸め範囲で一致する。E1比の特徴蒸留損失はM1が6.56倍、M2が2.03倍。

- 書込判定wは二値で、過去の直接の寄与は `平均[r(1−w)]`。非書込時の読み出し平均はこれを `1−平均[w]` で割って求めた。M2は書込率もやや高く、書き込まないときに保存特徴をより強く読んでいた。保存期間、対象の正しさ、LSTM経由の履歴寄与はこの値からは分からない。
- M1の書込BCEは一律に確率0.5を出す場合の `ln(2) ≈ 0.69315` より高い。BCEの対象は各モデルの射影器と保存特徴から選ぶため、両モデルで対象パッチや教師ラベルが異なる。正解率や両モデルの優劣は直接導けない。
- [学習処理](../event_state/training/engine.py)では勾配を全体クリップ前に記録する。既定の上限1ならM1とM2はともにこの試行でクリップされた。補助教師の算出には勾配を通さないが、ゲートの予測を通じてBCEからEncoderにも勾配が流れる。BCEが大きな勾配の原因か、長く続いていたかは未確認。

次は直近1万成功更新の記録点を集計する。SSH認証が通らず元ログは未取得。続いて同じ公開val窓・各モデル内で同じ射影器を使い、Memory前の候補と出力yの教師cosの差を全体・活動別・停止後・退出後で比較する。M2のLSTM履歴は維持する。車認識の保持と退出後の偽陽性の判定には別途Semantic評価が必要となる。

<details>
<summary>学習サーバーで保存ログを集計するコマンド（再学習なし）</summary>

通常20更新ごとと最終更新のログを使う。割合の分母は記録された成功更新の件数で、書込BCEは補助教師の有効率が正の件数に限る。擬似ログで集計処理のみ確認した。

```bash
cd /home/iASL/Arata_repo/EventState
env/bin/python -B -S - <<'PY'
import json, math, statistics as st
from pathlib import Path
from tools.summarize_training_logs import parse_log
data = json.loads(Path("outputs/stage1_selective_memory_20261214/full/summary.json").read_text())
for _, run in sorted(data.items()):
    rows = [r.values for r in parse_log(Path(run["log"]))["train"] if 90000 <= r.step <= 99999]
    keys = [next(k for k in run["last_update"] if k.endswith("_distill_loss")), "grad_norm/event_encoder"]
    if "memory_write_bce" in run["last_update"]:
        keys += ["memory_write_bce", "memory_past_weight", "memory_supervised_fraction"]
    print(run["condition"], run["label"], "ログ件数", len(rows))
    for key in keys:
        xs = sorted(r[key] for r in rows)
        print(f"  {key}  中央値 {st.median(xs):.5f}  p95 {xs[round(.95*(len(xs)-1))]:.5f}")
    print(f"  全体勾配>1 {st.mean(r['grad_norm']>1 for r in rows):.1%}")
    if "memory_write_bce" in keys:
        valid = [r for r in rows if r["memory_supervised_fraction"] > 0]
        if valid:
            print(f"  書込BCE>ln2 {st.mean(r['memory_write_bce']>math.log(2) for r in valid):.1%}")
PY
```

</details>

## 157. Stage 1の選択的Memoryと低活動時の特徴保持（2026-12-15受領）

**UCityで前車が写る固定領域では、低活動開始後 (5,20] 秒の全375窓でM2がE1とM2自身の適用前を上回った。** 2動画とも連続Q1の全画面でM2が最良で、回復時はE1を下回る。Semanticの車再現率、同一物体の追跡、退出後の偽陽性率は未評価。

- §156のM3ED共通train3、seed 0、T32、各99,999成功更新。E1・M2は12層後スキップ。公開val2で既に選んだ連続Q1を各1区間と前後約5秒。UCity 6,313窓、Rittenhouse 6,268窓を先行再生し、低活動開始時にも状態を継承。学生入力はイベントのみ。追加学習なし。§154のD5は別の学習・評価。
- サーバー出力 `/home/iASL/Arata_repo/EventState/outputs/selective_memory_review_20261215/`、受領先 `/Users/at/Downloads/selective_memory_review_20261215/`。各系列の `render-*/comparison.mp4` と `frames.csv` を使用。[再集計値とファイル別SHA-256](evaluation_records/20261215_selective_memory_review_received.json)・[検算スクリプト](evaluation_records/20261215_selective_memory_review_recompute.py)・[可視化仕様](selective_memory_review.md)。
- 計画の4条件が§156の集約値と一致。両系列の時刻列は既存の低活動レビューと一致。manifest記載の22ファイル、MP4の全表示時刻と末尾の保持用時刻、CSV全2,517窓、全区間平均を照合した。参照画像欠損0。重み本体の照合と再推論は今回行っていない。
- cosは射影後・PCA前の384次元特徴と同時刻・同位置のRGB教師のコサイン類似度。教師はDINOv3 ViT-S/16で、UCityはキャッシュ、RittenhouseはPNGから取得。表示用の教師PCA 3軸の寄与率合計は34.35%／39.41%。Δcosは同一モデル・同一射影器でMemory適用後から適用前を引いた値。M2の両側に同じLSTMの履歴が入る。独立に学習したE1との差とは区別する。

### 全画面の平均cos

| 条件ID・条件名 | UCity 全1,516窓 | 連続Q1 1,266窓 | 回復124窓 | Rittenhouse 全1,001窓 | 連続Q1 751窓 | 回復124窓 |
|---|---:|---:|---:|---:|---:|---:|
| E0 Encoder（z蒸留） | 0.8034 | 0.7821 | 0.9187 | 0.8262 | 0.7926 | 0.9268 |
| E1 Encoder＋LSTM（h蒸留） | 0.8009 | 0.7787 | 0.9196 | 0.8290 | 0.7961 | 0.9260 |
| M1 Encoder＋Memory（y蒸留） | 0.8075 | 0.7996 | 0.8511 | 0.8195 | 0.8034 | 0.8649 |
| M2 Encoder＋LSTM＋Memory（y蒸留）適用前 | 0.8121 | 0.7967 | 0.8980 | 0.8316 | 0.8069 | 0.9042 |
| M2 Encoder＋LSTM＋Memory（y蒸留）適用後 | **0.8475** | **0.8381** | 0.9008 | **0.8651** | **0.8513** | 0.9039 |

連続Q1は `phase=low` で、UCityは動画 (5.00,55.64] 秒、Rittenhouseは (5.00,35.04] 秒。動画全体の活動群Q1には別の4窓／2窓も含まれる。連続Q1のM2のΔcosは+0.0414／+0.0444、M1は+0.0082／+0.0099。M2がE1を上回るのは連続Q1で1,195/1,266窓と736/751窓、動画内のQ2〜Q5合算で0/246窓と2/248窓。UCityにQ5はない。

回復時のM2のΔcosは+0.0028／−0.0002。Rittenhouseの回復冒頭35.08〜36.12秒は27窓連続で負（平均−0.0073）。回復全体ではM2の適用前から既にE1を下回り、過去の読み出しだけでは差を説明できない。動画は低活動が大半を占め、窓間に時間相関がある。val全体の優劣や独立な反復試験として扱わない。

### UCityの固定車体領域

640×352の画像上の黄枠 `[330,390) × [245,305)`。各パッチと黄枠が重なる面積で重み付けした。事後に選択した固定領域で、車を追跡しない。§150の同じ時刻・同じ枠のInternImage疑似ラベルは低活動開始後 (5,20] 秒に全画素が車。動画の10.04〜25.00秒に当たる。

| 条件ID・条件名 | 375窓のcos | 適用前cos | Δcos | 過去の重み | 書き込み面積率 |
|---|---:|---:|---:|---:|---:|
| E0 Encoder（z蒸留） | 0.5691 | — | — | — | — |
| E1 Encoder＋LSTM（h蒸留） | 0.5238 | — | — | — | — |
| M1 Encoder＋Memory（y蒸留） | 0.6004 | 0.5670 | +0.0334 | 69.24% | 6.37% |
| M2 Encoder＋LSTM＋Memory（y蒸留） | **0.8362** | 0.5252 | **+0.3111** | 96.08% | 1.46% |

差は丸め前に計算。過去の重みは `read × (1 − write)`。図の横軸と以下の時刻は動画開始からの秒数。動画上部のcos表示は全画面平均。

![UCity固定領域でのE1とM2、M2の適用前後差と読み書き](evaluation_records/20261215_selective_memory_ucity.png)

- **20.00秒**　RGBでは前車が残り、黄枠内はGEPの反応が乏しい。E1は0.5639、M1は0.5930、M2は適用前0.7018から0.8729。動画33.00〜42.48秒の238窓（9.52秒分）ではM2の黄枠内の書き込みが連続してゼロ。過去の重みは平均99.84%、cosは平均0.5830から0.8917。
- **28.56〜30.72秒**　前車は枠に残り、交差点で別の車が横切る。28.56→29.16秒にM2の書き込み面積率は0.44→53.56%、適用後cosは0.8606→0.6216。30.04秒には書き込み0%、過去の重み97.85%、適用前0.8328→適用後0.6353（最小Δcos −0.1975）。30.00〜30.72秒の19窓連続でΔcosが負。周辺の動きに伴って保持内容を書き換え、現在の特徴が改善した後もその内容を読む可能性がある。書き込みを止めた対照実験は未実施で因果は不明。
- **52.04〜52.12秒**　前車が画面上方へ移動する付近で、書き込み面積率は0→80.17%、過去の重みは97.82→12.94%。低活動開始40秒超から終了までの266窓ではE1 0.8421、M2 0.8736。M2−E1の平均は+0.0316だが中央値は−0.0116で185窓ではE1が高い。移動により枠内の車と背景の割合が変わる。読み書きの切替から車の誤検出の有無は決められない。

**次の検証案**　E1とM2のStage 1を凍結して各々同じ設定でSemantic headを学習する。公開val全体と活動量Q1〜Q5のmIoU・車IoU、固定領域の保持時の車再現率と移動後の非車画素での偽陽性率を比較する。M2は同じheadでLSTMの状態を保ちMemory出力を適用前のhに差し替える診断も併記する。M1がLSTMを代替できるかは保留。追加ジョブは未起動。

## 158. D5の比較動画生成完了と既存評価の照合（2026-12-16受領）

[受領した比較表と完了行](evaluation_records/20261216_d5_video_completion_received.txt)の2系列名と10行を[§154の評価ログ](evaluation_records/20261214_d5_training_evaluation_received.txt)と照合し、全59表示値の一致を確認。既知の2区間の再推論であり、独立の評価例や新たな学習としては数えない。

- §154と同じ案内条件。M3ED `m3ed_semantic_common_v1` のtrain 3系列／公開val 2系列、seed 0（既定値。今回の抜粋にseedの表示なし）。`E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・12層後スキップ・T32と既存headを凍結。D5 学習済みゲート・イベントのみは `outputs/sequence_memory_train_20261213/controller.pt` を使用する設定。追加学習なし。
- D0h 現在窓h・毎窓リセットとD5は同じ現在候補とh用Semantic headを使う。D5では窓をまたいでMemoryを保持する。D0hからD5で、低活動開始後 (5,20] 秒の車再現率はUCity固定車体ROIで4.720→99.658%（+94.938 pt）、Rittenhouse全画面で67.846→83.013%（+15.167 pt）。§157のM2 Encoder＋LSTM＋Memory（y蒸留）はLSTM状態も継承して共同蒸留した別モデルで、今回のSemantic評価に含まれない。
- D1 既存LSTM・履歴保持からD5で選択した連続Q1の全画面車IoUはUCityで26.059→47.745%、Rittenhouseで39.014→47.214%。UCity固定枠の参照非車画素に対する車偽陽性率は (40,50.64] 秒に5.372→14.127%、回復時に0.017→0.022%。前者には車と背景が混在し、完全退出後だけの値ではない。参照はInternImage疑似ラベル。
- 完了行は `/home/iASL/Arata_repo/EventState/outputs/d5_video_20261215/summary.json`。現行の[動画出力処理](sequence_memory.md#4-d5の予測と読み書きを動画で確認する)では両系列の検査、`index.html` と `_SUCCESS` の保存後に表示される。SSH認証が通らず、動画の目視、元JSONの `comparison_check.same_inputs` と `same_frame_tables` の確認は未了。次はUCityの動画45.04〜55.64秒で、誤検出が生じる場所と過去の重み・書き込みの変化を照合する。

## 159. D5の車保持と道路の誤認を分けて検証（2026-12-16受領）

[検算した集計とSHA-256](evaluation_records/20261216_d5_video_analysis.json)。§158のサーバー出力をMacの `/Users/at/Downloads/d5_video_20261215/` で受領。M3ED共通train3／公開val2の選択済み区間、`E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・T32と既存Semantic headを凍結。D5ゲートのseed 0、学習3系列、1,028更新を集約JSONで確認。前回との `comparison_check` は設定・表示値・両系列のCSVハッシュとも一致。今回の計20ファイルを親JSONのハッシュと照合。MP4の時刻列と末尾保持、CSVの全2,517時刻と§157の時刻の一致を確認した。比較画像はRGB、GEP、InternImage疑似ラベル、各予測とD5の正誤・読み書き。

全画面の割合（%）。全区間は動画に含まれる前後を含む。Q1は選択した連続低活動区間。道路→車は混同行列の参照道路行・予測車列を参照道路行の合計で割った値。奥の道路だけを抽出した値ではない。

| 系列 | 条件ID・条件名 | 全区間 車IoU | Q1 車IoU | Q1 車適合率 | Q1 車再現率 | Q1 道路→車 |
|---|---|---:|---:|---:|---:|---:|
| UCity | D1 既存LSTM・履歴保持 | 32.024 | 26.059 | 43.883 | 39.082 | 15.933 |
| UCity | D2 局所活動で選択 | 46.371 | 42.198 | 58.689 | 60.028 | 8.768 |
| UCity | D5 学習済みゲート・イベントのみ | 51.001 | 47.745 | 57.591 | 73.633 | 16.614 |
| Rittenhouse | D1 既存LSTM・履歴保持 | 48.546 | 39.014 | 50.466 | 63.225 | 1.406 |
| Rittenhouse | D2 局所活動で選択 | 53.878 | 45.906 | 59.135 | 67.235 | 1.220 |
| Rittenhouse | D5 学習済みゲート・イベントのみ | 54.000 | 47.214 | 52.098 | 83.434 | 1.832 |

- UCityの動画20.00秒でD5は停止中の前車を保持する一方、交差点の奥に赤い車偽陽性が帯状に出る。連続Q1で道路→車はD2の3,538,528からD5の6,704,972へ増加（参照道路40,357,824画素・窓）。差は車偽陽性の純増3,620,907の87.45%にあたる。疑似ラベルと予測だけで距離や同一車両を確定できない。
- UCityの黄枠で低活動開始40秒超〜終了のD5偽陽性42,153/298,379（14.127%）は、すべて車と非車が混じる動画48.80〜54.44秒に発生。うち16,937画素・窓は枠内の全パッチを書き換えた窓で発生した。50.56秒はD5とD0hがともに851/905。参照車の消えた54.48〜55.64秒は0/108,000、回復後は96/446,400。旧位置に車が残り続けたという説明は支持されない。
- 同じ枠で動画29.16秒の書き込み面積率はD5約0.4%、M2 Encoder＋LSTM＋Memory（y蒸留）約53.6%。52.04秒はD5が100%、M2が0%。モデルごとに更新時刻が異なる。M2のSemantic性能は未確認。
- Rittenhouseは動画30.80秒で中央奥から右と画面左にも誤検出が見える。低活動開始後 (5,20] 秒の全画面で、D2→D5は車再現率68.417→83.013%、車適合率64.956→55.447%、車IoU 49.972→49.797%。保持と誤検出は別々に評価する。次のGPU利用はユーザー指定のDepthを優先。

## 160. Depth優先度S・Aの開始（2026-12-16）

[実行・再開手順と所要時間の根拠](common_depth_parallel.md#優先度saの実行と進捗2026-12-16)。DSEC train37／公開val4、M3ED共通train3／公開val2、seed 0。Stage 1の99,999更新を固定。Sは4段スキップ・標準E1・12層後スキップ・ConvLSTMの既存DPTを毎窓リセットで各2系列群に再適用。Aは標準E1・ConvLSTM・E2・12層後スキップのEncoderのみから、各データセット4本のVKITTI初期化DPTを50 epoch学習。全体とQ1〜Q5を同じ評価対象で集計する。

サーバー出力は `/home/iASL/Arata_repo/EventState/outputs/stage2_depth_priorities_20261216/`。ログは同名の `.log`、今回の実行計画は `parallel_397dxnjb/plan.json`。sig-gpu5のtmux `depth-sa` で00:20 JST開始。16件の事前検証を通過。SのM3ED 4段スキップの検証特徴抽出（GPU 0）、AのM3ED標準E1のEncoderのみの学習用特徴抽出（GPU 1）から開始した。初期見積もりはS終了12/16 02:40、全終了12/18 15:43 JST。最大2並列、前回の2並列時の実測からの推定であり完了報告ではない。

### 最初の完了条件と学習開始の確認

[サーバーからの初回記録](evaluation_records/20261216_depth_sa_first_result.json)。12月16日00:57 JST、Sの `S_m3ed_E1_b3_6_9_12_skip` が完了。GPU 0は次のDSEC 4段スキップの特徴抽出へ移った。GPU 1の `A_m3ed_E1` は `depth_readout=encoder_only`、seed 0、batch 4、学習率0.0002、50 epoch。1 epoch目の学習バッチ処理後、検証・保存工程への移行を確認。1/16件完了時の見積もりはSが12/16 03:04、全体が12/18 16:06 JST。Aの検証込みの初回epoch所要時間はまだ未反映。

M3ED共通train3／公開val2、`E1_b3_6_9_12_skip` E1 Encoder＋LSTM（h蒸留）・4段残差接続、seed 0、同一DPT。差はリセット−履歴保持。正なら履歴保持の方が誤差が小さい。単位m。

| 活動量 | 評価窓 | 画素MAE 保持 | 毎窓リセット | 差 | フレーム平均MAE差 |
|---|---:|---:|---:|---:|---:|
| 全体 | 26,611 | 3.6881 | 3.7240 | +0.0359 | +0.1116 |
| Q1 | 12,876 | 4.5726 | 4.7981 | +0.2255 | +0.2252 |
| Q2 | 2,516 | 3.9795 | 4.0628 | +0.0833 | +0.1443 |
| Q3 | 3,022 | 3.3786 | 3.3645 | −0.0141 | +0.0215 |
| Q4 | 4,602 | 3.1791 | 3.0996 | −0.0795 | −0.0472 |
| Q5 | 3,595 | 3.0443 | 2.9469 | −0.0974 | −0.0389 |

今回の固定headでは低活動Q1・Q2の両集計で履歴保持が有利であり、高活動Q4・Q5で順序が反転する。Q3は集計法で符号が異なる。特定車両の保持能力や他配置での効果はこの結果単独では判定できない。
