# ScaleEvent に合わせた z/h 蒸留

2026-12-11、通常/road-background0.5重み付きCE×keep/resetの4条件完了と66値を受領（台帳§144）。重みkeepは全体/Q1で通常keep比+.280/+.461pt、同head reset時も+.398/+.569pt改善し、履歴効果は+.147/+.120→+.029/+.012ptへ縮小。推論時の記憶強化には帰属できない。主評価全体/Q1最高は通常CE reset38.204/27.203、重みkeep37.932/26.940。keep-reset学習差の差+.594/+.854ptはreset側悪化も含む。Q2/3の履歴差増はkeep絶対低下と共存。class/ROI/CE寄与とraw予算JSONは未受領、単seed。jointFTはCEのみだがStage1初期値のRGB/BGR留保は続く。次は新学習よりCSV・教師cache色監査を回収。以下の未実行は当時の履歴。

2026-12-11、RGB/BGR教師入力監査（台帳§143、docs/m3ed_rgb_color_audit_20261211.md）。公式M3EDの3ch BGR配列をprepare_m3edが無交換でPIL PNGへ保存し、同PNGを教師抽出がRGBとして読む経路を確認。実cacheが当経路ならStage1全条件へ波及し、動画だけの補正では解消しない。既存教師cosの高さは入力色順の保証でない。rawはユーザー回答で参照不可、実cache照合は未了。CPUの読み取り監査を実装し現PNG/RB交換候補と実tokenの一致を測るが、旧データ/重み/ジョブは変更しない。M3EDで正しいRGB教師としての解釈は確認待ち。GEP/活動統計・公式整数targetsの直接経路と、DSECの対応するcv2入出力は分ける。新精度・影響量は未測定。

2026-12-10、Semantic共同微調整の通常CE/road・background0.5他1.0×keep/resetの4条件を実装（台帳§141、docs/semantic_class_weight_study.md）。元T32 E1/h-head共通、smoke3→各1,000更新64k窓・同入力/labels/予算hash、FP32・最大3GPU、R/S全有効GT重み和で正規化。全群/全class・同headreset・自然ROI保持/退出FPを通常指標で評価、class別CE寄与も保存。RGB特徴蒸留Stage1は変更せず、Semantic誤差をencoder/LSTM/headへ戻す別のtask-adaptation比較。新GPU学習/精度は未実測。以下の相談・未実装は当時の履歴。

2026-12-10、長系列3条件のStage1集約を受領（台帳§140）。全3で625成功更新/skip0/640k窓、encoder/LSTM/h射影器に非ゼロ勾配。直近loss T32 .060503、T512d32 .059920、full .059975、射影cos .979832/.980027/.980008。fullのLSTM勾配はd32よりmedian約12.18%/p95約37.28%大きいが、蒸留／下流の優位性は得られない。lossと射影cosは現行正規化cosine＋二乗L2の定義でloss≃3(1−cos)と結びつき、独立証拠ではない。射影前cos約.72は座標変換前の一致度で、射影器だけ学習／保持能力なしの証拠とはしない。群normは全窓lossの合成なので遠距離勾配やunderflowは未切分け。次は末尾だけのlossから過去z/状態への時間別勾配と同自然ROI保持/退出を調べ、必要なら小規模FP32対照という診断候補。新学習／GPU処理は未実装・未起動。以下のStage1未受領は当時の履歴。

2026-12-10、同予算3条件の102値を受領。台帳§139。T512full−d32のh精度は全体−0.048/Q1−0.049pt、履歴効果−0.105/−0.157ptで、名目BPTT32→512の優位性は得られなかった。T32→d32の微増はzとhがほぼ同幅、full Q1はz28.141%>h27.951%（提供h−z−0.189pt）、hにはreset比+0.802ptの履歴利益が残る。損失が遠い有益な履歴を要求しない/実効勾配が減衰する/状態更新と読出しが不十分、の切分けは未了。グラフ512窓接続を実効的な512窓記憶と同一視しない。単seedで統計判定はなく、保持容量/蒸留一般の否定に広げない。次は保存Stage1ログと必要なら同自然ROIの新モデル診断を優先する候補、新学習/追加GPU処理は未起動。以下の精度未受領は当時の履歴。

2026-12-10、同予算T32/T512実験の親/子全工程完了ログを受領。Stage1 3条件・z/h6head・同h-head reset3条件と予算/初期値/同T512入力hash照合まで通過した正常終了。台帳§138。精度/履歴効果の数値は未受領で、長系列化の改善はまだ判定しない。次は保存JSONから全体/Q1〜Q5と同T512の主比較を回収する。完了学習の再起動不要。以下の未起動/未実測は実装当時の履歴。

2026-12-09、長系列本学習のコマンド依頼を受け、[同予算T32/T512実験](long_sequence_study.md)を実装。T32/acc16、T512/時間勾配32、T512全勾配を、同じT32source・625更新/640,000窓で比較。全3にViTcheckpointと逐次計算を使い、両T512のencoderは512窓一括、cutだけ実LSTM内部で変更する。同T512入力/時計hash・全3初期値hash・実予算一致を要求し、旧headを流用せず新z/hと同h-head resetを評価。主因果比較は512d32/full、T32対512はサンプリング/Random resetも異なる。FP16 scale128固定設定でskipは失敗にし、元probeのscalerとの違いは記録する。新GPU/精度は未確認、起動コマンドは `bash tools/run_long_sequence.sh --follow --gpus 0,1,2`。台帳§137。

2026-12-09完了ログ受領：3方式とも16窓刻みの境界へ到達。joined成功64/OOM80、separate128/OOM144、逐次＋ViT checkpoint592/OOM608（最大成功時allocated29.54/reserved31.04GiB）。親normal completion、台帳§136参照。次の本学習候補は余裕を取るT512だが未採用・未実装・未起動。今回は少数更新VRAM探索の完了で、精度/保持改善や本学習完走を意味しない。以下の途中/未完了記述は当時の履歴。

2026-12-09 21:11 JSTログ受領：修正版はサーバーCPU63件/18subtestsを通過し旧測定15件を再利用。T160はCUDA OOMとして保存、T1024は旧loader例外を通過してGPU計算開始phaseへ到達（成功は未確認）。次のT144はT1024試行終了後の予定。停止/再起動不要。台帳§135参照。以下の未再開記述は当時の履歴。

## VRAM実測：ViT再計算でT512まで到達、T1024のloader停止を修正（2026-12-09）

台帳§134。M3ED共通train3・seed0・FP16のencoder/LSTM/h-projector共同RGB h蒸留で、通常joinedは成功T64/OOM80、R/S逐次は成功T128/OOM192、逐次＋ViT checkpointは成功T512/まだOOM未観測。後者のpeak allocated/reservedは25.59/28.16GiB。各成功は3更新の資源測定で、本学習・精度・自然低活動中の記憶獲得は未検証。T1024はVRAMではなく、短い系列を2Streamへ割るsource前提によりGPU学習前のloader構築で失敗した。長Tのfullclip数に応じ全profile共通2→1分割へfallbackし、旧成功測定を照合して新tagへ再利用する修正。詳細/コマンドは [長系列VRAM探索](sequence_memory_probe.md)。修正後の実GPU再開は未確認。以下の未測定記述は初回実装当時の履歴。

## 長系列の収容可否を先に測る実装（2026-12-09、実GPU未測定）

ユーザーが「行けるだけ試したい」と発言し、[長系列Stage1 VRAM探索](sequence_memory_probe.md)を実装した。通常joined、R/S逐次backward、逐次＋全ViT block activation checkpointingの3方式を、M3ED共通train3・seed0・FP16・既存T32最終skip E1の同じ初期重み/基本h蒸留から比較する。同じTでは入力tensor/教師hashをそろえ、T内detachなし、clip間の状態値継承と更新間detachを保つ。各Tでbackward/実AdamW成功3更新まで含め、T32から倍増して最大測定T1024、CUDA OOMとの境界を16窓刻みに絞る。全成功時のT1024を最大能力と呼ばず、timeout/hostOOM/数値/データ異常は別の失敗とする。

サーバー起動は `bash tools/probe_sequence_memory.sh --follow --gpus 0,1,2`。空きGPU最大3枚、現試行の実測ETA/JSTとログを表示。新しい重みは保存せず、精度比較用の本学習・Semanticは自動起動しない。各Tの入力は2T/試行で等予算な精度実験ではなく、先にVRAM/速度の現実的な範囲を得るための測定。Macでは軽量検証のみ、実Torch/CUDA・到達T・保持改善は未確認。台帳§133。以下の未実装記述は相談当時の履歴。

## 系列長延長とVRAM：T32の実測ピーク未回収（2026-12-09、相談）

ユーザーはseq lenを伸ばしたいがVRAMが厳しいかを質問。V10032GB×3の記録があり、各条件を別GPUへ配る現行方式では1条件のVRAMが自動的に96GBになるわけではない。T32の実測peakは未回収なのでT64/T128の収容を確定しない。現行ViTは時刻をbatch側へflattenして各画像内attentionを実行し、時間方向T²attentionではない。batch/精度/損失時刻を固定した概算では保存activationはおおむねB×Tに伴い増えるが、重み/optimizer等の固定分があり、総VRAMが必ず2倍/4倍という意味ではない。

Stage1のT32はjoined R1S1で64窓同時・64窓/update、T64の最小R1S1は128窓同時・128窓/update。R/Sを逐次forward/backwardへ変更すればT64でもencoder同時入力は64窓となり、旧T32 joinedと同数へ抑えられる。ただし同じVRAMを保証するものではなく、同じ更新数だと入力予算2倍になる点も比較でそろえる。直近Semantic共同微調整はすでにR/S逐次backwardでT32の主activationは32窓分なので、この軽減を二重に数えない。現runnerはT64未対応で、そのまま引数だけ変えて走るとは案内しない。

encoderも更新する場合はViTのactivation checkpointingで保存activationを再計算へ置き換える方法が候補。[PyTorch公式](https://docs.pytorch.org/docs/2.15/checkpoint.html)。単なるencoder microbatch forwardで全graphを残す方法は一時workspace軽減が主で、保存activation全体はあまり減らない。encoder固定・限定clipのzをno_gradで小分け抽出するLSTM能力対照ならencoderのbackward保存を除けるため、T128等の長系列を検討しやすい。ただしLSTMのBPTT保存量/cuDNN reserveも系列長とともに増え、可否は実測する。

次候補は、同じ精度・損失・実学習対象でT32→64→128の数更新smokeを行い、forwardだけでなくbackwardとAdamW初回state確保まで含むpeak allocated/reservedと時間を測ること。`training.engine`はGPUピークの`gpu_memory_mb`を既に記録するが、今回その値は未受領。jointFT workerには同様のpeak記録を追加する必要がある。これは計画・未実装/未起動であり、Macでは測定しない。

## 空きGPUで次に比較する候補：同じ5秒入力で勾配接続だけを変える（2026-12-09、相談・未採用）

ユーザーはGPUが空いており次の作業を検討したいと発言。現在の主比較§132は保持学習に優位性がなく、既存自然ROI時間別結果も未回収なので、次は観測と能力対照を並行する案とする。以下は未実装の仮条件で、実行コマンドや実行済みrunを意味しない。

| 割当例 | 仮条件ID・条件名（元重みは共通`E1_b12_skip_seq32` E1 Encoder＋LSTM〈h蒸留〉・12層後スキップ） | 調べること |
| --- | --- | --- |
| CPU | 保存済みROI・train CE/勾配/αの回収 | 自然の車保持の実際と、学習の進み方 |
| GPU0 | 元checkpoint/headの同精度評価 | 旧AMP全valとの精度経路差を除いて、共同微調整の前後差を測る |
| GPU1 | `E1_mem5_full` LSTMのみ・5秒入力・全区間勾配接続 | 遅延後の誤差を初期観測まで返せば、少数clipで保持を学べるか |
| GPU2 | `E1_mem5_d32` LSTMのみ・同じ5秒入力・32窓detach | 同じ状態値/入力/教師で、長い勾配接続の寄与を調べる |

2学習条件はencoder・既存h-head・残差αを固定し、native nn.LSTMとoutput_projectionだけ更新する。同じ元重み、train clip、入力順、末尾の固定読出し区間のCE、LR/optimizer/update数を使う。両条件とも状態値は全入力にわたり持ち越し、違いは途中detachの有無だけ。低活動5秒の前に認識可能なprefixを置き、prefixを含む全区間へBPTTを接続する条件と、同じ区間の32窓detachを比べる。1秒試験は実装・gradient一致・VRAM校正のsmokeに留める。長い入力と短い入力の比較を主にすると入力数も変わるため、この対照では入力自体は同じにする。

RVTの混合学習でも状態値の持ち越しと勾配切断は区別され、短い系列での学習が成立している。[原論文補足§2.1](https://arxiv.org/html/2212.05598v2)。したがって長BPTTだけを必須条件と前提化せず、対照で確かめる。

少数clipは共通train3内から選び、prefixで元headが対象を認識できることを確認する。学習にも車保持/車なし/退出例を混ぜ、車を常に出す解を防ぐ。未使用train clipと、同じ後半入力で正しいprefix/resetの対照を確認する。全面CEを使う場合も全体lossだけで成功とせず、保持区間のcar recall/車→道路と、退出/非car上car FPを主要な診断指標にする。必要なら車・非車queryの均衡を取る別診断課題を設計できるが、その場合は汎用Semantic性能の比較と区別する。少数trainclipのfit、未使用trainclipの保持/更新、公開valの一般化を分け、既知val失敗ROIを学習・条件選択へ戻さない。

入力のzを限定clipだけ事前抽出し、encoder逆伝播と繰り返し計算を省く案。全trainの巨大cacheを新規作成することは前提にしない。共通予算の案は同じ1,000更新上限で100/300/1,000更新に両条件のfitを確認すること。実VRAM・時間・適したtrain停止区間の存在は事前確認が必要で、所要時間は未推定。完全接続だけ成功すれば長いcredit経路がこの試験で有効、両方成功ならこの課題では短TBPTTでも保持獲得可能、両方失敗なら固定encoder/headの可読性・最適化・更新則も未分離で、LSTM一般を否定しない。いずれも自然val改善とは別の能力対照。現時点で採用・新規実装・GPU実行はしていない。

## LSTMの長期記憶を否定する範囲と、能力対照の候補（2026-12-09、相談・未採用）

ユーザーは§132を受け「LSTMの長期記憶が完全否定されそう」と懸念した。現在確認できたのは、このRGB蒸留済み表現・最終skip読出し・T32/CE追加1,000更新で、保持学習がreset学習を上回らず、既存UCity診断の再帰出力も失敗時間に車支持を維持できないこと。LSTM構造の保持容量、現在の学習で獲得した状態更新、下流headからの意味読み出しを一つの結論にまとめない。一方で失敗を都合よく「評価が悪いだけ」として退けず、現行構成の長時間保持は未達として記録する。

コードではStreamの状態値は系列内で持ち越す一方、`train_m3ed_semantic_joint.py` と `joint_training.branch_backward` はclip境界でdetachし、最大32窓内の誤差を返す。40ms窓なら約1.28秒で、10–20秒後の誤りから最初の観測・書込みへ直接の勾配は届かない。ただし短TBPTTでも共有重みで長保持を学べる可能性はあり、この点だけを失敗原因と断定しない。RVTはGen1で21×50msの系列を使い、§5では無イベント中にも部分的検出を維持する一方で記憶が減衰することを認める。[RVT原論文§4.1・§5](https://arxiv.org/html/2212.05598v2)。従ってRVTの検出性能を数十秒の無劣化保持の保証とは扱わない。

次の優先は既に保存した自然ROI時間別結果・train CEの回収。追加学習をする場合の小さい能力対照として、encoderと既存h-headを固定しLSTMだけを更新し、最初に認識できた対象が1秒/5秒後に低活動となる短いtrain内clipに意図的にfitできるかを調べる案がある。LSTMの書込みから遅延後の読出しまで勾配を接続し、encoder逆伝播を省いて計算負担を抑える。ただし固定head自体の制約と長BPTTのVRAM増加を残すため、20秒の実行可能性や成功は未保証。

車ありclipだけの端点教師では車/場所priorの暗記で解けるため、車なし・退出・同じ後半入力に対する正しいprefix/resetの対照を含める。人工zero/repeatや異なるprefixの介入を使うなら、機構の能力対照として自然性能の評価と分離する。少数trainclipへのfit→未使用trainclipの保持/更新→公開valの順で確認し、既知val失敗ROIを学習や条件選択へ戻さない。fitできれば自然分布へ一般化できるか、fitできなければ最適化・観測可能性・固定読出し・更新則のどこが制約かを絞る。いずれもLSTM一般の可否の証明にはしない。今後の研究は、過去に観測した対象を自然低活動中も維持し、退出時には更新できる条件を明らかにすることに置く。この能力対照は相談時の提案で、採用・実装・起動していない。

## Semantic共同微調整の数値：保持学習の優位性なし（2026-12-09受領）

[台帳§132](experiment_results.md#132-semantic共同微調整の数値保持学習はreset学習を上回らず2026-12-09)、[全30値と独立丸め](evaluation_records/20261209_semantic_joint_semantic_received.json)。M3ED公開val2、seed0、FP32学習・同じ評価経路のkeep/reset2モデル。keep学習連続37.654/Q1 26.450%、同head毎窓reset37.552/26.365%、reset学習毎窓reset38.209/27.250%。報告された同head履歴差+0.101/+0.084pt、主比較−0.555/−0.801ptで、この設定を保持学習の改善策として採用する根拠は得られなかった。Q2/Q3は主比較+0.009/+0.052ptで、他の4群は負。統計的な有意差や同等性は単seedの表示値だけから主張しない。

同じ毎窓reset推論でのkeep学習−reset学習も、表示値差で全体−0.657/Q1−0.885pt、全6群が負。これは推論時の履歴有無だけで主比較の差を説明できないことを示すが、keep学習モデルのreset推論には状態分布のずれがあり、encoderの空間能力劣化や内部記憶消失への原因確定はできない。旧T32凍結全体38.641/Q1 27.999%はbackbone AMP評価、今回全valはFP32backboneなので学習前後の対照にはしない。次は追加学習より、既存自然ROIの時間別車recall/車→道路/recovery FPとtrain CE・勾配・αを確認する。自然区間の旧レビューは今回と同じFP32 backbone方式で比較しやすいが、対象時刻/GT/支持・headは別途照合する。

2026-12-09追記：FP32共同微調整の親最終正常終了ログを受領。`outputs/semantic_joint_20261209_fp32/summary.json` まで両smoke/full/evaluationと比較照合が完了したログで、cuDNN修正後の実GPU学習・評価が終了した段階に進んだ。台帳§131。数値/実予算raw JSONは未受領なので、Semantic CE共同更新で精度・保持が改善したとはまだ判定しない。次はkeep学習連続／同head毎窓reset／reset学習毎窓resetの全体・Q1〜Q5、自然ROI時間別認識と偽残存を回収する。完了学習の再起動は不要。以下の失敗・未起動の記述はそれぞれ当時の履歴。

2026-12-09追記：共同微調整は初回SHA修正後にsmokeへ到達したが、子workerのcuDNN LSTM backward例外を受領。本学習/評価は未到達。原因の全体eval設定を修正し、併せて記録済みV100構成に合わせ既定FP32、実nn.LSTMだけdropout0のtrain mode（encoder/head eval・全3group勾配有効）へ修正した。再実行は旧planを上書きせず `bash tools/run_semantic_joint.sh --follow --gpus 0,1,2 --precision fp32 --tag 20261209_fp32`。集計先は `outputs/semantic_joint_20261209_fp32/summary.json`。学習予算と主評価は同じ。台帳§130と[現在の実行手順](semantic_joint_finetuning.md)を参照。以下のBF16既定・全体eval/未起動は実装当時の記録。

## Semantic CEの共同微調整を実装：履歴保持／毎窓resetを等予算比較（2026-12-09）

[条件・一括実行・解釈](semantic_joint_finetuning.md)。既存T32 `E1_b12_skip_seq32` の同じcheckpointとh用linear headから、encoder＋LSTM＋headをSemantic CEだけで共同更新する。共通train3限定、公開val2評価、seed0、Random1＋Stream1の各32窓＝64窓/update。`E1_b12_skip_semft_keep` E1 Encoder＋LSTM（h蒸留）・12層後スキップ・Semantic共同微調整（履歴保持）はStream連続carry/clip境界detach、`E1_b12_skip_semft_reset` 同毎窓リセットは各窓None。未ラベル入力もforwardする。同一初期値・入力tensor・ラベル・scheduleのhashと、成功更新＝試行＝予定更新／実入力64×更新数を照合する。RGB・mask・Crossは加えず、今回は再帰表現へタスク誤差を返す効果に絞る。

サーバー同期後 `bash tools/run_semantic_joint.sh --follow --gpus 0,1,2` で数値テスト→両smoke各3更新→初期値へ戻して本学習各1,000更新→全体/Q1〜Q5・全nativeval・既知自然区間/ROI・偽残存指標→比較集計を回す。固定最終重みを評価し、val-best選択はしない。保持学習のcontinuous／同一head毎窓reset、reset学習の毎窓resetを主比較とし、自然区間は開始時1回resetも加える。空きGPU最大2枚並列、ライブログ・実測工程ETA/JSTを表示。出力 `outputs/semantic_joint_20261209/summary.json`。成功済みhash照合再利用、失敗partial保全、新attemptは共通初期値から再実行。元の汎用凍結probeとは別のタスク適応で、保持側絶対精度・reset学習との差・退出後更新を合わせて判定する。Macでは軽量検証だけで、新しい学習・実GPU評価は未起動。

## 同じh用headの枝分解結果：失敗中は再帰枝も道路支持（2026-12-09受領）

[解析・画像](sequence_branch_analysis_20261209.md)、[台帳§127](experiment_results.md#127-同じh用headのz再帰枝αu診断低活動の失敗中は再帰枝も道路支持2026-12-09受領)、[全受領値と監査](evaluation_records/20261209_sequence_branch_attribution_received.json)に保存。seed0、M3ED共通train3で学習したE1 Encoder＋LSTM（h蒸留）・12層後1個スキップT16/T32の既存重みとh headを、公開val2の既知2区間へ再利用した。新規学習0。完了印・8成果物hash・2,517入力時計を照合し、元retention実h予測との差は全8系列0、低精度補正込み数値再構成も一致した。

UCityのposthoc固定ROI内参照car画素では、T32の車−道路logit平均が1–5秒はz−0.961/αu+3.326、5–10秒は−11.665/−1.214、10–20秒は−11.470/−1.393、20–30秒は−4.251/+0.958。再帰枝は序盤に正しく補うが、失敗時間にはそれ自体が道路支持へ変わる。T16も同傾向。5–20秒のαu+bias平均も負なので、正しい車表現がzに押し負けるだけという解釈や、z抑制だけで解決する見込みは支持されない。ただし領域平均・2クラス間marginの診断であり、gateモデルの精度実験ではない。Rittenhouseは再帰枝が車支持で、全場面へ一般化しない。

uは現在入力と過去を含む出力射影後の特徴。内部cの情報消失、書込み・更新・出力ゲート・headのどこが原因かは確定しない。次候補は、再帰枝が低活動中にもタスクへ有用な表現を出す学習と保持/更新/読出しの介入。Semantic CEによる同構造・等予算の履歴保持/reset共同微調整はその検証候補として残し、保持側絶対精度と退出後更新を確認する。現時点で改善保証・新しい学習の実装/起動はない。以下の「サーバー実行待ち」は実装当時の記録で、今回の結果で更新された。

## 同じh用headのz／αu寄与診断を実装（2026-12-09、サーバー実行待ち）

`E1_b12_skip_seq16`／`E1_b12_skip_seq32`、共通E1 Encoder＋LSTM（h蒸留）・12層後スキップを固定し、完了済みretentionレビューの2区間・全native入力・head/checkpoint receiptを再利用する。車−道路logitの現在z、再帰枝αu、bias、FP32基準、特徴FP16丸め補正、head AMP補正、実h評価を同じh用linear headで分ける。uはPatchwiseLSTM出力射影後で、現在入力と過去の両方を含み、蒸留用projectorや内部cell cではない。keep／開始1回resetと4領域をsigned graph・動画・CSV・支持画素加重JSON・native token float32 archiveで確認する。全11クラスの数値再構成を検証し、丸め差を記憶寄与へ混ぜない。元h予測との差は別報告でbitwise一致を無条件に主張しない。サーバー同期後 `bash tools/run_sequence_branch_attribution.sh --follow --gpus 0,1,2`、最大2 GPU、学習0。出力 `outputs/sequence_branch_attribution_20261209/index.html`。手順・式・精度・未計測工程は [診断手順](sequence_branch_attribution.md)。Macは軽量検証と合成UI確認のみ、16件のCPU数値/媒体テストをサーバー起動時に実行し、その後GPUへ進む。実データの新数値・新動画は未生成。

## 改善の見込みと次の診断の優先度（2026-12-09、提案）

自然低活動の受領解析を踏まえ、Semantic CEをencoder＋LSTMへ返す共同微調整は「下流誤差が時系列表現を更新しない点」の検証候補とするが、長時間の保持改善は保証しない。現在zへ依存する解を強めるだけでも平均精度は上がり得る。旧Detection FT悪化もあり、改善幅・成功確率は未推定。新しい学習は実装・起動していない。

追加学習前の小さい診断候補として、同じh用linear headで車対道路logitを、最終skipの現在特徴zの寄与と再帰枝αuの寄与（biasは別）へ分け、低活動開始から観察する。z専用headとh専用headの差ではない。最終skip `r=z+αu` と1×1 affine分類＋bilinear補間の構造に基づく提案で、現在のFP16特徴丸め・head AMPによる再構成誤差を検証する必要がある。uはprojector後の再帰出力で内部cell cではなく、枝のスコア変化から内部情報消失までは断定しない。既存HDF5はクラス予測のみなので、そのままでは計算できずサーバーで追加推論が必要。必要なら開始時u固定＋現在z／現在u＋開始時z固定を同じheadで比較するが、これは変化の寄与を調べる診断であり実用の保持方策ではない。新規学習0、まだ未実装・未実行。

共同微調整を行う場合は既述の同構造・同予算の履歴あり／毎窓reset学習を対とし、元の凍結probeは参照値として別扱いにする。成功は保持側の絶対的な車認識が改善すること、z・reset対照へ利益があること、活動回復・対象退出後の更新を妨げないことで判定し、reset側の悪化だけで履歴差が広がっても採用根拠にしない。

## 自然低活動レビューを受領：前方車の出力保持はT32でも崩れる（2026-12-09）

[台帳§126](experiment_results.md#126-t16t32自然低活動レビュー前方車の出力保持が崩れる2026-12-09受領)、[解析と画像](sequence_retention_analysis_20261209.md)、[全受領値](evaluation_records/20261209_sequence_retention_received.json)へ記録。M3ED・E1 Encoder＋LSTM（h蒸留）・12層後1個スキップT16/T32、seed0、既存head再推論。2run完了・8成果物hash・2,517入力のnative時計と開始時1回resetを照合した。UCityはh車IoUが開始0–1秒約80%から5–10秒約14%へ低下。T32では同区間の車GTの53.010%が道路になる。動画を見て選んだ車体内部の固定60×60 ROIでは5–40秒の全315万画素が疑似GT carだが、5–10秒h車recallはT16 0.834/T32 1.489%、道路誤分類99.166/98.511%。ROIのkeep/reset画素差も0.88/0.72秒以降消えた。ただし内部h/cの情報消失を測った結果ではない。全車区間IoUのT32改善はhだけでなくzにもあり、長さ変更で保持課題は解消しない。実学習予算は両者とも成功10,000・試行10,001・skip1・入力640,064と一致。内部保持・現在入力との混合・head読み出しの原因は未分離で、RGB蒸留やLSTM一般を否定しない。次候補は状態／読み出しへの介入、または下記のSemantic誤差を共同更新へ返す同予算対照。新しい学習は実装・起動していない。

## RVTとの差：教師の目的・読み出し・現在入力の混合（2026-12-09、調査と提案）

ユーザーは「現在モデルはイベント輪郭から内部を空間的に補完してSemanticを実現しており、RVTの停止前方車両の検出と何が違うか、RGB蒸留で記憶の学習は難しいのか」と相談。輪郭補完が主因という見方は未検証の仮説。既存のz/hとreset結果は履歴依存を示すが、同一対象の長期保持や、内部cellに意味情報が残っているかは確定しない。新しい精度結果の受領・学習起動はない。

一次資料を照合した違い：

- 現行Stage 1はencoder＋LSTMを共同更新し、projector経由のhを現在RGB DINO patch tokenへ合わせる。Semanticはその後backboneを凍結し、stride16特徴への1×1線形分類＋補間を学ぶ。車→道路などのSemantic CEはencoder/LSTMへ返らない。根拠は `event_state/training/engine.py`、`tools/cache_m3ed_semantic_features.py`、`tools/train_m3ed_semantic.py`、`event_state/segmentation/head.py`。
- RVTは検出損失からbackbone・LSTM・FPN/headを共同学習し、1/4・1/8・1/16・1/32の階層のうち段2〜4のhを検出へ使う。標準LSTMは位置別1×1相当で、3×3 ConvLSTMそのものが成功理由ではない。現行ViTの3/6/9/12層への4段挿入は同じstride16格子で、RVTの解像度階層と異なる。[原論文§3–4](https://arxiv.org/html/2212.05598v2)、[公式設定](https://github.com/uzh-rpg/RVT/blob/master/config/model/maxvit_yolox/default.yaml)。
- RVTのRandom/Stream混合とStreamのdetach持越しは現projectも備える。Gen1本学習のBPTTは21×50ms=1.05秒、1Mpxは5×50ms=0.25秒。RVTの成功を単に長時間BPTTで説明しない。§5はイベントがない間の検出保持と、その後の記憶減衰も認める。bbox検出と車内部を含むSemantic全画素評価も別課題。[原論文§4.1・5・補足§2.1](https://arxiv.org/html/2212.05598v2)。
- RVT補足§4.1のGen1 valはLSTM skipなし47.6／あり46.0 mAP。著者は現在入力の強制加算が観測と記憶の混合を妨げると仮説を述べる。現行の最終skipは `r=z+αu`（uはLSTM出力の学習可能射影）で、空間特徴の破壊を防いだ一方、低活動時にもzへ頼る解は可能。ただし学習可能α付きの本projectとRVTの残差実験は同一ではなく、skipを外せば解決とは言わない。直接置換で既に悪化した結果も保つ。[補足§4.1](https://arxiv.org/html/2212.05598v2#Sx4.SS1)。

RGB蒸留で記憶が原理的に学べないとは判断しない。過去イベントで観測できた対象を現在RGB教師へ合わせる誤差は、記憶を学ぶ教師になり得る。一方、必要な過去を一度も観測していない場合や、現在・過去イベントから決まらないRGB情報は共同学習でも復元保証がない。全tokenのprojector後cosine約0.98は局所的な車の保持の証拠ではない。DepthAnyEvent-RはRGB由来の深度proxyを出力空間で蒸留し、複数scaleのConvLSTMと深度decoderを使う実例で、現在の汎用DINO特徴蒸留＋凍結probeとは目的が異なる。長い停止車の保持まで実証した資料としては扱わない。[DepthAnyEvent原論文§4–5](https://arxiv.org/html/2509.15224v1)。

次の提案は既存の自然低活動レビューを実行し、書込み・保持更新・読み出しを診断したうえで、共同蒸留済みの同じ現行重みからSemantic CEをencoder＋LSTM＋headへ返す小規模な時系列微調整を比較すること。新規の履歴保持学習と毎窓reset学習を同じ構造・head初期値・入力・更新予算でそろえ、元の凍結head結果は参照値とする。RGB特徴整合を残す場合は両条件へ同じ教師・同じ重みで適用する。ラベルなし入力も状態更新し、Semantic train3だけで学習、公開val2で評価する。保持学習はkeep/reset両推論を同じheadで確認し、reset学習の通常評価はreset推論とする（訓練にない連続状態の外挿を主比較にしない）。全体・Q1〜Q5と自然区間の車絶対精度・車→道路・退出後の偽残存を測る。

これはタスクへの適応で記憶が有用になるかの診断であり、汎用凍結表現の改善とは別に記録する。旧splitのDSEC Detection fine-tuneは台帳§3で改善しなかったため、初のend-to-end実験とも成功保証とも説明しない。現行M3ED Semanticの共同微調整はcache型head学習へ引数を足すだけでは実行できず、新規実装が必要。新mask/Cross探索・seq64/128 sweep・skip除去・全encoder凍結は次実験の前提にしない。構造変更は、低証拠時に状態が壊れるなら観測依存の保持/更新、状態が残るのに出力が壊れるなら読出し混合、位置ずれが主なら対応付け/warpを候補とする。これらは提案で、採用確定・新規実装・学習起動はしていない。

## 自然低活動のT16/T32レビューを実装（2026-12-09、GPU実行待ち）

学習済み `E1_b12_skip_seq16`／`E1_b12_skip_seq32`、全行E1 Encoder＋LSTM（h蒸留）・12層後1個スキップのz/h headを再利用する。UCity50.64秒／Rittenhouse30.04秒の保存済みQ1区間＋前後5秒で、z/h保持/開始時1回resetを3×3動画とCSV・1秒confusion集計・無損失予測HDF5へ記録する。表示外・unlabeledも収録先頭から更新し、resetは最初のQ1入力直前の一度だけ。2系列GPU並列・新規学習0。`bash tools/run_sequence_retention_review.sh --follow --gpus 0,1,2`。[操作・出力・解釈](sequence_retention_review.md)。Macは軽量・合成UIの実ブラウザ確認のみで、新動画・自然区間の数値はまだ生成していない。画素クラス/固定ROIは同一物体の追跡正解ではなく、潜在表現に意味情報が残るかの確定には別probeが必要。

## 系列長3条件の数値を受領：h特有の改善は小さい（2026-12-09）

[台帳§125](experiment_results.md#125-m3ed系列長勾配範囲3条件の全体活動5群zh履歴結果2026-12-09)、[全90値と独立丸め](evaluation_records/20261209_sequence_length_semantic_received.json)に保存。M3ED・E1 Encoder＋LSTM（h蒸留）・12層後1個スキップ、seed0、同じ元重みから追加1万更新。同じ32窓で勾配16→32窓のh差は全体+0.046／Q1+0.061pt、z差も+0.046／+0.040pt。履歴保持−resetの差の増加は+0.009／+0.019ptにとどまり、全体h−zは0.312→0.311pt、Q1は全条件h<z。T16→T32 fullでもh全体+0.078ptに対しz+0.081pt。今回の範囲で勾配範囲の延長を主要な改善策として支持する効果は小さく、単seedなので統計的な同等性までは主張しない。

次の提案は長さ64/128の大規模sweepを先行させず、T16/T32 fullで同じ自然低活動の同一物体をz/h保持/開始時1回reset・経過時間別に診断して保持・更新・読み出しを絞ること。32窓は40ms窓なら約1.28秒で、既存重みからの短い継続学習という制約があり、長期BPTT一般を否定する結果ではない。自然onset/追跡の診断は未実装・未起動、今回新しいGPU処理はしていない。

## 系列長3条件の全工程終了ログを受領（2026-12-09）

M3EDの `E1_b12_skip_seq16`／`E1_b12_skip_seq32_d16`／`E1_b12_skip_seq32`、全行E1 Encoder＋LSTM（h蒸留）・12層後1個スキップについて、`Completed 6 sequence-length Semantic heads (2 reused)` と親pipelineの `Completed sequence-length study` を受領。smoke→追加Stage 1→z/h6件（対照h/z2件再利用）→同一h-headの毎窓reset→最終照合まで正常終了。seed0、Stage 1 train3／Semantic公開val2、集計は `outputs/stage2_sequence_length_semantic_20261208/summary.json`。[台帳§124](experiment_results.md#124-m3ed系列長勾配範囲3条件の全工程終了ログ2026-12-09)。数値未受領のため、長い勾配範囲の効果は未判定。次は全体・Q1〜Q5のz/h/resetと、同じ32窓の2条件差を回収する。自然低活動開始時1回reset・物体追跡は実施範囲外。

## 16/32窓と勾配範囲の比較を実装（2026-12-08）

`E1_b12_skip_seq16` E1 Encoder＋LSTM（h蒸留）・12層後1個スキップ・16窓対照、`E1_b12_skip_seq32_d16` 同32窓・16窓ごとdetach、`E1_b12_skip_seq32` 同32窓・途中detachなしを実装。M3ED、各64窓/update、同じ元99,999更新重みから各追加10,000更新、encoder＋LSTM共同RGB蒸留、mask/Crossなし。旧mem_baseのStage 1と下流は照合後に参照元付きで再利用する。サーバー同期後 `bash tools/run_sequence_length.sh --follow --gpus 0,1,2` でsmoke→Stage 1追加学習→z/h Semantic→h毎窓resetまで実行する。[条件・予算・再利用・進捗・範囲](sequence_length_study.md)。実GPU・新精度は未測定、学習未起動。現在の条件と実行手順は上記の専用ドキュメントを正本とする。

## 次候補：共同RGB蒸留の勾配範囲を16窓から32窓へ（2026-12-08、提案・未実装）

ユーザーは今回のmask・損失の工夫を難しいと評価し、sequence lengthの延長を相談した。現在設定で精度向上を確認できなかったことを踏まえ、mask/Crossの探索はいったん優先度を下げる。これはmaskや関係損失一般を否定する結論ではない。前節までのclean教師整合の追加診断は補助候補として残すが、新しい長さ比較の開始条件にはしない。

コードを再確認したところ、M3EDの現在のclipは16窓で、`engine.py::_stream_forward` はclip終端でh/cをdetachして値だけを次のStream clipへ継承する。長さの変更は単に観測履歴を増やす操作ではなく、過去の書き込みへ誤差を返せる範囲を変える操作になる。`_forward_student` の `detach_state_every` を使えば、同じ32窓内で16窓ごとの勾配切断と32窓の接続を比較できる。勾配蓄積を増やしても、detach済みの時間方向の接続は復活しない。

最初の候補はM3ED・`E1_b12_skip` E1 Encoder＋LSTM（h蒸留）・12層後1個スキップの構造を固定した以下の3条件。IDは説明用の仮称であり、実行可能な新条件としては未実装。

| 仮条件ID・名称（全行E1 Encoder＋LSTM、h蒸留、12層後1個スキップ） | seq len | Random＋Stream | 途中の状態detach | 入力窓/update |
| --- | ---: | ---: | --- | ---: |
| L16 通常対照 | 16 | 2＋2 | なし（clip境界で切断） | 64 |
| L32_D16 長いclip・勾配16窓 | 32 | 1＋1 | 16窓ごと | 64 |
| L32 長いclip・勾配32窓 | 32 | 1＋1 | なし（clip境界で切断） | 64 |

全条件でencoderとLSTMを共同更新し、各時刻の現在RGB教師・基本h蒸留・maskなし・Crossなし・seed0・共通train3/公開val2・同じLR/schedulerを維持する。同じ元99,999更新checkpointからmodel-only初期化し、optimizer/schedulerを新規にして各追加10,000更新、gradient accumulation1の案。既存 `E1_b12_skip_mem_base` はこのT16対照に当たり、元重みSHA・設定・実更新数・下流手順を照合できれば再利用できるため、新規Stage 1は2条件。mem_baseの完了重みからT32だけさらに続ける比較にはしない。

T16対T32は入力窓数をそろえても独立clip数・同時Stream数・時間相関・sampling順序が変わり、勾配範囲だけの因果効果とは呼ばない。T32の2条件は同じ入力系列を使うよう揃え、16窓境界を越える勾配の効果をより直接に調べる。encoderはB×Tへflattenして処理するが、同じ入力窓数から同じVRAMや速度を保証しない。detach版も各chunkのloss用graphをbackwardまで保持するため、detachだけでVRAMが半減するとは説明しない。smokeでピークVRAM・窓/s・有限loss/grad・状態値とdetach位置を確認し、実測から所要時間を見積もる。

40ms窓が続く系列ならT16約0.64秒、T32約1.28秒であり、他系列はtimestampで測る。数秒〜数十秒の信号待ち全体を直接勾配で学ぶ長さにはまだ達していない。まず32窓で方向を見て、必要なら64以上と省メモリ化を検討する。T64は現行joinedの最小Random1＋Stream1でも128窓/updateとなり、T16/32と同じ更新数では入力予算が倍になる。64を含める場合は対照も含めて予算を設計し直す。

評価は全体・Q1〜Q5のz/h、同じh-headの保持／毎窓resetを継続し、自然低活動の開始時1回resetと同一物体の経過時間別精度を追加候補にする。保持側hの絶対精度が改善し、zより有用になることを主眼とし、reset側の悪化による差の拡大を成功としない。退出後の偽残存も確認する。

[The Role of Recurrent Memory in Event-Based Vision §3.1](https://arxiv.org/html/2611.37880v1#S3.SS1) は状態の持越しと長い勾配範囲を分け、Gen1 60秒／1Mpx30秒で学習する参考例。ただし凍結した空間部・decoder、線形再帰、教師ありDetection、H100×4の設定であり、今回の共同RGB蒸留や長さだけの効果を実証する資料ではない。同規模再現やencoder凍結を今回の前提にしない。

既存launcherとwarm-start検証は8/16窓・既定branch batchを固定／照合している。長さ・batch・途中detachの意図した差だけを許し、他のprovenanceを維持する対応実装が必要で、既存shの引数変更だけで実行できるとは案内しない。新規実装・GPU学習・推論は今回行っていない。

## Stage 1診断値の受領と次の切り分け（2026-12-08）

[台帳§123](experiment_results.md#123-m3ed-mask--crossのstage-1-loss教師cosine勾配比実mask率2026-12-08)、[全受領値と集計範囲](evaluation_records/20261208_memory_ablation_training_diagnostics_received.json)に保存。maskのclip適用50.2994%・全clip空間選択12.509%・適用clip内換算24.87%・全時空間3.12724%は設定に整合し、未適用の強い兆候はない。prefix適格88.2945%は広い候補集合だが、同一物体の観測済み条件を証明しない。Cross係数込みの射影特徴勾配norm比はsmoke中央値7.33〜7.61%、p95 8.20〜9.01%で非ゼロ。full後半・パラメータ空間・勾配方向は未計測で、係数不足や支配性を断定しない。

maskのfull基本lossは通常比約4.17%高いが、mask有無で入力の難度が異なるためclean入力への一般化低下とは単独で解釈しない。cosine1＋正規化二乗L2和MSE1は概ね `Lbase=3(1−cos)` であり、cosとlossはほぼ同じ統計。全token・蒸留用projector込みのcos≈0.98と下流hのlinear可読性／低活動物体の保持は別に検証する。

追加学習の前の次候補は、共通train内の同じ短い固定clipと同じ履歴条件で全4モデルをmask無効にして教師整合を比較すること。必要なら同じmaskを入れた対評価とprefix／欠測領域／その他を分解し、入力課題の難化とcleanの教師整合変化を区別する。その後、通常vs maskの自然低活動をz/h保持/同一h-headの開始時1回resetで比較する。これらは診断の提案で、GPU実行・追加学習は今回行っていない。

## 観測後mask × Crossの受領結果（2026-12-08）

全4条件の全体・Q1〜Q5・z/h・同一h-head毎窓reset差を受領した。[台帳§122](experiment_results.md#122-m3ed観測後mask--crossの全体活動5群zh履歴結果2026-12-08)、[全受領値](evaluation_records/20261208_memory_ablation_semantic_received.json)。M3ED・同一既存重みから追加10,000更新・seed0の比較。通常h全体38.563/Q1 27.879%、mask38.106/27.215%、Cross38.575/27.910%、両方38.104/27.219%。maskは全体−0.457/Q1−0.664pt、両方は−0.459/−0.660pt。Crossの+0.012/+0.031ptは単一seedの小差で、有効性を主張できない。

maskのQ1履歴差0.878→1.125ptは、保持27.879→27.215%、reset27.001→26.090%と両方が悪化し、reset側の低下が大きかった結果。これを記憶能力の改善と呼ばない。全条件Q1でhはz未満、Q4/Q5では履歴差が負。maskはz全体−0.216/Q1−0.713ptも伴うため、劣化を読み出しだけへ限定しない。今の設定でmask/Crossの採用を支持する絶対精度改善は未確認であり、TESPEC型tubeや他係数・構造一般の否定へ広げない。

次の候補はStage 1の基本損失・教師cosine・項別勾配と実mask率の照合、その後に通常／maskだけで自然低活動の同一物体のz・h保持・開始時1回resetを比べること。条件を追加する前に表現・読み出し・状態更新のどこで低下したかを絞る。追加学習・動画生成は今回実施していない。

## 観測後mask × Crossの4条件を実装（2026-12-07）

ユーザー依頼により、下記の4条件比較を実装した。既定はM3EDで同じ既存E1_b12_skipの99,999更新重みから追加10,000更新、smoke99・z/h Semantic・同一h-head毎窓resetまで一括実行する。基本のcosine＋正規化MSEの重みを保ち、mask領域だけの追加重みは導入しない。局所maskはprefixでイベントがあったpatchだけを候補とし、suffix4窓を隠して回復1窓を残す。元の教師・入力batch・loss maskは変更しない。サーバー同期後 `bash tools/run_memory_ablation.sh --follow --gpus 0,1,2`。詳細な条件、完了印、保全と再実行、残り時間の範囲は [実行手順](memory_ablation.md)。Macで実GPU学習は実施していない。既存のIntra/Cross全4損失比較とは別出力であり、その完了状況は引き続き未確認。

## maskと関係損失を分ける予備比較（2026-12-07、提案・未実装）

ユーザーはmask条件・損失条件の学習も進めるべきか相談。記憶を必要とする入力課題と空間構造の蒸留を分けるため、計算予算を抑える案はM3ED・`E1_b12_skip` E1 Encoder＋LSTM（h蒸留）・12層後1個スキップで「観測後maskの有無×関係損失1種類の有無」の4条件。最初の関係損失はCrossを候補とするが、EventStateで最良と確認したわけではない。現在RGB教師への共同h蒸留・全領域の基本損失・その重みを全条件で維持し、mask条件だけに欠測領域の追加重みを入れない。追加重みは、その後の独立した比較にする。

| 条件ID・名称（全行E1 Encoder＋LSTM、h蒸留、12層後スキップ） | 観測後の局所mask | Cross関係損失 |
| --- | --- | --- |
| P0 通常対照 | なし | なし |
| P1 maskのみ | あり | なし |
| P2 関係損失のみ | なし | あり |
| P3 mask＋関係損失 | あり | あり |

同じ開始checkpoint・optimizer初期化方針・追加更新数・入力窓数・抽出方針・教師・splitをそろえ、通常対照にも同じ追加学習を行う。既存の完了モデルを追加更新0の対照として置かない。全体・Q1〜Q5とz/h専用headを比較し、自然低活動の同一h-headによる履歴保持／開始時1回resetも評価する。人工maskだけの精度差やreset側の悪化だけでは記憶の成功としない。

既存の関係損失4条件（基本／Intra／Cross／両方）を優先する案も残す。その4条件をM3EDで先行し、選んだ1種類と基本条件へmaskを足すと計6条件で2×2の部分行列も得られる。Intra/Cross比較の実装はあるがサーバー起動・完了結果は未確認、局所mask・観測後mask・joined対応は未実装。全4損失×mask有無をいきなり両datasetへ広げるとStage 1が16条件になるため、最初の予備比較とは区別する。上記は候補の整理で、条件採用・新規実装・追加学習の起動は今回実施していない。

## 記憶を下流精度へ結び付ける次の候補（2026-12-07、提案・未実装）

ユーザーはz/h再評価を踏まえ、時系列層が実際の記憶を担い、その記憶によって下流精度を上げることを目標として再確認した。M3EDのz改善だけを記憶の成果として扱わず、自然な低活動で、以前見えた対象の認識を保持できることを示す。現在のRGB共同h蒸留とencoderの学習を維持し、長時間BPTT・encoder凍結・層数増加を最初の導入条件にはしない。

第一候補は、現行の短いclip（DSEC8／M3ED16窓）の中に、十分なイベント観測がある前半→短い局所欠測→活動回復を含む学生入力を作ること。最初は後半2〜4窓など短い範囲から試し、実時間はtimestampで確認する。観測前半と欠測後半の間にdetach/resetを入れず、encoderとLSTMを共同更新する。Streamのclip境界detachと状態値の持越しは維持する。短い範囲で保持更新則を学ぶ案であり、数十秒前の書き込みまで勾配を返す訓練と同等とは説明しない。

教師は各時刻の現在RGB特徴のまま、学生側だけを欠測させる。通常の非欠測clip・全領域の蒸留を残し、前半で実際に観測した証拠と後半の対応・可視性が期待できる欠測領域に追加の正の整合損失を与える。`L = L通常 + λ L観測後欠測` とし、各領域は有効な重み総和で平均してmask量によるスケール変動を抑える。教師RGBや過去の特徴を現在の正解へ固定せず、移動・退出後の更新も通常例から学習する。最初は短時間で動きの小さい例を用い、過去の活動が同一物体の観測を保証するわけではない点を残す。例選択や対応の正確さは実データで検査する。

TESPECのmask＋時間情報を含む教師という設計は参考になるが、この案は現在RGB教師を保つ別実験である。最初から同じ領域を隠したtubeだけでは、その領域を直接見る機会がなく空間的補完で解ける場合がある。観測してから情報を落とす課題と、同じsuffix入力に対する状態介入評価を組み合わせる。[TESPEC原論文§3](https://arxiv.org/html/2508.00913v1)

計算予算を絞る最初の候補は、M3EDの `E1_b12_skip` E1 Encoder＋LSTM（h蒸留）・12層後1個スキップを、同じ学習済み重み・初期optimizer条件から同じ追加更新数と入力窓数だけ続ける3条件。構造・clip長・教師・split・下流head条件を固定する。追加更新数やmask率は未決定で、サーバー起動を承認・実施したものではない。

| 条件 | 学習例・損失 | 学習時の状態 |
| --- | --- | --- |
| A 通常対照 | 従来の共同h蒸留を継続 | 継承 |
| B 観測後欠測 | 通常例＋観測後の局所欠測課題 | 継承 |
| C 履歴なし対照 | Bと同じ入力・教師・損失 | 毎窓reset |

B−Aは新しい訓練課題の効果、B−Cは同じ時間モデルの追加パラメータ・現在入力変換を残した上での履歴利用の比較。厳密な訓練課題×resetの交互作用まで測るなら通常蒸留＋毎窓resetも加えた2×2にする。A/Bだけの予備比較は可能だが、時系列依存と他の訓練効果は分離しない。人工課題でBがCを上回るだけでは自然低活動での成果とは判断しない。

評価は全体・Q1〜Q5・z/h専用headの比較を維持し、それに加えて自然な低活動区間の同一物体について、同じh用headで履歴保持／低活動開始時1回resetを比較する。同じ開始後の入力で、最後に十分観測できてからの経過時間に対するIoU・車→道路誤分類・連続保持時間・活動回復時の更新・退出後の偽残存を測る。reset差だけを大きくするのではなく、保持側の自然低活動における絶対精度が通常対照Aとzを上回ることを重視する。Q1と同一物体の低活動区間は別軸として残す。[時間経過別の評価の参考](https://arxiv.org/html/2611.37880v1)

その訓練でも状態が劣化する場合の次候補は、局所活動・特徴信頼度を使ってLSTMのh/c両方を保持しやすくする更新経路と、現在z／memoryの読み出しを選ぶ経路を分けること。既存LSTMにもゲートはあるため、「ゲートがない」ことを原因とはしない。現在のαは全位置・時刻で共有される読み出し側のスカラーで、状態保持ゲートとは異なる。移動に伴う状態の位置ずれが主因なら、更新抑制だけでは足りず、対応付けやcontent-based読み出しが次の構造比較になる。

実装上、既存event_dropoutは全画面・時間窓単位の欠測で、joined Hybridではfactory/engineが拒否する。局所入力maskと対応する領域lossmask、joinedへの適用、prefix/suffixの境界検査が必要。単に既存フラグをオンにしてこの課題を実行できるとは案内しない。continuous/resetの損失差を直接最大化する目的は、reset側を悪化させて差を作る退化があるため、初段は現在教師への正の整合損失だけを使い、resetは診断にする。新規コード・学習・推論は今回実施していない。

## 現行splitのencoder-only z再評価を受領（2026-12-07）

4条件×DSEC・M3EDの8件は実装・実行・全数値の回収まで完了した。Stage 1追加学習は0。[手順](encoder_only_semantic.md)、[台帳§120](experiment_results.md#120-現行4モデルのencoder-only-z-semantic全体活動5群2026-12-07)、[全受領値](evaluation_records/20261207_encoder_only_semantic_received.json)。下記12/06の本数は計画時点の合計であり、既存4条件のz Semantic8件は現在の未完了数から差し引く。関係損失・maskの実行状況は今回のz評価の完了から推定しない。

M3EDでは全4条件のencoder-only zがE0/z比で全体+1.124〜+2.098、Q1+2.070〜+3.003pt。E1 PatchwiseはQ1でE0/z25.401%、E1/z28.404%、既存E1/h約29.109%で、h方式のE0比改善の多くを推論時のLSTMなしでも再現した。DSECのzは全体E0差−0.417〜+0.073ptで、この優位は共通していない。コード上E0/E1のサンプリング・最適化レシピは統一されているが、訓練時の追加容量・射影初期値・勾配経路・BPTTは変わる。これらの差や単seed・別headの選択を含む比較であり、「RGB教師の予測不能性を解決した」「記憶がencoderへ移った」と原因を断定しない。zには推論時の過去状態がなく、自然低活動の同一物体を保持した直接の証拠とも分ける。以降の比較でもz/hを併記する意義がある。

## 現行splitでのz再評価と未完了学習の本数（2026-12-06、計画の棚卸し）

ユーザーは旧実験の信頼性に留保を示し、旧§27・30を今回の結論の根拠にせず、新しい共通Stage 1の学習済みモデルについてzだけを使う下流headを学習し直し、記録する方針を示した。旧結果は履歴として残すが、現行比較の対照へ代用しない。以下の本数はseed 0、DSEC・M3ED、まずSemanticを揃える案。対象の追加やmask設定の採用は未確定であり、サーバー上の現在の完了数も直接確認していない。

最初のz再評価は、最終層後だけに時間処理を置く4条件（`E1` E1 Encoder＋LSTM（h蒸留、Patchwise）、`E1_convlstm` E1 Encoder＋LSTM（h蒸留、ConvLSTM）、`E2` E2 Encoder＋LSTM（z+h蒸留）、`E1_b12_skip` E1 Encoder＋LSTM（h蒸留、12層後スキップ））を対象とする案。既存Stage 1を再利用し、2データセット×4条件のz用Semanticが8評価ジョブ。現行E0／zと既存hのSemantic結果は重み・head・split・活動manifestを照合して比較表へ再記録する。途中LSTMの配置全体を対象に広げる場合は、通常のzとは異なるbareencoder読み出しの定義が必要で、この8件には含めない。

| 群・条件 | 新規Stage 1本学習 | z用Semantic | h用Semantic追加 | 状況 |
| --- | ---: | ---: | ---: | --- |
| 既存4条件のz再評価 | 0 | 8 | 0 | 12/07追記：一括z対応を実装し8件完了、全数値受領済み。上記§120参照 |
| `E1_b12_skip_rel_base/intra/cross/both`：基本／Intra／Cross／両方 | 8 | 8 | 8 | Stage 1＋h評価の実装済み。サーバー起動・完了・数値は未確認。z評価は追加対応が必要 |
| mask追加2条件：各窓独立mask／tube maskを各1設定 | 4 | 4 | 4 | 未実装。maskなし対照を上のrel_baseと共用する場合の見積もり |
| 合計 | 12 | 20 | 12 | zだけなら32ジョブ、h/z両方を揃えるなら44ジョブ |

maskの4本は、構造・seed・基本損失・教師・split・sampling・初期化・mask以外の処理をrelation基本対照と揃え、その対照2本を再利用できる場合に限る。maskの時間的な配置や比率・パッチサイズは未確定で、採用前に決める。独立maskとtube maskは同じmask量・空間単位で比較する。基準設定が変わって別のmaskなし対照が必要ならStage 1はさらに2本、z/h Semanticはそれぞれ2件増える。既にrelationが進行・完了している場合は照合済みの分を差し引く。Stage 1 smokeは新規12条件分の短い試行として別に数え、履歴リセットの採点は追加head学習ではない。

ここでの下流1ジョブは1データセット×1条件×1読み出しの評価単位。DSEC Semanticは1ジョブ内にdevelopment学習と公式train refitの2 fitがあり、Semantic8ジョブは12 fit、h/zを揃えたSemantic32ジョブは48 fitになる。Stage 1を含む44ジョブは実際のfit数では60回、smoke12回はさらに別。Detectionのval/testは同じheadを採点するので、head学習を2本とは数えない。

既存4条件のz再評価をDepth・Detectionまで広げる場合は、Semantic8＋Depth8＋DSEC Detection4＝20下流評価ジョブ（24 head fit）。これはE0／zを主対照にする数であり、既存hが未確認のE2 Detection1件とb12skip Depth2件・Detection1件まで完全なh/zペアとして揃えるなら、追加4ジョブが必要。Depthのencoder-onlyは従来DPTに合わせた3・6・9・12層の4tapを全てencoder由来にする意味とし、最終z1枚だけの新しいhead条件とは分ける。新しい損失・mask全条件のDepth／Detectionは上の44ジョブに含めない。

現行CLIをそのままzへ切り替えて全タスクを実行できる状態ではない。下位の特徴抽出・headはzに対応しているが、DSEC Semantic共通wrapper、Detectionの条件選択・読み出し、Depthのencoder-only経路、cache/headの読み出しidentityを整備する必要がある。この棚卸しでは学習・推論を起動していない。保持ゲート・GDN/KDA・長時間BPTTは別の未確定候補で、本数へ自動加算しない。

## 学習時のみLSTMを使い、推論をzだけにする候補（2026-12-06、未実装・現行split未評価）

ユーザーが「学習時にはLSTMで時系列を使ってRGB教師への損失を計算し、推論時はLSTMを外してzだけを使う」案を提示した。推論時に場面固有の記憶を保持する研究とは別に、時間文脈を学習用の補助としてencoder表現を改善する仮説として整理する。まだ実施方針の確定や新しい学習・評価はしていない。

最終12層後だけにLSTMを置くE1 Encoder＋LSTM（h蒸留）では、既存Stage 1がこの学習経路に対応する。`z_t = E(e_t)`、`h_t = R(z_(<=t))` に対し `D(P_h(h_t), RGB_teacher_t)` でencoderとLSTMを共同更新しており、推論を `S_z(z_t)` に変えればLSTMを使わない。`E1_b12_skip`でも最終加算前zを使える。推論にはz専用の下流headを学習し、h用headを流用しない。E1のz projectorは目的が無効で未学習なので、その出力のRGB教師との類似度をzの質の証拠にしない。

学習時に利用できる履歴が増えることで、hへの教師一致が情報的に成立しやすくなる可能性はある。しかし必要な過去を見ていない入力や、イベント履歴から決まらないRGB情報は残る。hで損失が下がることはz単独の有用性を保証しない。LSTMとh projectorが教師一致の多くを担うこともできる。推論時に同じ現在イベントしか入らないencoderは、異なる過去に応じて出力を変えられず、訓練時の過去観測そのものを各走行の記憶として重みに移せるわけではない。

関連する旧結果は実験台帳§27・30に既にある。旧Hybrid／旧splitのSemanticで、E0 Encoder（z蒸留）／zに対し、E1 Encoder＋LSTM（h蒸留）／zはDSEC development val 59.55237→59.42277%（−0.12960pt）、M3ED旧train4／val1は34.85108→36.09034%（+1.23926pt）。単一seed、旧checkpoint・旧splitであり、現在の共通train35／3や公式test／公開val2へ混ぜない。zが改善する例はあるが、一律の改善ではない。

最小の初期比較は、現在の共通splitの学習済み12層後E1を使い、生z専用のSemantic linear headを学習してE0／z、E1／hと全体・Q1〜Q5を比較すること。Stage 1の再学習は不要。既存のz cache入口は内部でLSTMも実行するため、zの性能評価と、LSTMを実際に省略したencoder-only推論の時間・VRAM測定を分ける。途中3・6・9層後にLSTMが入る構成は、その出力を後続ViTへ戻すため最終zも履歴に依存する。4段モデルで単に `feature=z` を選ぶだけではLSTM-freeにはならず、最初の比較対象は最終層後1個とする。

一次資料の関連例：[Efficient Semantic Video Segmentation with Per-frame Inference, ECCV 2020](https://arxiv.org/pdf/2002.11433) §2.2–2.3。教師・学生の自己類似特徴系列を共有ConvLSTMへ入れ、多フレーム関係の埋め込みを蒸留する補助損失を学習時だけ使用し、推論は各RGBフレームを独立に処理する。通常の単フレームCE・単フレーム蒸留も併用する。これはEventState案と同一手法ではなく、RGB単フレームには現在の外観がある点も、無イベント入力の不可観測性とは異なる。新しいz直接損失やh→z蒸留を追加する場合も、現在入力だけでは予測できないhの履歴内容を無条件にzへ要求しない。

## 計算資源とRGB教師の可観測性を踏まえた修正（2026-12-06、未実装）

ユーザーは `The Role of Recurrent Memory in Event-Based Vision` のH100×4・長時間BPTTを同規模で再現できず、同論文はRGB蒸留でもないと指摘した。また、RGB教師でencoderを学習する際に時系列と共同学習しなければ、学生入力から予測できない教師に対して損失を課す可能性を指摘した。これを受け、下節の「学生ViTを凍結して長時間の時間処理だけを学ぶ」「長い勾配範囲の2×2を最初に行う」は基本推奨から外し、計算資源・可観測性を別途確認する将来候補とする。論文は空間部とdecoderを凍結した教師ありDetectionで、4 GPUの各1 clip、Gen1 60秒／1Mpx30秒を学習している。[原論文§3.1・4.1](https://arxiv.org/pdf/2611.37880v1)

現行E1はすでにencoder＋LSTMを時系列で共同学習している。`configs/experiment/h_distill_lstm.yaml` のh蒸留は有効、z単体の目的はnone／重み0。encoderのパラメータはtrainableで、最終h→projector→現在RGB教師という経路からencoder・LSTMへ勾配が流れる。この設計を維持する。単フレームRGB蒸留だけで作ったencoderを凍結すると、時間処理に必要な情報を十分残さない表現を固定する恐れがある。一方、共同蒸留済みencoderを後から凍結する案まで不可能と断定するものではなく、それは固定表現の十分性を検証する別実験である。

可観測性は二つに分ける。同じ現在の無イベントGEPに停止車のあるRGBと車のないRGBが対応する場合、現在入力だけから教師は一意に決まらない。必要な過去観測を状態に含めてhを蒸留すれば区別できる可能性がある。しかしRandom clipやStream分割の開始がすでに低活動で、車を一度も観測していない場合は、共同学習でも情報不足は解消しない。損失自体は計算できるが、曖昧な入力に平均的な特徴や事前知識を出す圧力になり得る。現在・過去のイベントから得られないRGB情報もあり、時系列化だけで教師特徴全体が予測可能になると保証しない。

修正後の最初の候補は、現行の共同h蒸留・短いTBPTT・Stream状態継承を保ち、同じ短い学習区間内に「有効な観測prefix→短い低活動／欠測suffix」を確実に含める比較。低活動だから一律に損失を重くせず、必要な過去観測が与えられた例と、cold startで情報がない例を区別する。履歴不足の低活動開始部分の損失を弱める／課さない案、観測済み領域の保持を重くする案は、それぞれ対照を置く。イベント数だけの一律hard maskではこの区別はできず、過去の活動マスク比較の改善が弱かったこと（既存台帳）も踏まえる。局所の対応・可視性は指標や推定に基づく近似で、完全な予測可能性の証明とは扱わない。

構造候補は、入力が信頼できないときh/c両方を保持しやすい経路と、必要時に書き換える経路の明示。これはαの大小とは別で、低活動時に更新し続けることによる劣化を短い訓練でも抑えられるかを比較する。短い時間範囲で共有する更新則を学び、長いStreamでその効果が持続するかを実測する。数十秒前の書き込みまで直接creditを返す学習と同等とは説明しない。GDN/KDAも共同RGB蒸留の短い時間範囲で検証する構造候補であり、30–60秒の原論文再現を導入条件にしない。

人工保持課題の補助候補として、実際に内容を固定した一場面を観測させ、その後の無イベント入力でも同じ場面の教師を予測する方法は、保持すべき正解を明示できる。これは実際に車が移動・退出した後も古いRGBを正解に固定する方法とは異なる。自然な低活動・移動・退出を含む通常の共同蒸留を残し、人工課題だけで学習・評価しない。

長時間化や省メモリ化の実効VRAM・速度は未計測で、現GPUでの実行可否を保証しない。新しい実装・学習・推論は行っていない。下節は先行調査・将来候補の記録として残す。

## 低活動時の保持を学習させる次の比較候補（2026-12-06調査、未実装）

ユーザーの目的は、信号待ちのようにイベントが少ない間にも、以前認識できた物体を正しく認識し続けること。単独スキップLSTMの位置による全体差はDSEC0.482／M3ED0.768ポイント（台帳§116）。4段スキップのM3ED Q1は毎窓リセット28.064%→履歴保持29.679%で+1.615ポイント（§117）。配置の微調整に加え、学習する時間範囲・保持を必要とする訓練例・状態の更新規則を比較する候補を整理した。以下は提案で、新しい学習や推論は実行していない。

### 一次資料の読み順と確認した範囲

1. [The Role of Recurrent Memory in Event-Based Vision, 2026-11-27 v1](https://arxiv.org/html/2611.37880v1)。本文§3–4を確認。凍結したRT-DETRの空間特徴とdecoderの間に線形再帰を置き、50 ms窓のGen1 60秒（1,200窓）／1Mpx 30秒（600窓）を勾配範囲にする。GDN/KDAなどの更新規則を共通ブロック内で比較し、物体が最後に十分発火してからの経過時間別APも測る。Gen1 valの物体サイズで条件付けた低event occupancy四分位群のAP_wは、memoryなし21.5、linear attention46.0、GDN52.3、KDA52.2%。この群とglobal Q1、AP_wとSemantic mIoUは異なる。長期勾配だけを変えた独立アブレーションは本文で確認できず、長期化だけの因果的な改善幅として引用しない。現時点はプレプリントで、公式コードURLは未確認。RGB蒸留・凍結Semantic headへの適用は未検証。
2. [TESPEC原論文](https://arxiv.org/pdf/2508.00913) §3.3–3.4・表4、および[公式mask・状態更新コード](https://github.com/MhdMohammadi/TESPEC/blob/main/pretraining/pl_modules/mae.py)。mask後の入力で状態を更新する。Eq.(7)の再構成ターゲットはイベント数に応じて減衰し、無イベントなら保持する。これはターゲットの規則で、LSTM状態を無イベント時に凍結する規則ではない。下流のbackbone fine-tuningと、現在の凍結head評価を混同しない。
3. GDN/KDAの基礎：[Gated Delta Networks, ICLR 2025](https://arxiv.org/abs/2412.06464)、[公式実装](https://github.com/NVlabs/GatedDeltaNet)、[Kimi Linear / KDA原論文](https://arxiv.org/abs/2510.26692)、[公式実装](https://github.com/MoonshotAI/Kimi-Linear)。原論文の概要・公式実装の案内を確認し、イベントへの応用事実は上記1の本文で確認。選択的な減衰とkey方向への消去・書き込みを持つ再帰メモリ。言語での性能をそのままEventStateでの改善根拠にしない。
4. 小さい構造・初期化変更の参考：[Phased LSTM, NeurIPS 2016](https://proceedings.neurips.cc/paper_files/paper/2016/file/5bce843dd76db8c939d5323dd3e54ec9-Paper.pdf)、[chrono initialization, ICLR 2018](https://arxiv.org/pdf/1804.11188)。前者は時刻に基づく周期ゲートでh/cの更新を抑え、後者は期待する時間範囲に応じてforget/input gateのbiasを初期化する。活動量に基づく保持ゲートの直接の再現ではなく、信号待ちSemanticの改善保証でもない。αスキップ係数とは別のパラメータ。
5. 時間スケールを分ける構造の参考：[HMNet, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Hamaguchi_Hierarchical_Neural_Memory_Network_for_Low_Latency_Event_Processing_CVPR_2023_paper.pdf)。階層memoryを異なる周期で処理する。event-writeを抑えても内部更新・段間writeがあり、全状態が無イベント時に完全固定される設計とは扱わない。

### 現在のコードから確認できること

- `tools/run_stage1_common.py` はDSEC8窓／M3ED16窓、RandomとStreamを同数・同重みでjoined学習する。窓はRGB間隔のGEPで、実時間はtimestampから測る。UCityの既知40 ms間隔なら16窓は約0.64秒だが、全系列へ一律に適用しない。
- `event_state/training/engine.py::_stream_forward` は状態の値を持ち越すが、clip境界でdetachする。数秒後の損失から、数秒前の書き込みへ直接戻る勾配はない。これは8／16窓より長い記憶が不可能という意味ではない。Randomは空状態で開始する。joinedで使用するStreamはDSEC1分割／M3ED2分割で、分割内の時系列を処理し、分割開始・再開・epoch境界ではresetする。
- 現在の基本損失は各時刻の現在RGB教師へのcosine＋正規化MSEで、低活動後半の保持を特別に重視する項はない。現在入力や空間的な事前知識だけで損失を下げられるときは、長期状態を利用すること自体は必須にならない。これが今回の不調の主因かは未確定。
- 最終スキップ出力は現在z＋α×射影済みLSTM出力。αはh/cの保持ゲートではない。状態はパッチ位置に対応し、物体やカメラ移動に合わせるwarpはない。
- placementでは活動マスク・event dropoutとも無効。既存の全窓dropoutはGEPの正規化された白色を使うが、現行joinedでは有効化すると明示エラーになる。保持用maskやdropoutをフラグだけで実行可能とは案内しない。

### 学習と損失の第一候補

訓練系列の中から「観測できるprefix→自然な低活動suffix→活動回復」を含む例を取り、prefixの書き込みからsuffix後半の誤差まで勾配をつなぐ。時間幅は実timestampで設定し、短い範囲から数秒へ段階的に延ばす。長いno-grad burn-inだけを追加しても、prefixの書き込みまで勾配をつなぐ比較にはならない。

人工欠測はprefixを見せた後のsuffixにだけ、局所的・連続的に導入する候補。最初から同じ場所を全clipで隠すtube maskは、一度も見ていない場所を空間的に補うだけでも解けるため、既観測物体の保持と分ける。自然低活動の認識を主評価にし、人工欠測は補助的な訓練・診断とする。長い全画面欠測中に退出や新規進入が起きる例は、情報的に解けない場合があり、長く無条件に隠すことを目的化しない。

基本の全領域蒸留を残し、観測後に入力が弱くなる時刻・領域の現在RGB教師損失を追加で重くする。重み総和で正規化し、通常時の学習も残す。領域単位の過去観測maskは動く物体との対応を検査し、固定画像座標をそのまま同一物体とみなさない。過去RGBを正解として固定したり、全領域で `h_t = h_(t-1)` を要求したりすると、退出物体や古い位置を残す解を促し得る。教師は現在時刻を保ち、退出・移動後の更新も学習する。Intra/Crossの関係損失は各時刻の空間構造を教える別軸で、単独では数秒の保持を直接要求しない。

### 構造を比較する場合

小さい変更候補は、既存LSTMのゲートに加え、入力の信頼度・局所活動・経過時間を使う明示的な保持／更新経路を設けること。概念的には `m_t = (1-g_t)*m_(t-1) + g_t*m_candidate` とし、観測が乏しい時にはh/cを両方保持しやすくする。これは提案で、現在のαとは異なる。低活動時に画面全体を無条件に固定する仕様にはせず、移動・退出時に更新する訓練と評価を含める。現在zとmemoryの読み出しをどう混ぜるかも分けて診断する。

LSTM以外の優先候補はGDN/KDA系。ViT自体は固定して時間処理だけを置き換え、同じ学習時間幅・教師・入力・head条件で比較する。位置に固定した状態ではカメラ／物体移動の対応が問題になり得るため、支配的と分かった場合にcontent-based memory attentionや状態の位置合わせを加える。一般的なTransformerへの置換だけで保持が保証されるわけではない。

### 最初の比較と評価

まず1個スキップを固定し、勾配範囲（現行の短い範囲／数秒の長い範囲）×訓練課題（通常蒸留／観測後の低活動・欠測を強調）の2×2を候補とする。同じ総入力窓数と更新当たりの窓数で、短い条件だけ途中detachするなど、勾配範囲以外の予算を揃える。後者の例選択・欠測・重み付けは初段では一つの訓練方策として扱い、効果があれば要素を分けて追加比較する。保持ゲートやGDN/KDAは、学習方策を固定した次の構造比較にする。

長い逆伝播のコスト対策として、12層後1個の学生ViTを凍結し、その特徴で時間処理を学ぶ構成を検討する。この凍結は新しい実験軸であり、既存のViTとLSTMを同時更新したStage 1と混ぜず、新しい対照も同じ凍結条件にする。4段の途中出力を後続ViTへ戻す構成は、全層の元特徴を独立に事前計算する方法と等価ではない。入力maskと特徴maskも同じ処理とは扱わない。

評価は全体・Q1〜Q5を残し、直前に正しく認識できていた同一物体について低活動開始後1／5／10／30秒のIoU・車→道路誤分類・連続保持時間・退出後の偽残存を測る。開始時1回resetと履歴保持を同じモデルで比べ、毎窓reset差だけで長期保持を主張しない。自然低活動と人工欠測を分け、系列別・クラス別の支持数も示す。新しい実験やこの方針の採用は未確定で、既存の関係損失実験の実行状況も引き続き未確認。


## TESPECのtube maskingを使う比較候補（2026-12-03調査、未実装）

TESPECは、同じ空間位置を1 training stepの全時刻で隠して、マスク後の入力から再帰状態を更新する。疑似グレースケールの再構成先は元イベントから作る。表4aのDSEC Semantic mIoUはマスク率0／25／50／75%で55.619／61.625／62.774／61.812%。下流ではbackboneもfine-tuneする設定。これはEventStateのRGB教師特徴の蒸留と凍結head評価とは条件が異なる。[原論文 §3.4・表4a・補足C.1](https://arxiv.org/pdf/2508.00913)

公開実装では、入力ヒストグラムの領域を学習可能なパッチパラメータで置換してからencoderへ渡す。1回の `forward_batch` の時間ループの外でmaskを生成し、次のbatchでは再抽選する。Streamのh/cはbatch間でdetachして持ち越し、新しい系列の先頭でresetする。既定はマスク部分に正規化パッチMSEをかける。[入力置換](https://github.com/MhdMohammadi/TESPEC/blob/main/pretraining/models/mae.py#L62)・[mask生成、状態更新、損失](https://github.com/MhdMohammadi/TESPEC/blob/main/pretraining/pl_modules/mae.py#L72)

再現時には設定差を確認する。論文補足の事前学習系列長は15窓だが、公開Gen4設定は `sequence_length: 2`。同じmaskを共有する時間幅は実行時の系列長で決まる。また公開Swin設定ではLSTMのdepthwise 3×3前処理が無効で、空間混合は主にSwin側が担う。[公開Gen4設定](https://github.com/MhdMohammadi/TESPEC/blob/main/pretraining/config/dataset/gen4.yaml)・[公開Swin設定](https://github.com/MhdMohammadi/TESPEC/blob/main/pretraining/config/model/swinv1.yaml)

EventStateへの候補は、12層後スキップと基本損失を固定し、maskなし／各窓で独立した空間mask／clip内で固定するtube maskを比較すること。独立maskとtube maskの比率・パッチサイズを揃え、同じ全tokenのRGB教師損失を使う。学生だけにmaskをかけ、RGB教師cacheは元の現在時刻・幾何を使う。clip境界で再抽選し、Streamのh/cは既存のTBPTTに従って持ち越す条件を明記する。masked tokenだけの損失は別の比較候補。

tube内で隠れ続ける位置はRandom clipの先頭から直接観測できないため、改善には空間的補完と物体の移動も寄与し得る。全体・Q1〜Q5のSemanticと、同じモデルの履歴保持−毎窓リセットを併せて確認する。これは導入候補の整理で、tube maskのコード追加や新規学習は未実施。



## 12層後スキップで構造損失を個別に加える比較（2026-12-02）

新しい `--relation-loss-suite` は、12層後だけにPatchwise LSTMのスキップ接続を置いたE1 Encoder＋LSTM（h蒸留）を固定し、次の4条件をDSEC・M3EDで学習する。基本損失は従来のcosine distance＋正規化特徴MSE。最終特徴hを従来と同じprojectorに通し、同時刻のRGB教師パッチ特徴と比較する。基本条件も新しく学習し、同じ初期化・seed・訓練設定の対照を揃える。

| 条件ID（すべてE1 Encoder＋LSTM（h蒸留）、12層後スキップ） | 基本損失の係数 | Intraの係数 | Crossの係数 |
| --- | --- | ---: | ---: |
| `E1_b12_skip_rel_base` 基本損失 | cosine 1＋MSE 1 | 0 | 0 |
| `E1_b12_skip_rel_intra` 基本＋Intra | cosine 1＋MSE 1 | 10 | 0 |
| `E1_b12_skip_rel_cross` 基本＋Cross | cosine 1＋MSE 1 | 0 | 4 |
| `E1_b12_skip_rel_both` 基本＋Intra＋Cross | cosine 1＋MSE 1 | 10 | 4 |

入力パッチは全体を使う。活動マスク・event dropoutは無効、zへの蒸留は無効。Intraは学生同士と教師同士の類似度行列、Crossは教師×学生と教師同士の類似度行列のMSEを計算する。各時刻の中で特徴をL2正規化し、類似度の負値を0にして、教師類似度が0.1を超えるペアを使用する。これは教師特徴によるペア選択。時系列軸をパッチ軸と結合せず、フレームごとに計算する。従来の `ScaleEventLoss` と関係行列の計算を共有する。旧 `scale_event_dual` に含まれる活動マスク、z/hへの別々の蒸留、基本L1への変更はこの比較に含めていない。

seed 0、共通Stage 1のDSEC train35／M3ED train3、従来のRGB教師・訓練統計・Hybrid sampling・単GPU当たりの実効batchを保つ。smokeは99更新、本学習は99,999更新。本学習はsmokeと同じ初期重みから改めて学習する。

係数は起動時に固定する。初期設定の10・4は公開実装の参考値。smokeでは各損失の値と重み付き値、projector出力に対する各項の勾配ノルムをログに残し、本学習では追加の勾配診断を無効にする。係数の自動選択・自動調整は行わない。無効な項の勾配は0、基本条件の損失と勾配は従来と一致する。Gram行チャンク128は一時行列を抑えるが、逆伝播用に保存される合計VRAMは実際のsmokeで確認する。

### 起動と確認

変更をpushした後、sig-gpu5で以下を実行すると、全8ジョブのsmoke→全8ジョブのStage 1本学習→Semantic・履歴リセット評価が順に進む。独立したジョブは空きGPUへ割り当てる。

```bash
cd /home/iASL/Arata_repo/EventState && git pull --ff-only && bash tools/run_relation_loss.sh --follow
```

候補GPUは既定で0・1・2、限定する場合は `--follow 0,2`。起動端末に進捗を表示し、`outputs/relation_loss_20261202.log` に保存する。Ctrl+Cで表示を閉じても学習は続く。`bash tools/run_relation_loss.sh --watch` は既存出力を監視し、`--status` は一度表示する。3 GPUのStage 1初期目安は約54時間、2 GPUなら約76時間。関係損失の追加計算・勾配診断、GPU待ち、起動・保存・テスト時間、Semanticと履歴評価には追加時間がかかる。新しい速度が測れた条件から予測を更新し、日本時間の終了見込みを表示する。

smokeの診断を先に確認したい場合は、次で99更新まで実行できる。

```bash
cd /home/iASL/Arata_repo/EventState
mkdir -p outputs
set -o pipefail
bash tools/run_relation_loss.sh --smoke-only 0,1,2 2>&1 | tee outputs/relation_loss_smoke_20261202.log
```

各workerの `outputs/stage1_relation_loss_smoke_20261202/logs/{dataset}_{condition}_w1.log` に `h_base_loss`、`h_intra_loss`、`h_cross_loss`、`h_weighted_intra_loss`、`h_weighted_cross_loss`、`h_projected_*_grad_norm_loss` を記録する。勾配ノルムは射影後特徴に対する微分で、モデルパラメータ全体の勾配ノルムとは別の量。

smoke後に同じ係数で `--follow` を起動すると、完了済みsmokeの計画・係数・8個のチェックポイントを照合して本学習へ進む。係数は `RELATION_INTRA_WEIGHT` と `RELATION_CROSS_WEIGHT` の環境変数で指定可能。既存の完了出力と違う係数を指定した場合は照合で停止する。係数を変える別実験は、Pythonランチャーの `--output-root`、Semanticの `--stage1-root` と `--output` で新しい保存先を明示する。途中のStage 1を新規実行で上書きすることはできない。

### 評価と集計

backboneを凍結し、既存と同じhead・学習設定・ラベルを使う。DSECは6 train／2 devでepoch選択後8 trainでrefitし公式test3系列を評価。M3EDは3 train／公開val2系列の最良headを評価する。全体・活動量Q1〜Q5のmIoUと、同じbackbone/headでLSTMのh/cを毎窓リセットした結果を記録する。フレーム、ラベル、有効画素、活動群のhashと支持数を照合する。今回作った一時特徴キャッシュは、そのworkerのheadと履歴評価を保存した後に解放し、学習済み重みとレポートは保存する。

- Stage 1は `outputs/stage1_relation_loss_{smoke,full}_20261202/`。各 `plan.json` に条件別の `loss_recipe` を保存する。
- Semanticは `outputs/stage2_relation_loss_semantic_20261202/summary.json`。`semantic` は検証済みheadを順次記録し、`history` は履歴評価後に付く。
- `relation_comparisons` には、今回学習した基本条件との差 `delta_from_relation_baseline_pp`、毎窓リセット時の差 `reset_delta_from_relation_baseline_pp`、履歴保持効果の変化 `history_gain_delta_from_relation_baseline_pp` を群別に保存する。基準と対象の履歴評価が揃った組から計算する。
- 全8ジョブのhead・履歴評価と全ワーカー正常終了が揃った後に親の `_SUCCESS` を作る。今回の新規スコアは未測定。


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
