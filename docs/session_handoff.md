# EventState セッション引き継ぎメモ

最終更新: 2026-12-16

12月16日00:57 JST時点で[Depth優先度S・Aの初回記録](experiment_results.md#160-depth優先度saの開始2026-12-16)を受領。1/16件完了。M3EDの4段スキップで、同一DPTの履歴保持は毎窓リセットよりQ1の画素MAEが0.2255 m低い。Sは次のDSECへ自動移行。AのM3ED標準E1は1/50 epochの学習バッチを終えて検証・保存工程に入った。ログの更新後の見込みはSが12/16 03:04、全体が12/18 16:06 JST。Aの1 epoch全体の実測を反映する前の概算。

2026-12-16 00:20 JST、ユーザー指定の[Depth優先度S・A](common_depth_parallel.md#優先度saの実行と進捗2026-12-16)をsig-gpu5のtmux `depth-sa` で開始。Sは既存DPTのまま毎窓リセット8件、AはEncoderのみの新規DPT学習8件。実行場所は `/home/iASL/Arata_repo/EventState_depth_sa_20261216`。元のEventStateとoutputsを共有し、`outputs/stage2_depth_priorities_20261216.log` に親の進捗とJST終了見込み、同名ディレクトリの `parallel_397dxnjb/` に個別ログと中間結果を保存。最大2並列でSとAを1本ずつ開始し、残るSを優先する。初期見込みはSが12/16 02:40、全体が12/18 15:43 JST。まずログとtmuxを確認し、実行中は再起動しない。VPN切断時もサーバー内で処理は継続する。

2026-12-16、[D5の動画・CSVと混同行列の解析](experiment_results.md#159-d5の車保持と道路の誤認を分けて検証2026-12-16受領)を記録。UCityのQ1全画面で道路→車はD2が8.768%、D5が16.614%。固定枠後半のD5偽陽性は全て参照車と非車の混在時。参照車がゼロの54.48秒〜Q1終了は0/108,000。D5の車保持は強いが遠方の誤検出もあり、M2のSemanticは保留。以下の動画未受領・Depth未起動の記述は過去の状況。

2026-12-16、[D5の比較動画の完了ログと比較表](experiment_results.md#158-d5の比較動画生成完了と既存評価の照合2026-12-16受領)を受領。サーバーの `outputs/d5_video_20261215/` は生成完了報告済みで再実行不要。§154の全59表示値と一致。Macには今回の動画一式がなくSSH認証も通らなかった。次は同ディレクトリの `summary.json` 内の `comparison_check`、`index.html` でUCityの動画45.04〜55.64秒の車偽陽性と読み書きを確認する。§157のM2のSemantic評価は引き続き未実施。以下のD5動画未実行の記述は受領前の状況。

2026-12-15、[Stage 1の比較動画2本の解析](experiment_results.md#157-stage-1の選択的memoryと低活動時の特徴保持2026-12-15受領)を記録。受領した `selective_memory_review_20261215` の全2,517窓を照合し、[UCityの固定車体領域の時系列図](evaluation_records/20261215_selective_memory_ucity.png)を作成。低活動開始後 (5,20] 秒でE1の教師cosは0.5238、M1は0.6004、M2はMemory適用前0.5252から適用後0.8362。動画30.04秒には逆に−0.1975。両動画とも回復時は適用前からE1を下回る。次の候補はStage 1を固定してE1とM2のSemanticを同条件で評価し、全体と活動量別の精度、保持時の車再現率、移動後の偽陽性率を確認すること。M2の採否、Depthへの切替は未決定。追加ジョブなし。以下の「実データでの描画は未実行」は受領前の状況。

2026-12-15、[D5の比較動画](sequence_memory.md#4-d5の予測と読み書きを動画で確認する)を追加。ローカルの `outputs/d5_ucity_brief_20261215/D5_UCity_summary.mp4` は既存T32のRGB・GEP・D1・D0に台帳§154の区間集計を添えた60.64秒の動画。1,516窓の表示時刻を照合した。D2・D5は数値だけ。D5の予測・車の誤検出と見逃し・過去の重み・書き込みを映す版は、学習サーバーへ同期後に `env/bin/python -u -m tools.eval_sequence_memory --d5-video --follow --gpus 0,1,2` で生成する。既存D5ゲートを使用し、追加学習なし。出力は `outputs/d5_video_20261215/index.html`。SSH認証が通らずサーバー版の実推論は未実行。

2026-12-15、選択的Memoryの改善が乏しい場合はDepthの未回収条件にGPUを回したいとの意向。[Semanticとの比較と優先案](common_depth_parallel.md#semanticと比較したdepthの未回収条件2026-12-15)を整理した。基本5条件・ConvLSTMは両タスクで受領済み。Patchwise配置はSemantic 28件／Depth 8件、推論時にLSTMを外す4条件は8件／0件。最初の候補は既存の4段スキップと標準E1のDPTを各々固定した履歴保持／毎窓リセットの採点。条件付きの案であり、Memoryの中止やDepthへの切替は未決定。ジョブ起動なし。

2026-12-15、[Stage 1の4条件の特徴可視化](selective_memory_review.md)を実装。M3ED共通train3・seed 0の99,999更新時点で、公開valのUCityとRittenhouseの既存低活動区間を系列先頭から再生する。E0・E1・M1・M2の教師空間での共通PCA、M1・M2の適用前後のΔcos、過去の重みと書き込みを比較する。追加学習は不要。実データでの描画は未実行。次は学習サーバーで `env/bin/python -u tools/render_selective_memory_review.py --follow --gpus 0,1,2` を実行し、`outputs/selective_memory_review_20261215/index.html` でUCityの開始15秒後と45秒後を確認する。固定ROIの特徴の一致から車の同一性やクラス精度は断定しない。

2026-12-15、[選択的MemoryのStage 1集約JSON](evaluation_records/20261215_stage1_selective_memory_full_summary_received.json)を受領し、[台帳§156](experiment_results.md#156-選択的memoryのstage-1最終更新と学習予算2026-12-15受領)に記録。共通train3、seed 0、全4条件99,999成功更新。最後の1バッチの特徴蒸留損失はE0 0.075608、E1 0.063406、M1 0.41585、M2 0.12857。M1の書込BCE 0.78221とクリップ前のEncoder勾配15.585に注目。最終試行の入力一致は未確認。再学習不要。次は§156末尾のコマンドで直近1万更新の保存ログを集計し、同一val入力でMemory前後を比較する。M1にLSTM代替効果があるか、退出後に誤って残るかは未判定。以下の未受領の記述は当時の状況。

2026-12-15、[Stage 1の4条件の本学習完了ログ](evaluation_records/20261215_stage1_selective_memory_completion_received.txt)を受領し台帳§155に記録。親の `Completed full` から、E0・E1・M1・M2は各99,999成功更新の本学習を完了。再起動不要。E0の0.073556は99,980更新時。SSH認証が通らず最終値は未取得。次はサーバーで `cat /home/iASL/Arata_repo/EventState/outputs/stage1_selective_memory_20261214/full/summary.json` を確認し、各条件の実予算、蒸留損失、射影cos、該当条件のαとゲートを比較する。下流のSemanticと自然低活動時の保持・退出後の偽陽性については新4条件の結果は未受領。以下の未実施記載は実装当時の状況。

2026-12-14、[Stage 1でEncoderとMemoryを共同蒸留する4条件](stage1_selective_memory.md)を実装。M3ED共通train3・seed 0・T32、Random 1＋Stream 1、1更新試行64窓。E0 Encoder（z蒸留）、E1 Encoder＋LSTM（h蒸留）、M1 Encoder＋Memory（y蒸留）、M2 Encoder＋LSTM＋Memory（y蒸留）を同じDINOv3重みから初期化する。E1・M2は12層後スキップでLSTMの状態を継承する。M1・M2ではD5の読み書きと最終特徴を学習し、ゲートの補助教師は学習中の射影器で作る。従来の固定モデルによるD5とは別実験。サーバーで `env/bin/python -u tools/run_selective_memory_stage1.py --follow --gpus 0,1,2` によりCPU検査、各99更新の動作確認、各99,999更新の本学習まで最大3並列で進む。出力 `outputs/stage1_selective_memory_20261214/full/summary.json`。計画表示と標準ライブラリの関連64件を確認。サーバーへの反映、PyTorch数値検証、GPU学習、下流の保持・退出評価は未実施。M3ED教師色順の留保は継続。

2026-12-14、[D5の動作確認・本学習・イベントのみの評価表](evaluation_records/20261214_d5_training_evaluation_received.json)を受領し台帳§154に記録した。`E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・T32を固定し、M3ED共通train3でゲートを学習。GPU 0で96窓の確認後、本学習は16,430窓・1 epoch・1,028更新で完了。重みは `outputs/sequence_memory_train_20261213/controller.pt`。評価表は `outputs/sequence_memory_20261213_event_with_controller/comparison.txt`。D2 局所活動選択に対しD5 学習済みゲートのQ1車IoUはUCity +5.547 pt、Rittenhouse +1.308 pt。UCityの固定ROI 5〜20秒の車再現率は27.422→99.658%、40秒以降のQ1車偽陽性率は10.520→14.127%。比較表は既知2区間に限る。再学習は不要。次の診断候補は保存済みの時刻別偽陽性率と読み書きの照合、その後に公開val全系列での評価。評価親の成功印と生のJSONは未受領。

2026-12-14、[M3EDのLSTM学習時・推論時比較動画](m3ed_readout_review.md)を実装。標準E0/z・E1/z・E1/hと同じhヘッドの毎窓リセット診断を公開val2の全区間で比較する。追加学習なし。ユーザーがSSH接続先の端末から直接実行するため、起動スクリプトにSSH接続や自動転送は含めない。sig-gpu5で `env/bin/python -u tools/render_m3ed_readout_review.py --follow --gpus 0,1,2` により最大2 GPUで描画する。閲覧ページはサーバーの `outputs/m3ed_readout_review_20261214/index.html`。標準ライブラリの関連30テストを確認。実データの動画生成と依存ライブラリを使うテストは未実行。

2026-12-13、ユーザーの依頼に合わせて[D5 学習済みゲートの実装と実行手順](sequence_memory.md)を確認した。まず `tools.train_sequence_memory --max-frames-per-sequence 32` で3系列96窓・6更新を確認し、次に初期状態から共通train3を1 epoch学習する。学習対象は読み書きを決める小型ネットワークで、既存のE1 Encoder＋LSTM（h蒸留）・T32と射影器、Semantic headは固定する。本学習後は `tools.eval_sequence_memory --event-only --controller outputs/sequence_memory_train_20261213/controller.pt` でD1・D2と比較する。実行手順の提示までで、D5の学習・評価は未起動。

2026-12-13、§151の提案Dの `outputs/sequence_memory_20261213/comparison.txt` を受領し、台帳§153と[全82表示値](evaluation_records/20261213_sequence_memory_results_received.json)に保存した。`E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・seed 0、M3ED共通train3／公開val2の既知2区間。学習済みモデルを固定し2 GPUで計15,098窓を再生、2,517窓を集計、追加学習0回。D1 既存LSTMからD2 局所活動選択で全画面Q1車IoUがUCity 26.059→42.198%、Rittenhouse 39.014→45.906%に改善した。D3 RGB教師との類似度選択は73.417%／56.421%。UCity固定ROIでD3の5〜20秒再現率100.000%、40秒以降のQ1偽陽性率20.825%、回復時0.038%。D3・D4は推論時にRGB教師を使う。次の候補はD5のイベントのみでの再現性をD1・D2と比較し、必要に応じ低活動開始時に保存内容を揃える診断で上書きの影響を分けること。今回D5学習・新たな評価は起動していない。

2026-12-13、提案DのUCity・Rittenhouse診断評価について[親の完了行](evaluation_records/20261213_sequence_memory_completed_received.txt)を受領し、台帳§151に追記した。出力は `/home/iASL/Arata_repo/EventState/outputs/sequence_memory_20261213/summary.json`。D0〜D4（D0hを含む）は完了し、再起動不要。D5の学習はこの起動には含まれない。SSH認証が通らず数値は未取得。次は同じディレクトリの `comparison.txt` でUCity固定車体ROIの5〜20秒の車再現率、40秒以降と回復時の車偽陽性率、過去特徴の寄与を確認する。

2026-12-13、指定されたDepthの4ジョブ結果を受領し台帳§152／全150表示値のreceiptへ保存。`outputs/stage2_skip_placement_depth_20261211/summary.json`、seed0・凍結99,999更新Stage1／DPT50epoch、DSEC公開val4・M3ED公開val2（条件は現行手順との対応、元hash未受領）。4段skipは同配置スキップなしより全活動群・両MAEで改善し、全体画素集計はDSEC3.1025→2.3949 m、M3ED5.1697→3.6881 m。従来12層後1個E1比ではDSEC全体−0.0509 m、M3ED全体+0.0100 m／フレーム平均−0.2844 m。Q1はDSEC2.1963→2.0912 m、M3ED5.1193→4.5726 m（約10.7%減）。従来E1比のM3ED Q2〜Q5は悪化。12層後1個skipは両データセット・全群・両MAEで悪化した。DSEC視差は従来E1 1.8708→4段skip1.8435 px。親成功印／元JSON・support・実モデルhashは未受領。Depthの同head keep/resetは未評価で、長期記憶への帰属は未確定。次の候補は4段skipのDepth keep/resetを同headで分離する診断だが、まだ起動・実装を依頼されていない。教師色順の留保は継続。

2026-12-13、ユーザーが今回確認したい出力を `/home/iASL/Arata_repo/EventState/outputs/stage2_skip_placement_depth_20261211` と明示。優先対象はDSEC・M3EDの12層後1個／4段スキップのDepth head計4件と配置を揃えたスキップなし対照。これまで追っていた `sequence_memory_20261213` は別の診断評価で、その進捗をDepthの完了状態として扱わない。Depthの親 `_SUCCESS` とトップレベルに4ジョブを持つ `summary.json` の `comparison_to_no_skip` を読み、全体・Q1〜Q5の画素集計／フレーム平均MAE、DSEC視差MAEを回収する。今回まだDepthの完了印・数値は未受領。結果表示で学習・評価を再起動しない。

2026-12-13、提案Dの最新追跡ログではRittenhouse（GPU1）が7,269/7,269入力を終えてworker完了。UCity（GPU0）は履歴再生6,313窓を終え、評価区間に入り6,314/7,829入力まで進んだ。台帳§151へ追記し受領抜粋を保存。表示範囲に例外なし。UCityの後続評価は残り1,515窓で、先のRittenhouse評価実測10.92窓/sを暫定適用するとログ時点から約2.3分、12/13 14:43〜14:44 JST目安（残る評価workerは1本、UCity自身の評価速度と最終照合時間は未計測）。親完了印・集計・精度値はまだ未受領。再起動不要で同名親ログを追い、親成功後にcomparison.txtを回収する。D0〜D4の診断評価であり、D5学習は今回のコマンドに含まれない。CPU12件通過、親PID4908・UCity PID5023・Rittenhouse PID5028は先の受領ログによる。

2026-12-13、提案Dの保存結果を探したユーザー出力を受領。`outputs/sequence_memory_20261213/` は存在するが、親 `_SUCCESS` と `summary.json`、`comparison.txt` は未生成。台帳§151に記録した。この出力だけでは実行中・GPU待機・途中停止を区別できず、精度結果とD5学習・評価の完了は未確認。次は同名の親 `.log`、`logs/` 直下の系列別workerログとstatus、実行プロセスを読み取り、停止していれば根本例外を確認する。既存フォルダーを削除したり評価を重複起動したりしない。直下のSSH不可・実GPU未実施は実装時点のこちら側の確認範囲。

2026-12-13、ユーザー依頼で[提案Dの比較評価とゲート学習](sequence_memory.md)を実装。`E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・12層後スキップ・T32を凍結し、D0 現在窓z、D0h 毎窓リセットh、D1 既存LSTM、D2 局所活動選択、D3 現在の教師との類似度で選択、D4 保存時からの教師変化で選択を同一時刻で評価する。D3・D4はRGB教師を使う診断。D5 学習済みゲートはM3ED共通train 3系列で読み書きを学習し、イベントのみで推論する。まずサーバー同期後に `env/bin/python -m tools.eval_sequence_memory --follow --gpus 0,1,2` で公開valのUCity・Rittenhouseを最大2 GPU並列で再生し、`outputs/sequence_memory_20261213/comparison.txt` の固定車体ROI 5〜20秒の車再現率と後半・回復の偽陽性率を確認する。次はD5の32窓動作確認、全系列学習、イベントのみの評価。固定パッチでの検証であり物体IDは追わない。教師の色順は未確定。sig-gpu5のSSH認証が通らず、サーバーでのTorchテスト・実データ評価・学習は未実施。

2026-12-13、[低活動と遮蔽下の物体追跡の文献調査・実験案](event_silence_object_permanence.md)を追加。台帳§150に§126の保存画素の再集計を記録した。`E1_b12_skip_seq32` E1 Encoder＋LSTM（h蒸留）・T32、seed 0、M3ED共通train3／公開val2のUCity事後選択ROIで、開始時のz車予測を現在のzに重ね続けると5〜20秒の再現率は4.181→81.944%、回復時の偽陽性率も0.006→81.944%。時刻指定の後処理で、§149の自動追跡とは異なる。次の候補は同じ前方車マスクから保持・位置更新・部分的な出力停止を順に比較し、次に停止／移動済みの履歴に同一の無発火入力を続けて記憶利用を検査すること。新しいモデルの採用は未決定。学習・推論・既存ジョブの変更なし。

2026-12-11、LSTM残差スキップのDepth比較を追加。[実行手順](common_depth_parallel.md#lstm残差スキップのdepth比較)。DSEC・M3EDでseed 0の99,999更新済みStage 1を凍結し、`E1_b12_skip` E1 Encoder＋LSTM（h蒸留）・12層後スキップと `E1_b3_6_9_12_skip` E1 Encoder＋LSTM（h蒸留）・4段スキップのDepth headを各データセット2本、計4本学習する。同じ配置の完了済みスキップなし対照と、全体・活動Q1〜Q5のDepth誤差およびDSEC公開valの視差誤差を比較する。共有枠はDepth全体で最大2本。出力 `outputs/stage2_skip_placement_depth_20261211/summary.json`、同名runのログは `outputs/stage2_skip_placement_depth_20261211.log`。SSH認証が通らなかったため、サーバーでのpreflightと起動は未実施。

2026-12-11、UCityの固定マスク／Flow成果物を受領し台帳§149・数値receiptへ保存。CSV/metricsのSHAと1,516窓の時計、§126のz基準を照合。低活動開始時にzは前方車ROI内の参照車2,586画素中2,585画素を認識したが、固定側保存マスクは画面右端でROI重なり0。Flow側の開始時座標は未保存。5–20秒の同ROI車再現率z/固定/Flowは4.181/5.146/5.604%、40–50.64秒の偽陽性26,140/27,400/26,140、回復は全27。Flow適用489窓。自動選択の結果を対象前方車の保持・退出効果へ帰属できない。次の診断候補は、低活動直前の同じz前方車マスクを両枝に明示して比較すること。追加推論なし。直下の指標未受領は完了ログ受領時点の履歴。

2026-12-11、UCityの `z` 単体／固定マスク／Flow追跡の正常終了ログを受領し台帳§148と完了receiptに記録。M3ED公開valの既知1区間、seed0で学習済み `E1_b12_skip_seq32` の既存z-Headを利用。CPU10件通過、GPU0で先行時計6,313窓と推論1,516窓を処理し、親summary保存まで完了。出力 `/home/iASL/Arata_repo/EventState/outputs/ucity_mask_tracking_20261211/summary.json`。数値はログ未掲載で、こちらからの取得はSSH認証不可。次は保存済みsummaryから初期マスク・低活動の再現率・回復時の旧位置の偽陽性・Flow判断数を回収する。以下の実GPU未実施は実装時点の履歴。

2026-12-11、ユーザー依頼でM3ED UCityの前方車に対する `z` 単体／固定マスク／Flow追跡を実装。既存 `E1_b12_skip_seq32` エンコーダ＋専用z-headとGEPを使用し新規学習0。前回の1,516窓を1 GPUで推論し、低活動5–20秒の固定車体ROIと、開始40秒以降・回復区間の旧領域における非車上の車偽陽性を比較する。サーバー同期後 `env/bin/python -m tools.eval_ucity_mask_tracking --follow --gpus 0,1,2`、既定出力 `outputs/ucity_mask_tracking_20261211/`。実GPU推論と数値の確認は未実施。[実行・評価手順](ucity_mask_tracking.md)

2026-12-11、局所活動ゲートの保存成果物を受領し台帳§147・数値receiptに記録。両CSV/metricsのSHA、元plan、2,517入力の時計、混同行列の再計算を照合。通常更新は§126のh保持と全画面・既存UCity ROIの混同行列が一致。T32・M3ED共通train3／公開val2・seed0、近傍半径1・発火画素率1%が半更新。低活動の車IoUはUCity 26.059→28.748%、Rittenhouse 39.014→41.886%で主に偽陽性減。UCity固定車体ROIの開始後5–20秒は車再現率1.621→4.906%、車→道路98.379→95.094%で部分改善。回復のROI偽陽性75件は同じ。低活動40秒後～終了のROI偽陽性率は5.372→5.933%で増加した（固定画像領域・疑似ラベル）。再学習・追加推論なし。直下の指標未受領は完了ログ受領時点の履歴。

2026-12-11、局所活動ゲート評価の親完了ログを受領し台帳§146・受領logへ保存。M3ED共通train3／公開val2・seed0の `E1_b12_skip_seq32` で通常更新／局所活動ゲートの再推論。CPU4件通過、UCity GPU0で7,829入力、Rittenhouse GPU1で7,269入力、親 `Completed: /home/iASL/Arata_repo/EventState/outputs/sequence_activity_gate_20261211/summary.json` を確認。精度と全体所要時間はログ未掲載で、こちらからの出力取得はSSH認証不可。次は親summaryと両 `metrics.json` を回収し、全画面Q1の車IoU、UCity固定ROIの経過秒別車再現率／車→道路、回復区間の非車上の車偽陽性を比較する。以下の実GPU未測定・未起動は実装時点の履歴。

2026-12-11、TESPECの活動量依存減衰を参考に、既存T32最終残差 `E1_b12_skip_seq32` の通常推論と局所活動ゲートを同一入力・ViT・h用headで比較する処理を実装した。h/c候補を局所GEP発火画素率で混合し、既定は近傍半径1パッチ・更新候補の重みが半分になる発火画素率1%。M3ED UCity・Rittenhouseの既存区間を系列先頭から最大2 GPUで評価し、車再現率・車→道路・非車上の偽陽性を集計する。UCityは既存固定ROIも集計。サーバー同期後 `env/bin/python -m tools.eval_sequence_activity_gate --follow --gpus 0,1,2`、出力 `outputs/sequence_activity_gate_20261211/summary.json`。手順・入力と評価の制約は `docs/sequence_retention_review.md`。実GPU精度・所要時間は未測定で、学習・推論の起動は行っていない。

2026-12-11、semantic_class_weight_20261210の全4条件・6読み出し／全6群と5差の計66値、親完了行を受領し台帳§144/受領JSONへ保存。M3ED共通train3/公開val2・seed0・E1 h蒸留/12層skip、T32 jointFT同元model/head。重み付きkeepは通常keep比全体+.280/Q1+.461ptだが同head reset推論でも+.398/+.569pt改善。履歴効果は通常+.147/+.120→重み+.029/+.012ptへ縮小し、記憶利用強化の証拠なし。4主評価の全体/Q1最高は通常CE reset38.204/27.203%、重みkeep37.932/26.940は−.272/−.263pt。重みreset37.890/26.810で通常reset比−.314/−.393pt、全6群で低い。keep-reset学習差の重みによる差の差+.594/+.854ptはkeep改善とreset悪化双方を含む。Q2/3では重みkeep絶対精度低下と履歴差増が共存。全30差は独立丸め最大.001ptを保存。親完了で全工程正常終了を支持するがraw予算/hash/CSV/ROI値は未受領。次は新学習よりclass CSV/CE寄与とRGB/BGR教師監査を回収。jointFTはCEのみでRGB直接なしだがStage1初期値の色順留保は継続。以下の新GPU未実測は実装当時の履歴。

2026-12-11、ユーザー依頼でRGB/BGRの教師/Stage1影響を監査。台帳§143、docs/m3ed_rgb_color_audit_20261211.md/記録JSON。公式M3EDの3ch BGR→prepare_m3edでPIL無交換PNG→同aligned_rgbからRGB前提DINO教師token→Stage1 cache蒸留の経路を確認し、動画限定の保証はできない。M3ED E0/E1/E2等でそのcacheを使っていればtarget/初期値へ波及、既存cos .98は正色の証明ではない。GEP/活動統計・公式整数targetsは直接別系統、DSECはcv2入出力の対応する経路で同じ欠陥は未検出。ユーザーはraw H5が今参照不可と回答、こちらもサーバーSSH認証不可のため実cacheの由来はまだ未実証。read-only tools/audit_m3ed_teacher_color.pyを実装、実T32 checkpoint configのtrain3中間1枚ずつで現PNG/RB交換PNGからDINOをCPU4threads再抽出し保存cacheと照合、teacherSHA/metadata/前後inputhash検査。18stdlib/AST/help通過、実特徴比較はサーバー待ち。既存画像/cache/model/実行中jobは変更・停止せず、影響確定前に上書きしない。M3EDを正しいRGB教師条件の証拠としての解釈は実体監査まで保留。読取監査コマンドは文書参照。

2026-12-11、ユーザーが4分割動画のRGB/BGR順を指摘。元比較動画の参照RGBだけR/Bを交換し、`outputs/sequence_retention_four_panel_20261211/m3ed_ucity_T32_rgb_event_h_vs_z_rgb_corrected.mp4` を作成。イベント／予測／凡例の枝へchannel mixerは適用せず、元3x3動画から再編集。1280x932・60.68秒・1,517フレーム、全PTS一致、1秒frameを目視。受領JSONにcorrectionとpreferred_outputを追加、旧動画も保持。参照読込コードはprepared PNGをRGBとして読むが、raw HDF5の色規約・元prepared画像は今回未照合なので原因箇所は未確定。データ準備／教師／学習／定量評価は変更していない。 追加の公式コード監査ではM3ED converterがcv_bridge passthrough/OpenCV BGRを保存し、現prepare_m3edが無交換でPIL保存する経路を確認。R/B取り違えの有力根拠だが、対象raw/preparedと既存教師cache作成履歴は未照合で、教師・学習への影響は未判定。公式URLは動画記録JSONに保存。

2026-12-11、再転送された `~/Downloads/sequence_retention_review_20261209/` を確認し、ユーザー依頼のRGB/event/hあり/hなしの4分割動画をローカルで作成。UCity small loop・E1_b12_skip_seq32（T32、12層後skip、seed0、共通train3/公開val2）の元動画から参照RGB/event/T32 h_keep/zだけをcrop・再配置。下段左h専用head／右z専用head、同じStage1モデル・head別学習。旧onsetreset比較向けfooter文言は除き活動グラフ・色凡例を残した。出力 `outputs/sequence_retention_four_panel_20261211/m3ed_ucity_T32_rgb_event_h_vs_z.mp4`、1280x932・60.68秒・1,517フレーム・50,397,660 bytes。元動画/plan SHAとh/z共通backboneを確認、全packet PTSとframe数が一致、15秒frameも目視。台帳§142/受領JSONにprovenance保存。既存予測の動画編集のみで、新推論/学習/評価なし。元の転送フォルダーは変更していない。以下のMac不在は再転送前の状態。

2026-12-11、ユーザーが学習時のみLSTM（z推論）と推論時もLSTM（h推論）の比較動画提供を依頼。既存 `sequence_retention_review_20261209` のT16/T32各行の左z専用head／中央h履歴保持が該当。右は低活動開始時1回resetで毎窓resetではない。同じStage1重みからの読出し比較だがz/hは別head、最新T512／重み付きCE共同微調整の動画ではない。受領時の成功/hash照合記録は台帳§126にある一方、今回MacのDownloadsからretention/branch元フォルダーは見つからず、Spotlightも該当なし。sig-gpu5の読み取りSSHはpublickey/password認証で拒否され、現時点のサーバー残存は未確認。既存動画/HTMLだけMacへ再転送するコマンドを案内し、推論・再学習は起動しない。元動画が戻ればチャットに直接提示可能。新精度・新動画の結果受領ではない。

2026-12-10、ユーザーがroad/background0.5・他1.0の重み付きCEと通常CE×keep/resetの4条件実装を依頼。`bash tools/run_semantic_class_weight.sh --follow --gpus 0,1,2` を追加、既定出力 `outputs/semantic_class_weight_20261210`。M3ED共通train3/公開val2・seed0、旧jointFTと同じ元E1_b12_skip_seq32/h-head・T32 R1S1、smoke各3→共通初期値へ戻して各1,000更新64k窓→全val/同head reset/既存自然ROI評価を最大3GPU並列。通常も同じ重み和正規化経路、idx0background/5roadだけ.5、R/S共通分母。全4の入力/labels/初期値/実予算hash照合、lossidentityも検査。全体Q1〜5/全11class IoU・precision/recall・車FP、2×2差、comparison.txt/csvを保存し、class別画素/CE総量もtrain.jsonlへ記録。FP32既定V100向け、旧成果物は別prefixで保持。ログ追跡/現工程実測ETA・JST/待機条件の同policy実測推定。詳細docs/semantic_class_weight_study.md、台帳§141。新GPU処理はMacでは未起動・精度/速度未測定。以下の未採用は相談当時の履歴。

2026-12-10、ユーザーがSemanticのroad/skyを弱め他クラスを強める案を相談。現行M3ED frozen-head CEとjointFT CEはクラス重み未指定。11クラスではsky独立列はなく、Cityscapes19→11変換でsky(trainId10)はbackground(0)、roadは5。画素頻度だけでloss支配は確定せず、train側のクラス画素数/CE総量を確認する候補。記憶を学習させるにはheadだけでなくencoder/LSTMへ戻すjointFTへ適用し、通常/road・background抑制重み×keep/resetの同初期値/入力/予算4条件が解釈しやすい。road/background各0.5・他1は控えめな仮値で最適根拠なし、採用未確定。R/S全体の重み和などで正規化し単なるlossスケール変更を避ける。公式評価はクラス/重みを変えず全体/Q1〜5・全class IoU・car precision/recall・同自然ROI保持/退出FPを併記する。Stage1のRGB特徴蒸留へCE重みは直接効かず、class別patch蒸留なら別実験。相談記録のみ、新実装/学習起動なし。

2026-12-10、long_sequence_20261209のStage1保存ログ集約を受領し台帳§140／受領JSONへ保存。M3ED共通train3・seed0・E1 h蒸留/12層skip、全3条件625/625更新・skip0・640k窓を表示で確認。追加更新1–50対576–625でlossは全条件低下。直近T32/d32/fullはloss .060503/.059920/.059975、射影cos .979832/.980027/.980008、rawcos .720460/.724147/.723972。LSTM勾配も非ゼロ、fullの直近median/p95はd32比+12.18/+37.28%だが蒸留／下流の優位性なし。loss≃3(1−射影cos)なので独立証拠に数えない。parameter群勾配は全窓loss由来で遠距離到達の証明ではなく、scale実値/時刻別勾配は未受領。射影前後の差を射影器だけの学習へ帰属しない。次は追加系列長学習より、既存重み・同一clipの末尾だけのloss→過去z/状態の時間別勾配と自然低活動ROI保持/退出を調べる診断候補。必要なら小規模FP32対照。新GPU処理は未実装・未起動。以下のStage1値未受領は当時の履歴。

2026-12-10、long_sequence_20261209の全102精度/差を受領し台帳§139/受領JSONへ保存。先頭見出し省略ブロックは直前コマンド順からT32acc16と整理。M3ED seed0共通train3/公開val2、同じE1 h蒸留/12層skip、625更新640k窓の案内条件。T32/T512d32/T512fullのh全体38.594/38.693/38.646%、Q1 27.884/28.000/27.951%、Q1履歴効果+.984/+.959/+.802pt。主比較full−d32は提供値でh全体−.048/Q1−.049、履歴効果−.105/−.157pt、全6群で履歴効果小。T32→d32のh微増+.099/+.116はz+.100/+.140とほぼ同幅。full Q1はz28.141>h27.951（提供h−z−.189）、全体h−z+.292は残る。名目BPTT延長の優位性未確認、単seed小差で有意悪化/一般的容量否定はしない。reset側の改善も履歴差縮小に含む。表示減算±.001ptは提供差を上書きせず保存。次は追加系列学習より保存済みStage1 loss/cosine/groupgrad/scaleと新モデル同自然ROI保持/退出を確認する候補。実遠距離勾配/内部c/新ROIは未測定、rawJSON/Stage1値未受領、新GPU起動なし。以下の精度未回収は当時の履歴。

2026-12-10、long_sequence_20261209の子「6 Semantic heads＋3同head resets」と親「Completed matched long-sequence study」の完了ログを受領。台帳§138/受領JSONへ保存。M3ED共通train3/公開val2、seed0、E1 Encoder＋LSTM（h蒸留）・12層後skip、T32acc16/T512d32/T512fullの3条件、案内予算各625更新/640,000窓。コード上はsmoke/本学習・実予算/初期値/同T512入力hash・6head/3reset・source/支持照合・親成功印保存後の正常終了。raw JSON/実数・精度/学習曲線/速度はまだ未受領なので改善の判定は保留。次は保存済み親summary.jsonから全体/Q1〜Q5のz/h_keep/h_reset/history_gain/h−z、同T512全勾配−勾配32の主比較を表示して回収する。再学習不要。自然ROI/動画は今回の完了範囲外。以下の実GPU未確認・未起動は当時の履歴。

2026-12-09、ユーザーの実行コマンド依頼に対しT512本学習〜Semanticを実装。`bash tools/run_long_sequence.sh --follow --gpus 0,1,2`、出力 `outputs/long_sequence_20261209/summary.json`。既存T32追加10,000更新済みsourceからfresh optimizerで、E1_b12_skip_long32_a16(T32/acc16)、long512_d32(T512/時間勾配32)、long512(T512全勾配)の3条件、全てE1 Encoder＋LSTM（h蒸留）・12層後skip。R1S1逐次＋ViTcheckpoint、1,024窓/update・625更新/640,000窓、smoke3後は共通元重みへ戻す。主比較512d32/fullはencoder512一括を維持しLSTM内だけcut変更（既存trainerのencoderまで分割する挙動は専用overrideで避ける）、実入力/時計hash一致・全3初期モデルhash一致・skip0を要求。FP16 scale128/growth10^9・cosine625/warmup6共通。T32比較にはRandom初期化/サンプリングも含む。Stage1後6個z/h新head＋3同h-head reset、全体/Q1〜5/h−z/履歴効果。CPU/GPU予約・ライブlog/工程限定ETA/JST、旧結果保全。詳細docs/long_sequence_study.md・台帳§137。新実GPU・精度は未実測、サーバーはまだ未起動。旧probe再実行は不要。

2026-12-09、VRAM探索全体完了ログを受領（PID3256672、CPU63passed/18subtests/14.54秒、旧測定15件再利用）。`outputs/sequence_memory_probe_20261209_streamfix/summary.json`、M3ED共通train3・seed0・FP16・同じT32最終skip E1 h蒸留の少数更新probe。最終はjoined成功T64/OOM80/peak26.00・26.49GiB、separate成功128/OOM144/26.25・26.51、checkpoint_separate成功592/OOM608/29.54・31.04（allocated・reserved）。3方式とも16窓刻みの観測境界で親正常終了。台帳§136/受領JSONへ保存。生JSON/hashの直接再照合やGPU速度/窓幅は未受領。T592は限界付近のため本学習候補は逐次＋ViT checkpointのT512（旧peak25.59/28.16）。採用確定・新規実装・GPU本学習は未実施。probeは長系列本学習/新Semantic精度ではなく、2T窓/updateなのでT32→512で同じ更新数なら入力16倍。次の比較は入力予算/更新数/LR schedule/detach対照を明示して設計する。完了済みprobeの再起動不要。以下の途中/未完了は当時の履歴。

2026-12-09 21:11 JST途中ログ受領。新tagstreamfix/PID3251829はCPU63passed・18subtests/14.52秒→旧各profile5件（計15件）再利用→新round915e...でGPU0 separateT160とGPU1 checkpointT1024へ進んだ。T160は明示CUDA OOMとして正常保存され、separate境界は成功128/OOM160、次候補144。checkpointT1024は旧loader例外を通過しGPU計算開始phaseへ到達したが更新成功/最終成否は未確認。joined成功64/OOM80、checkpoint成功512は旧結果を維持。T160のcompletedはOOM記録完了の意味。冒頭に混ざる20:54旧round2e...の例外を修正後の再発としない。親はround単位なのでT144はT1024試行終了後に開始予定で、GPU0が待つことだけで停止と判断しない。停止/再起動不要、`bash tools/probe_sequence_memory.sh --watch --tag 20261209_streamfix` で確認。台帳§135・受領JSON/log。全体完了・新精度・T1024収容成功はまだ未確認。以下の未再開記述は当時の履歴。

2026-12-09、VRAM探索の途中ログを受領。`joined`成功T64/OOM80（peak allocated/reserved26.00/26.49GiB）、`separate`成功128/OOM192（26.25/26.51）、`checkpoint_separate`成功512/OOM未観測（25.59/28.16）。T160成否未確認。T1024はsmall_loopのfullclip数が2未満で、sourceのStream2分割を固定したこちらの実装が `segments()` ValueErrorを起こし、forward/backward前に親全体停止。T1024をCUDA OOMへ分類しない。台帳§134と受領JSON/logを保存。修正は同じTで全profile共通の2→1分割fallback、入力が真に足りない場合はunsupportedとし、旧成功/明示OOMだけhash/固定旧実装92f22b3/同じsource・データ/同じ実入力契約を確認して新tagへ読み取り再利用する。再開は `bash tools/probe_sequence_memory.sh --follow --gpus 0,1,2 --tag 20261209_streamfix --reuse-from /home/iASL/Arata_repo/EventState/outputs/sequence_memory_probe_20261209`。旧成果物は不変、T160/T1024は未完了なら新attempt。出力 `outputs/sequence_memory_probe_20261209_streamfix/summary.json`。新実GPU値はまだ未確認、本学習/Semanticは自動起動しない。以下の「実GPU未測定」は初回実装時点の履歴。

2026-12-09、ユーザーの「行けるだけ試したい」を受け、長系列Stage1のVRAM探索を実装。`bash tools/probe_sequence_memory.sh --follow --gpus 0,1,2` でサーバーCPU数値/プロセス回収テスト後、M3ED共通train3・seed0・FP16、既存T32最終skip E1重みから通常joined／R/S逐次／逐次＋ViT checkpointを空きGPU最大3枚へ並列配布する。T32→64→128→256→512→1024、明示CUDA OOM後は16窓刻みで境界探索。各trialはsource strict model-only load/fresh optimizer/state、T内detachなし、native Stage1 forward/backward/実AdamW成功3更新（最大12試行）まで測る。同じTのR/S入力tensor/教師hashも方式間照合。通常数値/データ異常とtimeout/hostOOMは容量上限にしない。試行30分timeout・自分の子プロセス群だけ回収、partial/元成果物は保持。ログ/現試行実測ETA/JST表示、adaptive探索全体ETAは未確定。出力 `outputs/sequence_memory_probe_20261209/summary.json`。詳細 `docs/sequence_memory_probe.md`、台帳§133。実サーバーTorch/CUDA測定・精度学習は未実施で、今回のコマンドは本学習/Semanticを自動起動しない。下の「VRAM相談・未実装」は検討当時の記録。

2026-12-09、ユーザーがseq len延長とVRAM限界を相談。V10032GB×3だがT32の実測ピークは未受領で、T32を上限とは判断しない。現在のStage1はjoined R1S1でT32=64窓同時、T64=128窓同時・128窓/updateになる。一方、直近Semantic jointFTはR/Sを順にbackwardしておりT32の主activationは32窓分で、両者を同じメモリ基準にしない。Stage1をR/S逐次backwardへ変えればT64のencoder同時入力は64窓となり旧T32 joinedと同数になるが、cuDNN/workspaceや精度差を含めVRAM同一は保証しない。入力予算も変わるため新比較設計が必要。encoderも更新する長系列にはViT activation checkpointingが候補、単なるforward小分けでは保存graph総量は減りにくい。encoder固定・限定zを小分け抽出ならT128等へ伸ばす余地が大きいが、LSTM BPTTメモリ自体は増える。次は同じ精度/lossのT32/64/128をbackwardとAdamW更新まで含むsmokeでpeak allocated/reserved・時間計測する案。重い測定はサーバーだけ、実装・GPU起動は未実施。

2026-12-09、ユーザーがGPUは空いており次の実験を検討したいと発言。実装・起動指示ではなく相談として扱う。候補はCPUで保存済みROI時間別/CE/α回収、GPU0で元T32 checkpoint/headを新FTと同じ精度経路で評価して学習前対照を補い、GPU1/2で少数train clip・同じ5秒入力/末尾CEの「全区間勾配接続」と「32窓detach＋状態値継承」を比較する保持能力対照。encoder/head/αは固定、native LSTMセル＋output_projectionだけ学習、限定clip z抽出でencoder計算/逆伝播負担を抑える案。1秒試験は実装/VRAM校正に使い主比較にしない。少数train clipには車保持だけでなく車なし/退出を含め、未使用train clipとprefix reset対照で場所/classprior暗記・偽残存を確認する。既知val失敗ROIは学習/条件選択へ戻さない。まず同じ更新数・入力・初期値・教師にそろえ、100/300/1,000更新等の共通checkpointでfit/保持/退出を見る予算案。時間・VRAM・適したtrain区間の存在は未確認。条件名は仮称、採用確定・新規実装・GPU起動はまだ行っていない。詳細 `docs/scale_event_distillation.md` 冒頭。

2026-12-09、ユーザーが「LSTMの長期記憶が完全否定されそう」と懸念。今回の否定範囲を、現行のRGB蒸留済みT32・最終skip・CE追加1,000更新では保持学習の主評価上の優位性が得られない、までと整理する。LSTM構造一般の容量、現在の学習で獲得した保持、下流読出しの有用性は分ける。Stream状態値はclip間継承するが勾配は32窓でdetach（40ms窓なら約1.28秒）し、10–20秒後の誤差は最初の観測へ直接戻らない。ただしRVTも短いBPTTで学び、原論文§5では無イベント中の保持と減衰を両方示すため、短い勾配範囲だけを失敗原因へ確定しない。既存自然ROI診断の回収を優先する。将来の小規模な能力対照案として、encoderと既存h-headを固定しLSTMだけへ1秒/5秒遅延の保持誤差を勾配接続して、train内の少数clipにfitできるかを検証する案を記録。正しいprefix/reset・車なし/退出・未使用trainclip対照を含め、valの既知失敗ROIを学習/選択へ戻さない。これは提案のみで未採用・未実装・未起動、長BPTTの実VRAM/速度も未測定。詳細 `docs/scale_event_distillation.md` 冒頭。

2026-12-09、FP32共同微調整の全体/Q1〜Q5・3readout・2差の計30値を受領し、台帳§132と `docs/evaluation_records/20261209_semantic_joint_semantic_received.json` に保存。M3ED seed0・E1 Encoder＋LSTM（h蒸留）・12層後スキップ、出力 `outputs/semantic_joint_20261209_fp32/summary.json`。keep学習連続は全体37.654/Q1 26.450%、同head毎窓reset37.552/26.365%、reset学習毎窓reset38.209/27.250%。提供された履歴差+0.101/+0.084pt、主比較−0.555/−0.801ptで、この設定の保持学習の優位性は未確認。同じreset推論でもkeep学習側が表示値差で全体−0.657/Q1−0.885pt、全6群で低いが、keep学習にとってresetは状態分布が変わるため原因を空間表現劣化へ限定しない。各スコア/差は独立丸めで±0.001pt差を上書きしない。旧T32凍結38.641/27.999%とはbackbone評価精度が異なり、厳密な学習前後差ではない。実予算表示・CE/勾配/α・自然ROI時間別値・rawJSONはまだ未受領。次は新学習より、保存済み自然2区間（特に前方車ROIの5–20秒）の車recall/車→道路・recovery FPを旧同FP32レビューと比べ、train CE・勾配・αを確認する。今回の結果だけでLSTM/RGB蒸留一般の限界や同一物体保持の成否までは結論しない。

2026-12-09、ユーザーからFP32共同微調整の最終 `Completed matched Semantic joint fine-tuning: .../outputs/semantic_joint_20261209_fp32/summary.json` を受領。現行親フローでは両smoke・両本学習・両全val/自然区間評価・入力/ラベル/初期値/予算hash照合・評価支持照合・summaryと親成功印保存の後だけ出るため、全工程正常終了のログとして台帳§131へ記録した。`E1_b12_skip_semft_keep` E1 Encoder＋LSTM（h蒸留）・12層後スキップ・Semantic共同微調整（履歴保持）と同`_reset`毎窓リセット、M3ED共通train3/公開val2、seed0、案内予算は各1,000更新/64,000窓。実予算・精度のraw JSONはまだ未受領。keep評価は `evaluation/keep/attempt-1a96cd3b41cd40fa924de4fd57c42b7d/report.json`。cuDNN修正後のGPU学習・評価は完了ログに到達したが、改善/記憶保持成功はまだ判定しない。次はsummaryから全体/Q1〜Q5のkeep学習・連続、同head毎窓reset、reset学習・毎窓reset、2種類の差と自然ROI時間別結果を回収する。完了済み学習は再実行しない。受領記録 `docs/evaluation_records/20261209_semantic_joint_completion_received.json`。

2026-12-09、SHA修正後のkeep smokeはRandom branchのloss.backwardで `cudnn RNN backward can only be called in training mode` と停止した子ログを受領（dispatch `smoke-65c33ea0dffc4181af53b4658404ebdd`）。原因はmodel.evalで実nn.LSTMもevalとなりcuDNN逆伝播用reserveが作られなかったこと。encoder/headのdropout無効を保ち、実LSTM leafだけtrain mode（dropout0検査）へ修正。併せて記録済みV100構成に合わせ既定FP32とし、両armでskipなし同予算を維持（今回BF16起動エラーだったという意味ではない）。実PatchwiseLSTM CPU2case/CUDA1case追加、親にも失敗子ログ末尾60行を自動表示。旧plan保存済みなので修正後は新tagで `bash tools/run_semantic_joint.sh --follow --gpus 0,1,2 --precision fp32 --tag 20261209_fp32`。各1,000更新×64窓、旧ログ/partialは保持。台帳§130と受領JSON参照。本学習/評価は未到達、修正後の実サーバー通過は未確認。

2026-12-09、Semantic共同微調整の初回起動ログ（PID3157106）を受領。`build_plan→verify_plan_files` で活動量manifestのSHA照合が停止し、CPU数値テスト・smoke・GPU学習は開始前。原因は `ActivityIndex.identity.manifest_sha256`（canonical JSON内容のSHA）を、rawファイルのSHAと比較したこちらの実装不具合。活動manifestのraw SHAは完了済みSemanticのdata_snapshotsから取得して照合し、canonical identityは別fieldで保持して両方を検証するよう修正。検査を無効化したりmanifest/重みを書き換えたりしていない。台帳§129、`docs/evaluation_records/20261209_semantic_joint_preflight_failure_received.json` に記録。今回の停止はplan/worker出力保存より前なので、この起動だけなら削除やkill、新tagは不要、修正同期後に同じ `bash tools/run_semantic_joint.sh --follow --gpus 0,1,2` を再実行する。修正後の実サーバー再起動は未確認。

2026-12-09、ユーザー依頼でM3ED Semantic CEをencoder＋LSTM＋headへ戻す共同微調整を実装。`bash tools/run_semantic_joint.sh --follow --gpus 0,1,2` でサーバーCPU数値テスト→2条件smoke各3更新→同じT32初期重み/headへ戻して各1,000更新→公開val2全native評価と既知自然区間診断→予算/支持hash照合まで一括。`E1_b12_skip_semft_keep` E1 Encoder＋LSTM（h蒸留）・12層後スキップ・Semantic共同微調整（履歴保持）と、同`_reset`毎窓リセットを比較。共通train3だけ、T32 Random1+Stream1/64窓、seed0、LR encoder/LSTM1e-5/head1e-4、CEのみ、BF16・skipなし。両条件の実入力tensor/ラベル/スケジュール/初期値hashと成功更新数・試行数・実入力数の一致を要求。未ラベル窓もforward、keepはStream連続carryとclip境界detach、resetは毎窓None。dropout無効のeval modeで勾配有効、全3groupに勾配/初回更新量を確認。headは既存hを共通初期化、fixed finalでval選択しない。keep-trainedはcontinuous/毎窓resetと自然onset-reset、reset-trainedは毎窓reset主評価。全体・Q1〜Q5・car誤分類・自然区間/ROI・非car上carFPを保存。ログ `outputs/semantic_joint_20261209.log`、集計 `outputs/semantic_joint_20261209/summary.json`。現在工程の実測ETA/JSTを表示、未計測後工程は分ける。成功済み工程はhash照合して再利用、partialは保全しfresh attemptで初期値から実行。詳細 `docs/semantic_joint_finetuning.md`。タスク適応であり汎用凍結probeと区別。Macでは軽量検証のみ、実GPU・新精度・速度は未測定、学習はまだ起動していない。

2026-12-09、`~/Downloads/sequence_branch_attribution_20261209/` の完成結果を受領。台帳§127、`docs/sequence_branch_analysis_20261209.md`、受領JSONと再集計scriptへ保存。M3ED・seed0・E1 Encoder＋LSTM（h蒸留）・12層後1個スキップT16/T32、共通train3で学習済みの重み/headを公開val2の既知区間で再利用、新規学習0。親/両run完了、8成果物hash、2,517入力の時計を照合し、元retention hとの全8予測系列の不一致0、native h同一性と低精度補正込み再構成誤差0。UCity固定posthoc ROIのT32は1–5秒z−0.961/αu+3.326で再帰枝が補うが、5–10秒z−11.665/αu−1.214、10–20秒−11.470/−1.393となり、両枝が道路支持。車recall1.489/1.686%。20–30秒はαu+0.958でもz−4.251を補えない。5–20秒はαu+bias平均も負で、zを抑えるだけを解決策とはしない。5–40秒のROI αu保持−開始reset平均差はT16約−1.2e−8/T32−1.6e−7 logit。uは現在入力と過去を含む再帰出力で、内部cの記憶消失は未測定。Rittenhouseは再帰枝の車支持が正で、全場面の悪影響には一般化しない。次候補は再帰枝が低活動中にタスクへ有用な出力を出す学習、同構造・等予算の履歴あり/reset Semantic共同微調整や保持・更新・読出しの介入。改善保証・新規実装・学習起動はない。以下の実装時点の「GPU実行待ち」は今回の受領結果で更新された。

2026-12-09、ユーザー依頼で同じh用headによるz／αu寄与診断を実装。`E1_b12_skip_seq16`／`E1_b12_skip_seq32`、共通E1 Encoder＋LSTM（h蒸留）・12層後スキップの既存headと完了済みretention区間を再利用する。native uを残差加算前に取得し、車−道路logitのz・αu・bias・FP32基準・特徴FP16丸め差・AMP差・実評価を分解、全11クラス再構成と実argmaxを検証。keep／開始1回reset、全有効画素／参照car／UCity固定ROI有効／ROI carを別集計し、同一h-head内の寄与を動画・signed graph・CSV・JSON・token格子HDF5へ保存。元reviewの時計・GTはhard照合、実h予測との差は報告する。新規学習0、2系列を空きGPU最大2枚へ並列。サーバー同期後 `bash tools/run_sequence_branch_attribution.sh --follow --gpus 0,1,2`、別端末は `--watch`。出力 `outputs/sequence_branch_attribution_20261209/index.html`、ログ同名 `.log`、工程別実測ETA/JSTを表示。既存成果物/失敗partialは保全する。手順 `docs/sequence_branch_attribution.md`。Macは軽量・合成UIの実ブラウザ確認のみ。16件のserver CPU数値/媒体テストは起動時自動実行で、実GPU値・新動画はまだ生成していない。uは現在も含む再帰出力で内部cや純過去記憶とは区別する。

2026-12-09、ユーザーが改善見込みを相談。Semantic共同微調整は有用な切分け候補だが、z依存を強めるだけでも平均精度が上がり得るため保持改善は保証しない、と明確化。追加学習前の診断候補は同じh用linear headで車対道路logitへのz枝／αu枝の寄与を時間分解すること（biasとFP16丸め誤差は別、uは内部cではない）。受領HDF5はクラス予測だけなので追加サーバー推論が必要で、未実装・未起動。必要なら開始時の片枝固定は変化の寄与の診断として使い、実用方策とは扱わない。その後の同構造・等予算の履歴あり／reset共同微調整は、保持側絶対精度と退出後更新を主判定とする。詳細は `docs/scale_event_distillation.md` 冒頭。

2026-12-09、ユーザーから `~/Downloads/sequence_retention_review_20261209/` を受領し、親・2run成功、8成果物hash、native時計とreset各1回、全2,517入力を照合。台帳§126と `docs/sequence_retention_analysis_20261209.md` に保存。M3ED seed0・E1 Encoder＋LSTM（h蒸留）・12層後1個スキップT16/T32、既存重みとz/h headの再推論で新規学習0。UCityは開始0–1秒h車IoU約80%→5–10秒T16 13.942/T32 14.276%、T32車GTの53.010%を道路へ誤分類。車体内部のposthoc固定60×60 ROIは5–40秒の315万画素が全て疑似GT carだが、5–10秒h車recallは0.834/1.489%、道路誤分類99.166/98.511%。ROIのkeep/reset画素差はT16 +0.88/T32 +0.72秒を最後に消える。出力の一致で内部state忘却とは区別。Q1区間全体車IoUはUCity z25.766/26.374、h25.503/26.059、reset25.507/26.061%。Rittenhouseはh37.935/39.014、reset37.618/38.650で序盤に小さい履歴効果。T32差はzにもあり保持問題は解消していない。実学習予算も両条件成功10,000、試行10,001、AMP skip1、入力640,064で一致を新確認。原重み本体は未転送、疑似GT・2区間・posthoc ROI・非追跡の留保を残す。次は状態の保持更新と読み出し混合の切分け、または既提案のSemantic共同微調整＋同予算reset学習対照。新規学習は未実装・未起動。

2026-12-09、RVTと現行モデルの記憶学習を一次論文・公式コードで比較。主な違いは検出損失で全体を学ぶRVTと、現在RGB DINO特徴への共同h蒸留後に凍結Semantic probeを学ぶ現行設定、複数解像度からの読出し、LSTMを迂回する現在入力の加算。RVTも無イベントが続くと記憶が減衰すると明記し、標準は位置別1×1相当LSTM。RVTのskip悪化は本projectの学習可能α付き残差と同一条件ではない。RGB蒸留一般の不可能性やPatchwiseの失敗は結論しない。次候補は既存自然区間診断の後、同じ共同蒸留済み重みからSemantic CEをencoder＋LSTM＋headへ返す小規模時系列微調整と、同構造・同予算の毎窓reset学習対照。RGB特徴整合を残す場合は両条件同一とし、汎用凍結probeとは別のタスク適応診断とする。旧DSEC Detection FTは改善しなかった事実も残す。詳細・一次資料は `docs/scale_event_distillation.md` 冒頭。新しい学習条件は提案のみで、実装・起動していない。

2026-12-09、ユーザーが自然低活動での認識崩れの診断に関心を示し、T16/T32の既知2区間レビューを実装。`E1_b12_skip_seq16`／`E1_b12_skip_seq32`、共通E1 Encoder＋LSTM（h蒸留）・12層後1個スキップの検証済みz/h headを再利用し、系列先頭から全入力を更新して、UCity50.64秒・Rittenhouse30.04秒のQ1＋前後5秒でz/h保持/開始時1回resetの6予測を3×3動画へ並べる。source head/checkpoint・T16 alias・native活動時計を再照合。活動量と車IoU/recall/車→道路/全クラスframe mIoUの両グラフからseekでき、CSV・1秒confusion集計JSON・無損失HDF5も保存する。固定ROIはGPU不要で再集計可能だが、instance GTや自動追跡はなく同一物体の保持時間とは主張しない。サーバー同期後 `bash tools/run_sequence_retention_review.sh --follow --gpus 0,1,2`、最大2系列をGPU別並列、新規学習0、出力 `outputs/sequence_retention_review_20261209/index.html`。実測工程ETA/JSTを表示し、未計測の全体終了は区別する。失敗partial保全・成功時だけatomic publish。手順は `docs/sequence_retention_review.md`。Macの軽量検証・合成UIでの実ブラウザseek確認のみで、実GPU・新動画・自然区間の新数値は未実行。旧動画PNGは新モデルの結果と混同しない。

2026-12-09、系列長3条件の全体・Q1〜Q5・z/h/reset全90値を受領し、台帳§125と `docs/evaluation_records/20261209_sequence_length_semantic_received.json` に保存。T16／T32-detach16／T32 fullのh全体は38.563／38.595／38.641%、Q1は27.879／27.938／27.999%。同じ32窓の勾配接続によるh差は全体+0.046／Q1+0.061pt、zも+0.046／+0.040pt。報告された履歴差の増加は全体+0.009／Q1+0.019pt、全体h−zは0.312→0.311ptで増えず、Q1は全3条件h<z。今回の単seed・追加1万更新・16→32窓では記憶による明確な精度向上は示せなかった。表示スコアと差は独立丸めで、±0.001ptのずれを上書きしない。T16再利用値は前回mem_baseと完全一致。実AMP skip/入力数・Stage 1 loss・VRAM/速度は未回収。次の提案は長さの大規模sweepより、T16/T32 fullの同じ自然低活動区間でz/h保持/開始時1回resetを経過時間別に見て、保持・更新・読み出しの崩れを絞ること。新規学習・推論・構造変更は今回行っていない。

2026-12-09、ユーザーから `Completed 6 sequence-length Semantic heads (2 reused)` と `Completed sequence-length study` の両正常終了ログを受領。M3EDの16窓／32窓・16窓detach／32窓・clip境界detachの3条件は、smoke・追加Stage 1・z/h Semantic6件（既存対照2件再利用）・各hの同一head毎窓resetと最終照合まで完了した。seed0、元99,999更新から各追加10,000成功更新、Stage 1 train3／Semantic公開val2。集計は `outputs/stage2_sequence_length_semantic_20261208/summary.json`。数値はまだ未受領で、長い勾配範囲の効果は未判定。台帳§124と `docs/evaluation_records/20261209_sequence_length_completion_received.json` に記録。次はsummaryから全体・Q1〜Q5のz/h/reset/h−zと保持−reset、T32−T32_detach16を回収する。サーバーraw JSON・hash・完了印をこちらから直接再取得したわけではない。自然低活動開始時1回reset・同一物体追跡は今回のpipeline範囲外。

2026-12-08、ユーザー依頼によりM3EDの16/32窓比較を実装。条件は `E1_b12_skip_seq16` 通常対照／`E1_b12_skip_seq32_d16` 32窓・16窓ごとdetach／`E1_b12_skip_seq32` 32窓・途中detachなし。全行E1 Encoder＋LSTM（h蒸留）・12層後1個スキップ、元99,999更新重みからmodel-only・fresh optimizer/scheduler/状態、smoke99→各追加10,000更新、64窓/update・mask/Crossなし。既存mem_baseのStage 1とz/h Semantic・h resetは元artifactとhash・設定・比較supportを照合して再利用し、通れば新規学習はStage 1の2条件とz/h4件＋h reset2件。未存在だけ新規対照へfallbackし、途中・異条件・破損は保全して停止する。サーバー同期後 `bash tools/run_sequence_length.sh --follow --gpus 0,1,2` で全工程実行、別端末は `--watch`。新規Stage 1はGPUごと並列、workerログとJST ETAは今回の実測から更新する。結果は `outputs/stage2_sequence_length_semantic_20261208/summary.json`、親ログ `outputs/sequence_length_20261208.log`。手順・再利用・失敗時の新tagは `docs/sequence_length_study.md`。自然低活動開始時1回resetや同一物体追跡は今回の自動評価には含めない。Macは軽量検証のみ、実GPU・VRAM・速度・新精度は未測定。学習は起動していない。

2026-12-08、ユーザーはmask・損失の工夫からいったん離れ、sequence lengthを延ばす次の比較を相談。新たな候補はM3ED・E1_b12_skip E1 Encoder＋LSTM（h蒸留）・12層後1個スキップを固定し、通常の共同RGB蒸留、mask/CrossなしでT16（Random2＋Stream2）／T32・16窓detach（1＋1）／T32・途中detachなし（1＋1）を比べること。いずれも64入力窓/update・accumulation1、同じ元99,999更新重みから同じ追加10,000更新とLR/schedulerにそろえる案。既存mem_baseのT16対照は元重み・設定・予算の照合が通れば再利用し、新規Stage 1は2条件で済む。Streamの状態値は既にclip間継承するため、主に勾配範囲の検証。T16対T32は独立clip数・同時Stream数も変わるが、T32の2条件は同じ入力条件で16窓境界を越える勾配の効果を調べられる。VRAM・速度はsmoke実測が必要。T64は最小joined batchでも128入力窓/updateになるため別途予算設計する。40ms窓ならT16約0.64秒／T32約1.28秒で、数秒以上の信号待ちの直接学習にはまだ短い。全体・Q1〜Q5・z/h・同一h-head reset差に加え、自然低活動開始時1回resetと経過時間別評価を候補とする。既存warm-start/launcherは長さ・batch変更を制限するため対応実装が必要。詳細は `docs/scale_event_distillation.md` 冒頭。設定は提案段階で、採用確定・新規実装・学習起動は未実施。以前のclean教師整合診断は補助候補として残し、長さ比較の前提にはしない。

2026-12-08、4条件のStage 1診断値を受領し、台帳§123と `docs/evaluation_records/20261208_memory_ablation_training_diagnostics_received.json` に保存。full終盤1,000更新内の50点平均の基本lossは通常0.0608278／mask0.0633649／Cross0.0609235／両方0.0634584、h射影後教師cosineは0.979724／0.978879／0.979693／0.978846。Cross係数込み勾配norm比はsmoke99点だけの中央値7.333%／7.606%、p95 8.200%／9.015%で、射影特徴空間の診断。full後半の比・パラメータ勾配・方向は未測定。mask2条件の率は同じで、clip50.2994%・空間12.509%（適用clip内換算約24.87%）・prefix適格88.2945%・全時空間3.12724%と設定に整合。未適用・Cross勾配ゼロの強い兆候はない。mask有効時lossは入力難度が異なり、clean表現悪化の証拠に単独利用しない。基本cos1＋正規化MSE1は概ね3(1−cos)なのでloss/cosを独立2証拠に数えない。次の提案は共通train内の固定短clip・同じ履歴条件で全4モデルをmask無効にして教師整合を比較し、必要なら同じmaskでの対評価・領域分解、その後に通常vs maskの自然低活動の同一物体をz/h/onset-resetで比較すること。追加GPU処理・学習は今回行っていない。

2026-12-08、M3EDの観測後mask×Cross全4条件の全体・Q1〜Q5・z/h・毎窓reset差を受領し、台帳§122と `docs/evaluation_records/20261208_memory_ablation_semantic_received.json` に保存。通常hは全体38.563/Q1 27.879%、maskは38.106/27.215（−0.457/−0.664pt）、Crossは38.575/27.910（+0.012/+0.031pt）、両方は38.104/27.219（−0.459/−0.660pt）。maskのQ1履歴差は0.878→1.125ptへ広がるが、保持−0.664pt・reset−0.911ptと両方悪化したためで、認識回復や記憶向上とは解釈しない。全4条件Q1でh<z、Q4/Q5の履歴差は負。zもmaskで全体−0.216/Q1−0.713ptへ低下し、問題をh読み出しだけへ限定しない。今回の追加1万更新・mask設定・Cross4・seed0では採用を支持する精度向上は未確認。次の提案は新学習条件を増やす前にStage 1基本h損失／教師cosine／項別勾配／mask実適用率を回収し、通常とmaskの2モデルで同じ自然低活動区間をz/h保持/開始時1回resetで比較すること。追加学習・推論は今回行っていない。

2026-12-08、ユーザーから前夜のM3ED mask×Cross比較の `Completed 8 memory-study Semantic jobs` と `Completed mask/Cross study` の両正常終了ログを受領。既定4条件（通常／観測後mask／Cross／両方）はsmoke各99更新・同じ元重みから各追加10,000更新・z/h Semantic8件・同一h-head毎窓reset4件まで全工程終了。最後の `m3ed_E1_b12_skip_mem_mask_cross_h` E1 Encoder＋LSTM（h蒸留）・12層後スキップ・観測後mask＋Crossの履歴保持mIoUは38.104%。seed 0、M3ED公開val2、出力は `outputs/stage2_memory_ablation_semantic_20261207/summary.json`。4条件の全体・Q1〜Q5・z/h差・履歴差は未回収で、38.104%だけからmask/Crossの効果を判定しない。親完了印やraw JSON/hashの直接再照合は未実施。DSEC追加runと旧Intra/Cross全4損失比較の完了を意味しない。台帳§121に記録し、次はサーバーsummaryから比較値を回収する。

2026-12-07、ユーザーの実装依頼により、観測後mask有無×Cross有無の4条件を実装。既定M3ED、E1 Encoder＋LSTM（h蒸留）・12層後1個スキップの既存99,999更新重みを同じSHAでmodel-only初期化し、optimizer/scheduler/状態は新規、smoke99→各追加10,000更新→z/h Semantic8件と同じh-headの毎窓resetを一括実行する。局所maskは学生だけに適用し、前半観測→後半4窓欠測→末尾1窓回復、clip確率0.5・空間25%目標、全teacher tokenの基本損失重みは全条件で固定。smokeでmask実適用・有限loss/grad・Cross稼働を検証してから進む。独立GPUへ並列、workerログ＋JST ETA、完了済み再照合、成功専用cacheのみ解放。サーバー同期後 `bash tools/run_memory_ablation.sh --follow --gpus 0,1,2`。結果は `outputs/stage2_memory_ablation_semantic_20261207/summary.json`、ログは `outputs/memory_ablation_20261207.log`。初期の見積可能分は3 GPU約9.5時間＋未計測の履歴reset等で、実測から更新する。途中のStage 1は保全して停止し、失敗後は別tagで新しい試行を作る。手順と制約は `docs/memory_ablation.md`。Macは軽量・構文検証のみ、実GPU数値と新スコアはサーバー起動時の確認待ち。

2026-12-07、mask・損失条件も学習すべきか相談を受け、構造固定でmask有無×関係損失1種類有無の4条件をM3EDで予備比較する案を追加。基本h蒸留の重みを固定し、maskと欠測領域の追加損失重みを同時変更しない。Crossは最初の候補で、現projectでの最良確認済みではない。既存の基本／Intra／Cross／両方を先に比較し、基本と選んだ損失へmaskを加える計6条件の順序も候補。既存関係損失のサーバー起動・完了結果は未確認、局所・観測後maskは未実装。いずれも提案段階で新しい学習・実装・起動は未実施。詳細は `docs/scale_event_distillation.md` 冒頭。

2026-12-07、ユーザーは「時系列層が記憶を担い、その記憶が下流精度を改善する形」を目標として再確認。次の提案は共同RGB h蒸留・現行8/16窓・最終層1個スキップを保ち、観測前半→後半2〜4窓程度の局所欠測→回復を通常学習に混ぜること。教師は現在RGB、観測済み欠測領域に正の追加整合損失、encoderも共同更新する。M3EDで同じ既存重みから等予算の継続学習A通常／B観測後欠測／C同欠測で毎窓resetを最初の比較候補とし、全体・Q1〜Q5・z/hに加え、自然低活動の同一物体を同一h-headで保持／開始時1回resetして経過時間別に測る。絶対精度の改善と退出後の偽残存抑制を重視し、差分だけの拡大を目的にしない。長時間BPTTやencoder凍結は前提にしない。必要なら次にh/cの保持更新経路と読み出しを分け、位置ずれが主因なら対応付けを検討。現行dropoutは局所maskではなくjoinedで拒否されるため追加実装が必要。詳細は `docs/scale_event_distillation.md` 冒頭。提案段階で、条件採用・追加学習の起動・新規コード実装は未実施。

2026-12-07、encoder-only z Semantic全8件の全体・Q1〜Q5・E0/z差・自条件h差を受領し、台帳§120と `docs/evaluation_records/20261207_encoder_only_semantic_received.json` へ保存。M3EDは4条件ともzだけでE0比全体+1.124〜+2.098、Q1+2.070〜+3.003pt。E1 PatchwiseのQ1はE0/z25.401→E1/z28.404→既存E1/h約29.109%で、改善の多くが推論時の履歴なしでも残る。ConvLSTMのz全体38.818%が今回のz4条件中最高で自h比+0.217pt。DSECではzのE0差は全体−0.417〜+0.073ptにとどまり、全4条件でhがzより全体・Q1とも高い。コード上E0/E1のmixed＋joined sampling・AdamW・学習予算は統一されており、sampling差を原因にしない。追加容量・蒸留枝・勾配経路・射影初期値・BPTTは設計上変わるため、学習時の記憶だけが改善原因とは未証明。別headのz/h差を同一headのreset差と混ぜず、単seed・疑似ラベル・raw hash未回収の留保を残す。次候補はM3EDの同一低活動区間でE0/z・E1/z・E1/hの出力を比較し、長期保持は開始時1回reset・同一物体の経過時間別精度で検証すること。新規動画生成・追加学習は今回行っていない。

2026-12-07、ユーザーから `Completed 8 encoder-only Semantic jobs: /home/iASL/Arata_repo/EventState/outputs/stage2_encoder_only_semantic_20261206/summary.json` の正常終了ログを受領。E1 Patchwise／E1 ConvLSTM／E2／E1_b12_skip×DSEC・M3EDのz専用Semantic計8件は完了。最後のM3ED E1_b12_skip（E1 Encoder＋LSTM、h蒸留、12層後1個スキップ、推論はencoderのみ）は全体mIoU=38.295%。seed 0、既存Stage 1を再利用し、今回のStage 1追加学習は0。全8件のスコア・Q1〜Q5・E0/zおよび自条件hとの差はsummaryから回収する。親の完了印・実ファイルの再hashはこちらから未確認で、関係損失・mask実験の完了を意味しない。記録は実験台帳§119。

2026-12-06、ユーザーが既存4条件のz用下流headを学習するコマンドを依頼し、DSEC・M3EDのencoder-only Semantic計8ジョブの一括実行を実装。対象はE1 Patchwise／E1 ConvLSTM／E2／b12skip、Stage 1は再利用して新規学習しない。cacheからhead・reportまで読み出しidentityを記録し、実際にLSTMを迂回する。起動はサーバー同期後 `bash tools/run_encoder_only_semantic.sh --follow 0,1,2`、出力は `outputs/stage2_encoder_only_semantic_20261206`、ログは `outputs/encoder_only_semantic_20261206.log`。空きGPUへ並列、完了済みheadを検証して再利用し、新規成功cacheだけ解放する。初期ETAはhの過去実測をproxyに3 GPU約5.2時間（待機・事前照合を除外）で、z完了実測から更新する。手順・制約は `docs/encoder_only_semantic.md`。ローカルは軽量検証のみで、実GPU・新スコアは未確認。

2026-12-06、ユーザーは旧実験を今回の結論の根拠にせず、現行共通Stage 1の下流をzで学習し直して再記録する方針を明示。まず最終層のみのE1 Patchwise／E1 ConvLSTM／E2／b12skipの4条件×2datasetのSemantic8ジョブ、Stage 1追加0という案で棚卸し。新Intra/Cross比較は4条件×2datasetのStage 1が8本・実装済みだが起動／完了未確認。tube maskは未実装。独立mask／tube各1設定を追加し、無mask対照をrelation baseと共用する案なら新規Stage 1合計12本、全z Semantic20件。新条件のh Semantic12件も揃えると計44評価・学習ジョブ（Stage 1 12＋Semantic32、smoke12は別）。maskの設定・対象範囲は提案で、サーバー確認前の未完了分の見積もり。現在のCLIにはz一括評価の対応追加が必要。具体的な数え方・全下流への拡張・DSEC内部refit数は `docs/scale_event_distillation.md` 冒頭。学習は起動していない。

2026-12-06、ユーザーが学習時のみLSTMを使ってhをRGB蒸留し、推論はzだけにする別案を提示。最終層後だけの現行E1は既にその学習経路を持つため、Stage 1を再学習せずz専用Semantic headを学習してE0／z、E1／hと現行splitで比較できる。hの教師一致がzの改善を保証するわけではなく、走行固有の記憶はz単独推論へ移らない。旧§27・30ではM3ED zがE0比+1.23926pt、DSEC Semanticは−0.12960ptで一律改善ではなかった（旧splitで現行値と混ぜない）。4段など途中LSTMありのzは既にmemory経由なので、この初期検証は最終12層後1個で行う。h用headや未学習z projectorを流用しない。関連一次資料はECCV2020のper-frame video segmentation（訓練時のみConvLSTMによる関係蒸留）。整理は `docs/scale_event_distillation.md` 冒頭、提案段階で新規評価・実装・起動は未実施。

2026-12-06、ユーザーがH100×4の長時間BPTT論文を同規模再現できないことと、RGB蒸留ではencoderも時系列と共同学習しないと予測不能な入力へ教師損失を課す懸念を指摘。前案の「encoder凍結＋長期BPTT」「長い勾配範囲の2×2を最初に実施」は基本推奨から外した。現行E1は既にencoder＋LSTM共同h蒸留・z損失0であり、この核を維持する。修正候補は現行の短いTBPTTとStream持越しのまま、観測prefix→短い低活動suffixを含む例で学習し、必要な過去がある例とcold startの予測不能例を分けて損失を設計すること。低活動だけで一律に損失を増やさない。保持／更新経路やGDN/KDAは共同蒸留で別途比較し、長時間BPTTを導入条件にしない。方針修正・限界は `docs/scale_event_distillation.md` 冒頭。未実装・未起動、実GPU資源の可否は未計測。

2026-12-06、信号待ちでの保持を改善する学習・損失・構造をユーザーと検討。現行はDSEC8窓／M3ED16窓でclip境界detach（状態値はStream内で継承）、現在RGB教師への通常蒸留、placementのdropout無効。次候補は観測prefix→低活動suffixを一続きに学ぶ課題と長い勾配範囲を固定1個スキップで比較し、その後に保持／更新ゲートやGDN/KDA系を比較すること。直接関連する2026-11-27プレプリント `The Role of Recurrent Memory in Event-Based Vision` を本文確認し、凍結空間特徴上の再帰とGen1 60秒／1Mpx30秒の勾配範囲、低イベント物体評価を確認。ただしRGB蒸留Semanticへの効果・勾配範囲だけの因果的改善は未検証。一次資料・コード監査・実験候補は `docs/scale_event_distillation.md` 冒頭へ保存。方針は提案段階、未実装・未起動。Macで重い実験は行っていない。

2026-12-06、最終層1個／4段スキップの学習後αを受領。DSECは1個α12=−0.66966021、4段α3/6/9/12=−0.53245300/−1.01868987/+1.33828747/−0.35726804。M3EDは1個α12=−0.91535193、4段=−0.54464602/−0.96362239/+1.49708533/−0.58202916。両方で4段の符号は−/−/+/−。αの負値や1超は無制約な実装上正常で、出力線形射影との符号・スケールの交換が可能なため、αだけで記憶の良否・寄与の大小・保持時間は決まらない。seed 0、出力先・全精度の値・解釈を台帳§118と `docs/evaluation_records/20261206_skip_alpha_received.json` に保存。次候補は加算枝と元特徴のnorm比・方向、層別状態リセット、低活動開始時1回リセット。新しい学習・推論は未実施。

2026-12-06、12層後1個スキップと4段スキップのQ1履歴保持・毎窓リセットを受領。DSECは1個56.615→55.651%（保持効果+0.964pt）、4段57.633→55.046%（+2.586pt）、履歴効果の差+1.622pt。M3EDは1個27.845→26.815%（+1.030pt）、4段29.679→28.064%（+1.615pt）、差+0.585pt。両方で4段の履歴効果が大きい。DSECはリセット時に4段が低く保持時に順位逆転、M3EDはリセット時も4段が+1.249pt高いため、構成差全てを記憶の増強とは説明しない。Q1回収は完了。長期保持や信号待ち改善は未証明で、次候補は4段で低活動開始時1回リセット・同一物体の経過時間別評価。seed 0、出力先 `outputs/stage2_final_skip_semantic_20261128`、全受領値・丸め差は台帳§117と `docs/evaluation_records/20261206_skip_q1_history_received.json`。従来E1（スキップなし）の現行Q1毎窓リセットは引き続き未確認。

2026-12-06、ユーザーは「信号待ち時の精度は定性的に見ても良くない」と課題を再確認。全体やQ1の小幅な改善だけで低活動時の認識が十分になったと解釈しない。今回の発言では対象モデル・系列・時刻は未指定で、新しい4段スキップの動画を目視確認済みとは扱わない。まずQ1の履歴保持−毎窓リセット差を1段と4段で比較する。保存済みなのは `stage2_final_skip_semantic_20261128` の `E1_b12_skip` と `E1_b3_6_9_12_skip`。従来のスキップなし `E1`（M3ED Q1 29.109%）の現行split/Q1毎窓リセット結果は未確認で、12層後スキップへ黙って置き換えない。

2026-12-06、ユーザーはスキップ接続による改善を成果と認めつつ、研究の主眼を自然な低活動時の大幅な認識改善に置く方針を再確認。M3ED Q1の既存12層後E1 29.109%→4段スキップ29.68%（約+0.57ポイント）では十分でなく、50%程度への改善を目標感として挙げた。段数増加と容量増加の効果は未分離。まず保存済みJSONからQ1の連続−毎窓リセット差を回収し、その後の候補として4段スキップの低活動開始時1回リセット・同一物体の経過時間別評価、同等容量の非時系列対照を検討する。新規評価・学習は未実行。Q1は画面全体の活動率による群で、物体単位の無イベント時間とは異なる。SemanticのmIoUとDetectionのmAPを混同せず、現在のmIoUを空間表現能力の上限と扱わない。

2026-12-06、スキップ配置比較の3群全14/14件と全完了印True、全体・Q1〜Q5と12件の履歴差を受領。4段スキップE1_b3_6_9_12_skip（E1 Encoder＋LSTM、h蒸留）が両データセットで今回最高、DSEC61.828%、M3ED39.855%。既存12層後E1比+1.345／+1.154ポイント、同位置4段直接接続比+10.838／+10.336ポイント。4段の履歴保持効果も最大で+2.049／+1.400ポイント。DSECでは4段と12層後スキップの順位が毎窓リセット時に反転する。全受領値・丸め精度・出力先を実験台帳§116と `docs/evaluation_records/20261206_skip_placement_semantic_received.json` に保存。単一seed、raw hashとαは未回収。

2026-12-06、ユーザーから `Completed 4 requested Semantic jobs: outputs/stage2_final_skip_semantic_20261128/summary.json` を受領。最終層・4段スキップのDSEC／M3ED計4ジョブはSemanticと履歴リセット評価まで正常終了したログ。元の一括3群が継続して実行された前提では、全スキップ配置6種＋直接接続対照1種の学習・Semantic（計14ジョブ）が終了したと判断できる。新しい数値・3群のsummary/完了印の実ファイルは未受領。次は既存集計から全体・Q1〜Q5と履歴保持差を回収する。関係損失4条件は別スクリプトで、その実行状況は未確認。実験台帳§115。

2026-12-04 18:15 JST頃のユーザーログで、最終層／4段スキップのStage 1本学習を3 GPUで並列実行中と確認。DSECのE1_b12_skipとE1_b3_6_9_12_skipはGPU 0／1で81,500／99,999更新、M3EDのE1_b3_6_9_12_skipはGPU 2で32,220更新。M3EDのE1_b12_skipは更新完了表示。壁時計の実測による残りはDSEC約8.2時間、M3ED4段約22.1時間（12/05 16:24 JST見込み）、その後に同群のSemantic・履歴評価が続く。全工程表示の約15.4時間は処理速度ベースで短く出ており、終了判断には個別の壁時計予測を参照する。実験台帳§114。 同じ `all_skip_20261128.log` の一括実行が最終層群まで進んだことから、先行の3層後群と6・9・3+6+9群はコマンド上正常終了したと推定できる。後者の個別の完了印・スコアの回収は未実施。

2026-12-03、TESPECの論文・公開コードを確認し、EventStateでのtube maskingを比較候補として整理。入力をmaskしたまま再帰状態を更新し、maskは1 training step内で共有、Stream状態はbatch間でdetachして継承する実装。まず構造・基本損失を固定したmaskなし／各窓独立mask／tube maskの比較が候補。実装・起動は未実施。[調査と候補](scale_event_distillation.md)

2026-12-02、12層後スキップE1 Encoder＋LSTM（h蒸留）を固定し、基本cosine＋正規化MSE、Intra追加、Cross追加、両方追加の4条件をDSEC・M3EDで比較する実験を追加。活動マスクとevent dropoutは無効。新しい基本対照も含む計8ジョブ、係数初期値10・4、smokeで項別の損失と射影後特徴の勾配を記録する。サーバー同期後の起動は `bash tools/run_relation_loss.sh --follow`、集計は `outputs/stage2_relation_loss_semantic_20261202/summary.json`。実GPUの学習・数値検証と新規スコアは未実施。[条件・手順](scale_event_distillation.md)

2026-11-30、ユーザー提供の `bash tools/run_skip_placements.sh --status` と `outputs/all_skip_20261128.log` で、`E1_b3_6_9` E1 Encoder＋LSTM（h蒸留、3・6・9層後の直接接続）のStage 1本学習はDSECが完了、M3EDがGPU 2で15,460／99,999更新（15.5%）まで進んだことを確認。末尾のジョブログの実測速度によるM3ED学習の残りは約26.4時間、終了見込みは12/01 11:39 JST。別の進捗表示では約21.7時間で、完了時刻には幅がある。3 GPUで配置比較のStage 1を並列実行中で、一括スクリプトは同実験群の全Stage 1完了後にSemanticを起動する。Semanticの1条件分は過去実績からDSEC約1.08時間、M3ED約2.05時間の見積もり。両データセットの評価完了・mIoUは未確認。次は `outputs/stage2_skip_placement_semantic_20261128/{dsec,m3ed}_E1_b3_6_9/verified.json` を確認する。

2026-11-29、ユーザー提供の `outputs/stage2_b3_skip_semantic_20261126/m3ed_E1_b3_skip/verified.json` でM3ED公開valのSemantic評価完了を確認。seed 0の `E1_b3_skip` E1 Encoder＋LSTM（h蒸留、3層後スキップ）は全体38.333%、3層後直接接続比+7.370ポイント、12層後基準比−0.368ポイント。3層後直接接続比は活動5群すべてで正。履歴リセットの `history.json`、親の `_SUCCESS`、後続の配置実験の進捗は未確認。[活動量別の結果](experiment_results.md#113-3層後スキップ接続のm3ed-semantic評価2026-11-29受領)

2026-11-28 23:49 JST、ユーザーの再実行ログでscratch空き307.9 GiB（直前20.8 GiB）とM3EDの3層後スキップSemantic worker起動を確認。GPU 0で特徴抽出が908→1,979／43,047窓（2→5%、約35.6 window/s）に進んだ。特徴抽出終了見込みは11/29 00:09 JST。3層後群の完了後に6・9・3+6+9群、その後に最終層・4段群を順次実行する構成。

2026-11-28、容量棚卸しを受領。/homeは3.5T中3.3T使用・空き21G、downstream_scratchは約1.2T、outputsは237G。提示されたpgrepの一致行はなし。完了済み4層連結Semanticのscratchが約288G、旧6配置Semanticが217G、Detectionが385G。まず4層連結Semanticの検証済み4キャッシュを削除候補とし、サーバーの完了印・receipt・重み・レポートを照合した範囲で解放する。削除実施・解放容量は未確認。

2026-11-28 23:43 JSTのサーバーログで、3層後スキップのM3ED Semanticがscratch容量不足でworker起動前に停止。必要30.0 GiBに対し20.8 GiB。Stage 1は完了、DSEC評価も検証済み。後続2実験群は未起動。ユーザーの指示で、次はストレージの容量・特徴キャッシュを棚卸しして整理する。対象サーバーはsig-gpu5、ログは `outputs/all_skip_20261128.log`。削除対象は未確定、削除未実施。

2026-11-28、12層後だけのスキップ `E1_b12_skip` と4段スキップ `E1_b3_6_9_12_skip` を追加。DSEC・M3EDの計4ジョブでsmoke→Stage 1本学習→Semantic→全LSTM毎窓リセットを実行する。12層後は正規化済みViT特徴に射影済みLSTM出力を足す。起動はサーバー同期後に `bash tools/run_final_skip.sh --follow`、集計先は `outputs/stage2_final_skip_semantic_20261128/summary.json`。新条件の実GPU学習・評価は未実行。[条件と手順](lstm_placement_semantic.md)

2026-11-28、3層後スキップのDSEC結果を受け、6層後、9層後、3・6・9層後のスキップ接続をDSEC・M3EDのStage 1とSemanticで比較する実験を追加。3・6・9層後は置換対照も新規学習する。サーバー同期後の起動は `bash tools/run_skip_placements.sh --follow`。新条件の学習と評価は未実行。集計先は `outputs/stage2_skip_placement_semantic_20261128/summary.json`。[条件・所要時間・実行手順](lstm_placement_semantic.md)

2026-11-28、3層後スキップ接続のStage 1本学習完了印とDSEC公式testのSemantic・履歴リセット評価を受領。E1_b3_skip E1 Encoder＋LSTM（h蒸留）は全体60.811%、3層後置換比+9.593ポイント、12層後比+0.328ポイント。同じモデルの履歴保持は毎窓リセット比で全体+1.262ポイント、Q1で+1.538ポイント。実験台帳§111。

長時間ジョブの進捗と残り時間を起動端末でも確認する。3層後スキップ接続の新規起動は `bash tools/run_b3_skip.sh --follow`、実行済みの出力を見るときは `bash tools/run_b3_skip.sh --watch`。見積もりには使用GPU数と対象工程を添え、未計測の工程は明示する。[起動と確認](lstm_placement_semantic.md#3層後のスキップ接続)

2026-11-26、`E1_b3_skip` E1 Encoder＋LSTM（h蒸留、3層後のスキップ接続）を追加。DSEC・M3EDで既存の3層後置換と比較し、同じheadで毎窓の状態リセットも評価する。サーバー同期後に `bash tools/run_b3_skip.sh`。学習・評価は未実行。[実験条件と手順](lstm_placement_semantic.md#3層後のスキップ接続)

2026-11-26、`E1_b3_6_9_12` E1 Encoder＋LSTM（h蒸留、3・6・9・12層後）のDepthについて、サーバーの `outputs/stage2_placement_depth_20261126/summary.json` から公開val全体・活動5群の比較値を受領した（実験台帳§110）。12層後だけのE1に比べ、4段の全体pooled MAEはDSECで2.4458→3.1025 m、M3EDで3.6781→5.1697 mに増加。全5群で4段の誤差が大きく、増加幅は両方ともQ5で最大だった。DSEC視差MAEも1.8708→2.3590 px。比較はseed 0の2配置。[実行条件](common_depth_parallel.md#4段配置のdepth評価)

2026-11-25、M3ED公開valのUCityで、E1 Encoder＋LSTM（h蒸留、12層後）の状態保持と低活動開始時にh/cを1回リセットした比較動画を受領・検証した。出力は `outputs/ucity_e1_onset_reset_20261125/comparison.mp4`。保持側のframe mIoUは最初の40 msで5.136ポイント高く、低活動50.64秒全体のフレーム平均では差が−0.00048ポイントだった。開始20秒後には両側が正面の車体中央を道路と予測した。車両単位の保持時間は未計測。結果・画像は実験台帳§109。[実行手順](activity_comparison_videos.md#サーバーでの生成)

2026-11-25、車両を先に手で探す負担を減らすため、画面全体のイベント発生率から低活動区間を抽出してM3EDの定性評価を先行。既存Semantic動画でQ1が連続10秒以上の区間はM3ED公開valに16件、DSEC公式test 3系列に0件。M3EDの各系列で前後を観測できる最長区間を前後5秒付きで `outputs/m3ed_low_activity_review_20261125/` に切り出した。元動画の3条件はすべて連続推論。観察は実験台帳§108。

2026-11-25、4層連結Semantic head全4件と既存の最終層head全4件の比較が完了した（実験台帳§107）。中間特徴を直接読むと、E1_b3_6_9_12 E1 Encoder＋LSTM（h蒸留、4段）の全体mIoUはDSEC公式testで+0.076ポイント、M3ED公開valで+0.722ポイント。E1 Encoder＋LSTM（h蒸留、12層後）に対する配置差の縮小はそれぞれ0.191・0.163ポイントで、4層連結後も約9.30・9.02ポイントの差が残った。次は `outputs/stage2_placement_semantic_readout_20261123/summary.json` の `comparisons` から活動量Q1〜Q5の配置別変化を回収する。再学習は不要。

2026-11-24、4層連結Semantic headを既定のscratchで再開した（実験台帳§106）。起動時の空きは179.8 GiB。E1 Encoder＋LSTM（h蒸留、12層後）はDSEC・M3EDとも既存headを再照合した。E1_b3_6_9_12 E1 Encoder＋LSTM（h蒸留、4段）はDSECがGPU 0で特徴抽出フェーズに移行し、M3EDはGPU 1でワーカー起動まで確認。個別ログは `outputs/stage2_placement_semantic_readout_20261123/logs/6c746ce81ae946a9957aaf7fa662c89b/`。次は同じ出力の `_SUCCESS` と `summary.json` で両データセットの完了・mIoU・配置別の改善幅を確認する。

2026-11-24、DSEC Detectionの9条件についてval・test各9/9、両完了印Trueと活動別mAPを受領した（実験台帳§105）。test全体はE1 Encoder＋LSTM（h蒸留、Patchwise・12層後）38.77%、E0 Encoder（z蒸留）38.68%、E1_convlstm E1 Encoder＋LSTM（h蒸留、ConvLSTM）38.59%。E1_b3_6_9_12の4段は21.93%で、12層後との差は−16.84ポイント。全活動5群で4段が低い。今回のDetection headは最終特徴だけを受け取り、中間層の直接利用は別の4層Semantic head実験で検証する。

修士論文は [master_thesis のTeX原稿](../../master_thesis/mthesis.tex) で執筆する。第1章は少子高齢化と地域交通の運転者不足から自動運転の必要性を述べ、車載カメラの撮影間隔や露光に伴う制約、EVSの可能性、低活動時の認識へつなぐ。第2章「基本的事項」ではEVSの発生原理・極性・時間窓・発生率を定義する。第3章は関連研究、第4章は提案手法、第5章は評価実験、第6章はおわりに。社会的背景と実走行データ上で検証した範囲は区別する。

修士論文の初稿を [イベントが少ない場面での認識に向けた時系列特徴の蒸留](thesis/EventState_修士論文草稿.docx) にまとめた。教授への説明では自然な低イベント群での意味分割を主結果とし、M3ED深度における反例と、同じ車を認識し続けた時間が未測定であることを併記する。本文の実験値は台帳§39・41・83・85・88・99・102〜104を参照。

2026-11-23、Semantic予測付きの特徴動画をMacの `~/Downloads/placement_feature_semantic_review_20261123/` で確認。DSEC公式test 3系列・M3ED公開val 2系列の全29,423時刻について、両配置の既存最終層headの予測・参照ラベルあり。5本の動画・CSV・投影JSONをmanifestと照合した。定性例の系列・時刻は実験台帳§104、閲覧はコピー内の `index.html`。4層連結headの比較は別実験。

2026-11-23、途中のLSTM出力にSemanticのクラス判別情報が残るという仮説を検証する実験を実装。DSEC・M3EDそれぞれで12層後のみのE1と4段のE1_b3_6_9_12を凍結し、既存最終層headに対する4層連結headの改善幅を比べる。新規学習はSemantic 4ジョブ。サーバー同期後に `env/bin/python -u tools/run_placement_semantic_readout.py --gpus 0,1,2 --execute`。全体と活動5群の改善幅の差を `outputs/stage2_placement_semantic_readout_20261123/summary.json` へ集計する。実データの新規mIoUは未測定。[実験条件と起動手順](lstm_placement_semantic.md#途中の特徴をsemantic-headが直接読めると配置差は縮まるか)

2026-11-23、12層後の対照と6配置のStage 1本学習lossをDSEC・M3EDで受領（台帳§103、1万更新ごと全10区間）。両データセットで12層後1個が全区間の最小。12層後1個→4段で終盤train lossはDSEC 0.09552→0.1422、M3ED 0.06290→0.1067。下流headの学習前から最終出力の教師整合に差がある。Stage 1はtrain-only。Depth・多層Semantic headで途中の特徴を直接利用した場合の効果は未検証。[集計手順](lstm_placement_semantic.md#評価)

12層後に1個のE1 Encoder＋LSTM（h蒸留）と4段のE1_b3_6_9_12について、特徴に加え、学習済みSemantic headの予測も同じ動画で比較する。生成コマンドは `tools/render_placement_feature_review.py --with-semantic --gpus 0,1,2 --share-gpus 4096 --execute`、出力は `outputs/placement_feature_semantic_review_20261123/index.html`。[生成と閲覧手順](activity_comparison_videos.md)

配置比較の特徴動画は、学習と同じGPUで並行実行できる。`--gpus 0,1,2 --share-gpus 4096 --execute` で、起動時に4096 MiB以上の空きVRAMがあるGPUに動画を1本ずつ割り当てる。共有は特徴動画だけに適用し、Depthの下流タスクは引き続き同時2件まで。

sig-gpu5での初回の共有実行は、DSEC公式testの3系列をGPU 0・1・2に割り当てた後、GPU 0の子ワーカーが `Assigned physical GPU is unavailable: 0` で推論前に終了した。子にも共有設定を渡し、起動時に親と同じ空きVRAM基準で再確認するよう修正した。同じ出力先での再実行と、実動画の完了確認が次の作業。該当ログは `outputs/placement_feature_review_20261123/logs/f9df1f0f9d52439895c8dd0dd7322074/dsec_semantic_zurich_city_13_a.log`。

2026-11-23、配置比較の定性評価として、E1 Encoder＋LSTM（h蒸留、12層後のみ）とE1_b3_6_9_12 E1 Encoder＋LSTM（h蒸留、4段）の特徴を比較する。対象はDSEC Semantic公式test 3系列・M3ED公開val 2系列の全入力。層3・6・9・12を同時刻で並べ、各層の共通PCAで表示する。サーバー用ランチャーは `tools/render_placement_feature_review.py`、閲覧先は `outputs/placement_feature_review_20261123/index.html`。この時点で実データの動画生成は未確認。[起動と閲覧手順](activity_comparison_videos.md)

2026-11-23、6配置×DSEC・M3EDのSemantic全12ジョブの全体mIoUと活動5群の数値を受領（台帳§101・§102）。比較した7配置では、E1 Encoder＋LSTM（h蒸留）・Patchwise LSTMの12層後のみが両データセットの全体と全5群で首位。全体はDSEC公式test 60.483%、M3ED公開val 38.701%。新規6配置の首位はともに9層後のみ（59.220%／37.523%）。集計原本は `outputs/stage2_placement_semantic_20261118/summary.json`。Depthの種類比較は完了済み、6配置のDepthは保留。DSEC Detection 9条件の終了は別runの `summary_val.json`・`summary_test.json` の各9件と `_SUCCESS_val`・`_SUCCESS_test` で確認する。

11月23日時点のDetection確認では、既定の出力ディレクトリと親ログが見つからずval・testとも0/9と表示された（台帳§101）。翌日に同じ出力先から全9条件の結果を受領した（台帳§105）。起動手順は `docs/dsec_detection_activity.md` にある。

2026-11-22、ユーザーから6配置のStage 1後にSemanticまで進み、GPU 0で実行中との報告（台帳§100）。
既存のSemantic実行を継続し、空きGPU 1・2にDSEC Detectionを追加する。対象は共通Stage 1の基準3条件（E0・Patchwise E1・ConvLSTM E1）とPatchwise E1の6配置、計9条件。Detection用headは各条件で新規学習し、既存のStage 1最終重みを凍結する。新しいSemantic・Detectionスコアは未受領。起動手順は `docs/dsec_detection_activity.md`、既定の集計先は `outputs/stage2_placement_detection_20261122`。

今後のGPU運用は、独立条件を空きGPUに1ジョブずつ割り当てる。Depthの下流タスクはDSEC・M3EDなどを合算して同時2件まで。
今回の6配置はStage 1・SemanticともGPU 0/1/2が空いていれば最大3並列。すでに以前のコマンドで `--gpu 0` を指定した実行は1枚の指定として扱う。

2026-11-18 次の学習計画を具体化。E1 Encoder＋LSTM（h蒸留）・Patchwise LSTMを
ViTの3層後のみ、6層後のみ、9層後のみ、9＋12層後、6＋9＋12層後、3＋6＋9＋12層後の6配置で比較する。
12層後のみの単GPU E1を既存対照として再利用。DSEC・M3EDの共通Stage 1と凍結Semantic segmentationを先行し、Depthは後段に保留する。
実装では途中のLSTM出力を後続ViTに渡し、12層目まで通した最終表現を全条件で蒸留・Semanticの読み出しに使う。
学習本数は新規Stage 1が12、Semanticが12評価条件。実データのsmoke・本学習・新しいmIoUの受領はまだない。
条件・手順は `docs/lstm_placement_semantic.md`。以前の `--lstm-from-stage N` はNから最終段まで連続して置く設定。

2026-11-18 定性評価：ユーザーは低活動区間の抽出に加え、全評価系列を通しで見て時間モデルの寄与を確認したい。
DSEC Semantic公式test3・Depth公開val4、M3ED Semantic/Depth公開val各2を対象とし、9走行・11動画。
E0 Encoder（z蒸留）、E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM、E1 Encoder＋LSTM（h蒸留）・ConvLSTMを同時表示する。
`tools/render_full_evaluation.py` が動画と、全時刻のイベント発生率の折れ線からシークできる閲覧用index.htmlを生成する。
既定出力 `outputs/full_sequence_review_20261118/`。手順は `docs/activity_comparison_videos.md`。実データの全編動画は未生成。

2026-11-18 Depth2件の全体/5分位/両集計/hashと親_SUCCESS=Trueを受領し、今回の種類比較の数値整理が揃った（台帳§99）。
DSEC ConvLSTMはpooled MAE2.487786m（Patchwise2.445824m比＋1.716%）、frame平均2.641458m（＋1.968%）で全5群MAEも悪化。
M3ED ConvLSTMはpooled3.318846m（Patchwise3.678082m比−9.767%）、frame平均3.716064m（−9.827%）で全5群MAEが改善。
両Depthの6種hash・全群support/系列構成/rate範囲が旧Patchwise E1と一致。受領値照合でありraw再hashではない。
M3ED全体では旧5条件の全報告指標も上回るが、Q1のframe MAE4.755376mはE0の4.659016mより依然悪い。
両head採用epoch8（1始まり、50epoch予算のval pooled MAE選択）。DSEC公開val視差1.888776pxはPatchwise1.870813pxより悪化。
Semanticは微差、Depthはdataset依存で共通winnerなし。単一seedで有意差/普遍優位/記憶機序の因果は主張しない。
総括docs/temporal_comparison_results_20261118.md、全量20261118_temporal_depth_convlstm_metrics.json、監査20261118_temporal_comparison_audit.json。
学習・評価・今回の数値比較は完了。次の研究段階は従来計画のLSTM配置比較だが、新規学習を今回起動していない。

2026-11-18 最終Completed: outputs/stage2_temporal_remaining_20261117/summary.jsonを受領（台帳§98）。
launcherは全3worker成功→summary保存→親_SUCCESS作成後にCompletedを表示するため、残り3ジョブと追加評価は終了。
DSEC Semantic、M3ED Depth、DSEC Depth（公開val視差含む）が揃い、既済M3ED Semanticと合わせ今回の比較用学習/評価実行は全完了。
Semantic値はDSEC60.594520%／M3ED38.601202%を既受領。Depth2datasetの数値・5群・両集計・比較hashはまだ未受領。
次は保存activity_continuous.jsonとsummary.jsonのCPU読取でDepthを回収し、Patchwise E1との4task比較をまとめる。
再学習/特徴再抽出/再推論は不要。受領記録docs/evaluation_records/20261118_temporal_remaining_completed.json。

2026-11-18 DSEC ConvLSTM Semanticの_SUCCESS=Trueと全体/活動5分位を受領（台帳§97）。
全体60.594520%、Patchwise E1比＋0.111980pt。Q1は56.643935%（＋0.390881pt）、Q5は51.220218%（−0.247560pt）。
全体/全群のframe・valid pixels件数はPatchwiseと一致。sample/GT/割当hash・開発採用epochは未受領。
M3EDは全体−0.099742pt/Q1−1.132109pt/Q5＋0.315543ptだったため、Semanticでの優劣はdataset/活動群依存。
両dataset全体の差は約0.1ptと小さい。単一seedで有意差/統計的同等性や一律の低活動改善を主張しない。
受領記録docs/evaluation_records/20261118_dsec_semantic_convlstm_activity_best.json。
これでConvLSTM SemanticはDSEC/M3ED両方の比較数値が揃った。残りはDepth2ジョブの完了・数値回収。
Depthの最後の受領状態は§96のhead学習移行であり、今回新たなDepth進捗は未提示。

2026-11-18 サーバー続報：main bdd081f→5fb08a9へpull後、残り3ジョブをGPU0/1/2で並列起動（台帳§96）。
preflightで入力26,548file照合、空き3GPU、scratch983.4GiB、予約Semantic9.8/M3ED Depth119.2/DSEC Depth99.6GiBを確認。
貼付末尾ではGPU0のDSEC Semanticが開発→refit→test/活動5分位までcompleted。新mIoU値はまだ未受領。
GPU1 M3ED Depth／GPU2 DSEC Depthはtrain/val特徴抽出が完了し、DPT head学習起動へ移行。epoch/終了/新スコアは未受領。
エラー表示なし。起動コマンドを再実行せず、Depth2本を継続しつつ、完成DSEC Semantic JSONをCPUで回収する。
run outputs/stage2_temporal_remaining_20261117、Semantic dsec_semantic/activity_test.json（またはresult.json）。
parent summary/_SUCCESSは全3本終了後なので、この時点でなくても正常。completed重複はphase更新とworker終了確認の2表示。
添付にはStage1 smoke99→full99999の両方と本番両datasetのcompleteがあり、従来のsmoke/full未確定は解消。
fullはseed0、DSEC train35/clip8/batch8、M3ED train3/clip16/batch4、各99,999更新の起動引数まで受領。
M3ED Semanticも_SUCCESS=True、採用20、38.601202%を再確認。重みSHA/training_summary原本は未受領。
受領記録docs/evaluation_records/20261118_temporal_remaining_progress.json、原文同日のprogress_received.log（Git非管理）。

2026-11-17 ユーザーが残り3ジョブを空きGPUで並列実行するコマンドを希望（台帳§95）。
新run_temporal_downstream.pyでDSEC Semantic（dev→refit→test/5分位）、M3ED Depth、DSEC Depthをまとめて実行する。
既存CLI・recipeを再利用し、M3ED Semanticの完了出力には触れない。busy GPUを除外し、scratch合計予約で待機制御。
GPU0/1/2指定なら最大3並列、OMP/MKL等thread1。fresh outputのみ、失敗時成果物は保持し無断再学習しない。
予定出力outputs/stage2_temporal_remaining_20261117/summary.json、ログ同root/logs/。手順docs/temporal_remaining_jobs.md。
実サーバーのpreflight/実行はまだ行っていない。コードはユーザー自身がpushする方針を維持する。
Mac stdlib52件（新規22＋scheduler18＋Stage1 planner12）とCLI/AST/diff確認通過。実GT・checkpoint・CUDAはサーバー未検証。
起動コード・テスト・新手順書5ファイルはローカルcommit cc73a0a。こちらからpushせず、ユーザー自身のpush後にサーバーでpullする。

2026-11-17 M3ED ConvLSTM Semanticの採用epoch20・best全体/活動5分位を受領（台帳§94）。
best mIoU38.601202%で、同条件Patchwise E1の38.700944%に対し−0.099742ポイント。
Q1は27.977294%（Patchwise比−1.132109pt）、Q2〜Q4もわずかに低く、Q5は47.709706%（＋0.315543pt）。
全体/各群のframe数・valid pixelsはPatchwiseと完全一致し、群合計も一致。sample/GT/割当hashは今回未受領。
全体は近いが、今回の低活動Q1ではPatchwiseが高い。時間部＋出力projection約8.09倍のConvLSTMで全体/Q1改善は得られていない。
単一seed・M3ED Semanticのみで普遍的な方式優劣や記憶機序の因果としない。採用20は50epoch予算内のval選択。
受領/検算JSON docs/evaluation_records/20261117_m3ed_semantic_convlstm_activity_best.json。
次は同条件のDSEC SemanticとM3ED Depth→DSEC Depth。今回、追加学習は起動していない。

2026-11-17 続報：ConvLSTM Stage1のDSEC/M3ED両worker completeと、M3ED Semantic epoch49＋学習後評価100%を受領（台帳§93）。
epoch49は50epoch目。表示mIoU38.584630%はlast epochであり、選択best.ptの正式結果として扱わない。
続く条件名付き26:35のvalidationは既存runnerではbest.ptの追加評価。プロンプト復帰・例外表示なしで正常終了を強く支持。
次に親_SUCCESS、h/validation_metrics.json、h/activity_groups.jsonをGPUなしで読み、best epoch/全体/Q1〜Q5を回収する。
期待出力は前回コマンドのoutputs/stage2_m3ed_semantic_convlstm_20261117。実marker/JSON/checkpoint SHAはまだ未受領。
旧Patchwise E1はmIoU38.700944%。last値との差でConvLSTMの勝敗を確定せず、bestと同じsupport/hashを確認する。
次の学習候補はDSEC SemanticとM3ED Depthを2GPUで並列→DSEC Depth。新しいGT補完/lossは加えない。
受領記録docs/evaluation_records/20261117_temporal_stage1_and_m3ed_semantic_completion_reported.json。
Stage1のcomplete行は当該planの最終checkpoint確認を含むが、今回貼付だけでstep数/seed/configまでは復元できない。

2026-11-17 ユーザーが現在の1GPU学習はConvLSTMと回答し、M3ED worker complete行を受領（台帳§92）。
表示はDSEC GPU0、M3ED GPU1。ユーザーの「現在1GPU」と合わせDSEC残りと解釈するが、現在のGPU空きは未確認。
出力root/stepがないのでsmoke/fullの識別と本番step_00099999.ptはサーバーで確認する。
提案の最優先は、完了したM3ED ConvLSTMのSemantic→Depth Stage2をDSEC完了待ちせず空きGPUで先行すること。
Semanticは既存run_common_m3ed_semantic.pyが任意ConvLSTM checkpointと--features hに対応し、コード追加不要。
旧Patchwise E1のtargets viewと共通活動manifestを再利用し、新規cache/outputへ保存。手順docs/temporal_comparison.md。
まずStage1＋下流の2ジョブでCPU/I/O競合を確認し、GT補完等の新条件は主比較と分ける。今回サーバー起動はしていない。
受領記録docs/evaluation_records/20261117_temporal_m3ed_completion_reported.json。ConvLSTMの下流結果は未受領。

2026-11-16 ユーザーからM3ED低活動Depth比較動画depth_low.mp4を受領し、GT穴埋めなしについて相談（台帳§91）。
car_urban_day_ucity_small_loop、10秒、表示Q1時間100%。0/2/5/8/9.8秒の5枚を確認。
GTは疎で黒いinvalid領域がある一方、E0/E1/E2の出力はdense。予測のぼやけと、ほぼ同じRGB構図で遠方領域が変形する点を確認。
確認5時点の表示frame MAEはE1がE0/E2より大きいが、全区間平均・全体順位・疎GTによる因果とはしない。
動画本体のみ受領しseed/checkpoint/hash/元GT/frames.csvは未受領。学習やGT補完は変更していない。
受領記録docs/evaluation_records/20261116_m3ed_depth_low_video_review.json。次の診断候補はGT有効率と有効点の誤差overlay。
従来の動画未生成記載はこの受領分について更新する。残り動画/選択manifest/活動絶対件数集計の完了は未確認。

2026-11-16 ユーザーが既存活動5分位を絶対イベント数でも確認したいと要望（台帳§90）。
DSECは多い状態が継続、M3EDは少ない/多い差が大きいという観察。受領rate範囲は後者の極低活動を支持するが、継続時間は未確認。
GPU不要のsummarize_activity_counts.pyで既存manifestの実count/window/rate分布・群の時間占有率・連続秒数を集計する。
train境界は維持し、task評価系列の全入力区間を対象とする（GT有効frameの精度supportとは別）。
DSEC rectification後480×640とM3ED DAGR/rectify後360×640の処理差を明示し、生センサー数の公平比較とはしない。
動画/frames.csvにも実countとwindow_usを追加。手順docs/semantic_depth_activity.md、予定出力outputs/activity_counts_20261116/。
新しい実データcount統計・連続時間・精度結果は未受領。再学習/全20再評価は不要、サーバーでmanifest集計のみ行う。
Macはstdlib30件（集計7・scene11・時刻12）とCLI/構文/diff確認通過。更新したPillow描画テストはサーバー用で未実行。

2026-11-16 ユーザーがSemantic/Depthの連続シーン比較動画を希望（台帳§89）。
低活動frameの抜き出し連結ではなく連続数秒を保持。基準はまず既存5分位の画面全体event rateと明示回答。
新select_activity_scenes.pyはtrain p20以下/p80超の時間占有率80%以上の連続10秒を低/高各1本選び、全入力frameを保持する。
新render_activity_comparison.pyは系列先頭から状態を更新し、選択区間だけRGB/events/GT/E0/E1/E2を描画。
GT欠損はunavailable、過去GTを流用しない。native timestampをVFRで保持し、Depth色0–80m/semantic paletteを固定。
最初はM3ED公開valの同一scene JSONを両taskへ共用。DSECはSemantic test3/Depth val4が違うためtask別選択。
手順docs/activity_comparison_videos.md。既存head/backboneを使う再推論で、新規学習・全量特徴cache再生成はない。
Mac stdlib23件/実FFmpeg合成PTS検査は通過。Torch/HDF5/Pillow/NumPy runtime test・実データ/GPU動画はサーバー未実行。
実際の選択時刻/動画本体はまだ未生成。GPU0/1の学習を止めず、空き確認できたGPU2で一モデルずつ実行するコマンドを用意。
比較動画コード/テスト/手順書13ファイルはローカルcommit 3bc29b1。pushはユーザーが行う方針を維持し、こちらからpushしていない。
続けてDSECもSemantic/Depth別に低/高各10秒・計4本を生成する実行コマンドを提示。選択/動画の実行結果はまだ未受領。
候補不足時は停止し、10秒や占有率80%を自動変更しない。GPU2のM3ED動画等が終了した後、DSEC両taskを逐次実行する。

2026-11-16 DSEC disparity公式提出の要否を質問され、公式配布/benchmark規則を再確認。
4公開valによる内部比較・活動5分位分析は提出なしで進められるが、公式test/leaderboard比較には公式評価が必要。
valで構造比較後、最終候補固定→checker→提出を提案。提出の恒久省略を決めたわけではなく、今回uploadはしていない。
現ZIPはE1 Encoder＋LSTM（h蒸留）・単GPU、val視差MAE1.870813pxで選択した12test系列552PNG。
公式checker/提出/公式採点は引き続き未確認。詳しくはdocs/downstream_protocol_summary.mdの11/16追記。

2026-11-16 ユーザー希望で先の20評価を再考察（台帳§88、追加実験/新スコアなし）。
20件は2dataset×2task×5条件であり20独立seedではない。主結論は「E1は低活動Semanticに有効だがDepthへの利益はtask/dataset/集計依存」。
E0→E1ではmemory追加に加え蒸留先/readoutがz→hへ変わるため、記憶保持だけの因果的効果としない。
E2の現行等重みz loss追加は両datasetのmIoU/pooled MAEでE1を上回らず、勾配競合は未測定の仮説。
DDPはglobal batch3倍/更新数1/3/提示順も変わる学習方式比較で、並列化単独の効果としない。
M3ED Depthのpooled/frame平均順位逆転は既確認の重み差として扱い、両集計を維持する。
次のConvLSTM比較ではSemantic Q1の優位維持とM3ED Depth Q1/frame平均の悪化軽減、容量/計算量を確認する。
continuous対reset・低活動移行の可視化・追加seedは記憶機序/再現性検証の候補で、今回起動していない。
ConvLSTMの最新サーバー実行状況は引き続き直下の11/15受領ログの範囲。full開始/完了を新たに確認したものではない。

2026-11-15 サーバー続報：ユーザーのpush後、pullでaf95e6e→039e1adへfast-forwardし、ConvLSTM smoke2本を起動（台帳§87）。
E1 Encoder＋LSTM（h蒸留）・ConvLSTM、seed0、DSEC train35/clip8/batch8をGPU0、M3ED train3/clip16/batch4をGPU1へ配置。
--skip-preflightなしでworker起動まで進んだためserver preflight通過と判断（個別テストlog/件数は未受領）。
M3EDのcompleteを受領し、99成功更新と非空step_00000099.ptの親確認まで完了。DSECは起動済みだが完了はまだ未確認。
貼付末尾はsmokeのDSEC完了待ちで、full99,999更新は未確認。両smoke成功後、ユーザーの&&連結コマンドでfullへ自動移行する。
個別stepログはsmoke root/logs/{dataset}_E1_convlstm_w1.log。エラー表示なし、このまま継続する。
開始前nvidia-smiは各GPU5MiB/util0%、稼働中利用率ではない。seed/recipe変更・再実行・追加停止は不要。
受領記録docs/evaluation_records/20261115_temporal_smoke_progress.json、原文同日のtemporal_smoke_progress.log（Git非管理）。

2026-11-15 ユーザーがPatchwise LSTM対ConvLSTM比較へ進むことを明示（計画・実装、台帳§86）。
主比較はE1 Encoder＋LSTM（h蒸留）、最終段1層・幅384、h全token蒸留・同じ単GPU recipe。
既存単GPU Patchwise E1のDSEC/M3ED重みを再利用し、まずConvLSTMだけDSEC/M3ED各1本を新規事前学習する。
新入口tools/run_temporal_comparison.py、手順docs/temporal_comparison.md。既定GPU0/1で各1job、smoke99→full99,999成功更新。
統計root outputs/stage1_joined_baseline_full_20261107、本番root outputs/stage1_temporal_full_20261115。
ConvLSTM本番最終重みは同root/{dataset}_E1_convlstm_w1/checkpoints/step_00099999.ptを予定。
各dataset・各方式でStage 1最終重みを一つに固定してSemantic/Depthへ共用。旧新DDP、E2、活動maskは今回追加しない。
DepthでConvLSTMを許可し、DSEC学習/Semantic448×640とDepth480×640のgrid差を実入力から処理するよう対応。
下流は各task内で従来のsplit/head/loss/予算/選択規則を揃え、共通活動manifestとDepth両集計を維持する。
ConvLSTM時間モデルは約8.09倍のparameter数なので、精度と計算量/速度を併記する（等parameter比較ではない）。
新stdlib12件＋既存3件通過。Torch/Hydra/実データ/VRAMはMac未検証で、server preflight＋GPU smokeで確認する。
新規Stage 1のサーバー起動/完了はまだ未確認。既存common Depth/活動一括CLIは旧5条件固定なので新比較へそのまま流用しない。
比較コード/テスト/手順書8ファイルはローカルcommit d4bb398。ユーザーが「pushは自分で行う」と明示したので、以後pushしない。
pushは自動承認レビューで宛先/今回payloadの承認不足として拒否され、ユーザーが自身で行う選択となった。リモート反映は未確認。
ユーザーのpush後、サーバーでgit pull --ff-onlyしてdocs/temporal_comparison.mdのsmoke→fullを実行する。

2026-11-15 活動5分位の実数値20件・manifest2件を全量受領し、比較と監査完了（台帳§85）。
数値JSONはdocs/evaluation_records/20261115_semantic_depth_activity_metrics.json、監査は同日のactivity_audit.json。
同task/dataset内5条件のsample/活動割当/target/support hashが一致、Depthのvalidity hashも一致。
全120群status=ok、frame/画素数の群和とallが一致。Depth全体pooled値は§83と完全一致。
Semanticは両datasetでE1 Encoder＋LSTM（h蒸留）・単GPUのE0比改善が最低活動Q1で最大：
DSEC+1.002973ポイント、M3ED+3.708084ポイント。DSECは全5群、M3EDはQ1〜Q4でE1最良。
DSEC DepthはE1が全5群でpooled/F³双方のMAE・AbsRel最良。ただし低活動の改善率が最大ではない。
M3ED Depth Q1はpooled/F³ともE0 Encoder（z蒸留）が最良（MAE/RMSE/AbsRel/SqRel）。
M3ED全体pooled MAEは新型DDP3.556542mが最良だが、frame等重みMAEはE0の3.898916mが最良（新型DDP3.940380m）。
F³式frame平均ではM3ED E0が全10指標最良。Q1はframe48.386%・有効画素28.590%で、重み差により順位が反転。
MAEの加重分解と全指標の群→all再構成を確認。通常SqRelとF³式SqRelの式差だけの問題ではない。
DSEC Semantic Q5は78frameのみ。系列/クラス構成も群間で変わり、低活動優位やLSTM記憶機序を全taskへ一般化しない。
次はこのmanifest・両Depth集計を保った最終段Patchwise LSTM対1層3×3 ConvLSTMの比較条件を固定し、その後に配置比較。
新しい学習/評価は未起動。追加seed・速度別評価・公式checker/提出/公式test Depthスコアは未確認。

2026-11-15 Semantic/Depth活動5分位の最終summaryを受領（台帳§84）。
outputs/semantic_depth_activity_20261110/summary.jsonにSemantic10件・Depth10件とDSEC/M3ED manifest2件の参照を確認。
このindexは全20評価と結果JSON/CSV確認後に保存する実装なので、一括評価の最終集計まで到達したと判断。
この時点では群別数値・境界・件数・hash本体は未受領だったが、続報§85で回収・比較済み。
端末clearに伴う再学習/再評価は不要。
回収用stdlibコマンドはdocs/semantic_depth_activity.md「完了後の数値回収」。GPU・新しい推論・git pullは不要。
今回の貼付は最後の閉じ括弧のみ欠けるため受領記録で解析用に補完。サーバー元JSONの破損とは判断しない。
活動評価は速度別評価ではない。公式checker/提出/公式testスコアは引き続き未確認。

2026-11-15 全10条件のDepth summary数値と提出manifest受領部分を確認（台帳§83）。
DSECのMAE/AbsRel/公開val視差MAEはE1 Encoder＋LSTM（h蒸留）・単GPUが最良（MAE2.445824m、E0比−3.97%）。
M3ED全5条件のMAE/RMSE/AbsRelはE1 Encoder＋LSTM（h蒸留）・新型DDPが最良（MAE3.556542m、E0比−4.91%）。
基本3条件に限ると両datasetでE1単GPUがMAE最良で、既受領Semanticの傾向と一致。ただしM3ED E1単GPUはRMSE/AbsRel/SqRelがE0より悪化。
DSEC RMSEはE2がE1より約0.00108m良い。単一seed・公開val pooledの結果で、全指標/活動群/有意差の結論へ広げない。
提出選択はdsec_E1/stagesで公開val視差MAE最小1.870813pxと整合。manifest記載では12系列552枚・飽和0。
貼付manifestは末尾の閉じ括弧が欠け、解析用に1文字補完した受領部分として保存。サーバー元JSON破損とは判断しない。
ユーザーはclearで端末ログを消したと報告。clearは保存JSON/CSVを消さないため、Completed行を再取得するための再学習/再評価はしない。
この時点では活動5分位の完了・数値は未受領だったが、続報§84で最終indexを受領。次は群別数値のみ回収する。
公式checker/提出/公式testスコアは未確認。

2026-11-15 common Depth全10条件の学習/公開val評価と最終処理の完了を受領（台帳§82）。
全worker completed後、DSEC公式test12系列・552枚export、`Prepared .../submission/submission.zip`、
`Completed: outputs/stage2_common_depth_vkitti_20261110/summary.json`まで確認。
公式checker・実提出・公式testスコアは未確認。summaryの数値とsubmission/manifest.jsonの選択条件/SHAはまだ未受領。
次は①summary.json/提出manifestを回収してDepth全体比較、②tools/run_semantic_depth_activity.pyのpreflight→
Semantic/Depth共通活動5分位の計20評価、③比較表/図を整理して最終段Patchwise LSTM対3×3 ConvLSTMの比較条件を固める。
その後に配置比較。Semantic/Depth優先、可能ならFlow、Detection低優先は維持。
活動評価は既存head再学習なし、Depthはval特徴を一時再抽出するため時間/scratchが必要。既存一括CLIはGPU0で直列実行。
手順docs/semantic_depth_activity.md。速度別評価はこの一括CLIには未実装で、活動率を自車速度へ読み替えない。
旧run_f3_depth_benchmarks.sh dsec-checkは今回common rootと配置が違うため、そのまま使わない。

2026-11-14続報：2GPU親ログで9/10条件がcompleted（台帳§80）。DSEC5条件に加え、
M3ED E0 Encoder（z蒸留）、E1 Encoder＋LSTM（h蒸留）、E2 Encoder＋LSTM（z+h蒸留）、E1旧型DDPが完了。
残りはGPU0のM3ED E1 Encoder＋LSTM（h蒸留）・新型DDPのhead学習。全体summary/提出ZIPはまだ未確認。
ユーザーがSemanticよりDepthの学習が遅い理由、特にheadサイズを質問。コード監査結果は台帳§81とmethod_audit追記。
Semantic linearは4,235 params、Depth MetricDPTSmallは2,728,513 params（定義上約644倍）。
Depthは4段特徴・高解像度3×3 Convに加え、FP32/batch4/worker0/毎epoch・batch1検証。
SemanticはAMP FP16/batch8/worker4、M3ED検証は5epoch毎・batch8。両者backboneは凍結。
各要因の実時間寄与率は未計測。head入力テンソルは4倍だが、cache payload読込量が4倍とは断定しない。
既存学習の設定・head構造は変更せず、2GPU実行継続。Macはソース確認とstdlib計算のみでTorch実行なし。

2026-11-13 2並列時のDSEC E1 Encoder＋LSTM（h蒸留）・新型DDPのhead所要時間を受領（台帳§79）。
config mtime2026-11-12 10:38:58.536786018+0900→_SUCCESS 23:26:19.944225332+0900、
差12時間47分21.407秒、50epoch換算15.35分epoch（train＋各epoch val＋保存を含む）。
以前の3並列3条件平均35.99分epochに対し約57%短い。条件・同時実行相手が異なるため厳密な同条件比較ではないが、当面2並列維持が妥当。
M3EDの現進捗・所要時間やrun全体の改善率、新スコアは今回未受領。CPU thread等の追加設定は変更していない。

2026-11-13 2GPU版の実進捗を受領（台帳§78）。`--gpus 0,1`のpreflight2/2成功後、
`parallel_0_ylh1lm`でGPU0/1のworker起動と学習・採点進行を確認。切替直前のnvidia-smiは2026-11-12 09:59:18。
DSEC全5条件の公開val Depth/視差採点がcompleted。E0/E1/旧型DDPは既存結果を再利用し、E2は不足視差valだけ完了。
新型DDPは2GPU runで特徴抽出→head学習→Depth/視差val→completed。
M3ED E0 Encoder（z蒸留）も採点までcompleted。末尾はGPU0=M3ED E2 Encoder＋LSTM（z+h蒸留）のhead学習、
GPU1=M3ED E1 Encoder＋LSTM（h蒸留）のhead学習。M3EDのE1旧/新DDPはまだ起動表示なし。
計6/10条件が完了したが、最終summary・DSEC test ZIP・全体Completedは未確認。新スコア・epoch時間も未受領。
2GPUによる速度改善はphaseログから断定しない。新型DDP headの完了時刻が揃ったため、既存mtime法でDSECの概算時間を比較可能。


2026-11-12ユーザーが「一旦2並列にしてみよう」と明示決定。次はcommon Depthを`--gpus 0,1`で実行する。
コード変更不要。CPU thread数・batch/loss/seed/epoch/splitは変更せず、並列数だけ3→2にする。
元terminalでCtrl+C→prompt/子処理終了確認→同run rootで2GPU preflight→本実行の手順を提示。
完了済みhead・正常な採点結果は再利用。不足評価だけ実行し、途中headは保全してepoch1から再学習する。
詳細docs/common_depth_parallel.md「2GPU並列への切替」。サーバー停止・2並列起動・速度改善はまだ未受領（台帳§77）。

2026-11-12head所要時間の実測概算を受領（台帳§76）。config.json→_SUCCESSのmtime差より、
DSEC E0 Encoder（z蒸留）の直列実行は681.1分/13.62分epoch、並列E1 Encoder＋LSTM（h蒸留）は1797.5分/35.95分epoch、
並列E2 Encoder＋LSTM（z+h蒸留）は1818.8分/36.38分epoch、E1 Encoder＋LSTM（h蒸留）・旧型DDPは1782.2分/35.64分epoch。
並列3条件は旧E0比で約2.62–2.67倍の時間。各epochのtrain＋val＋checkpoint保存を含む概算で、特徴抽出/後続採点は含まない。
新型DDPは未完了または未作成。既存headを再学習せず時間差を確認できた。
同一条件での1対3並列の比較ではなく、開始ずれも未受領なので、3GPU化の因果やrun全体の短縮率は未確定。
共有CPU資源の競合を疑う根拠が強まったが、process別の帰属・thread過多・速度改善は未確認。設定変更・中断は行っていない。
ユーザーはCPU負荷から2GPU並列も検討。まだ2GPUへ切替えたわけではない。
同程度のDSEC head処理なら、現在の3並列平均35.99分epochに対し2並列が約24分epoch未満なら合計処理量が上回る目安。
CPU thread上限の調整も候補で、2本に減らすだけで改善するかは未確認。途中headを失わない区切りで短い同条件比較を検討する。

2026-11-12診断の優先順をユーザーが指定：「まず利用率ではなくlogから学習の速度」。
貼付済み親ログ・旧E0のepochログ・現train.jsonlの保存コードにはepoch所要時間/時刻がなく、
ログ本文だけから秒/epochや低速化倍率は復元できない。まず保存headのconfig.json→_SUCCESS更新時刻と
train.jsonlの完了epoch数で、学習＋epoch毎val＋保存の概算時間を比較する（copy/touch/途中再開の影響に注意）。
GPU/CPU観測は台帳§75へ記録し、利用率から速度や3並列の因果を断定しない。設定変更・停止・再学習は未実施。

2026-11-12並列実行の進捗を受領（台帳§74）。親ログ`parallel_di1h5xdu`でGPU1のDSEC E1 Encoder＋LSTM（h蒸留）、
GPU2のDSEC E2 Encoder＋LSTM（z+h蒸留）、GPU0のDSEC E1 Encoder＋LSTM（h蒸留）・旧型DDPが
特徴抽出→head学習→採点へ進行。旧型DDPは条件全体がcompletedとなり、GPU0で新型DDPのtrain特徴抽出へ移行。
末尾はGPU1=E1視差val、GPU2=E2 Depth採点、GPU0=新型DDP特徴抽出。3条件の学習を通過した実行証拠を得た。
各epoch・スコア・時刻付き処理時間・全体完了は未受領。開始前nvidia-smiを稼働中GPU利用率として扱わない。
ユーザーが3GPU同時実行による極端な低速化を懸念。CPU/RAM/ストレージ競合は候補だが、親ログだけで倍率は判定不可。
現runnerはCPU thread上限の明示指定なし、headは同期DataLoaderでframe別ファイルを読む。
次は停止せず稼働中nvidia-smi・free・vmstat等でCPU/I/O/swap待ちを確認する。設定変更・学習中断は行っていない。

2026-11-11 01:12:45サーバー続報：3GPU版のread-only preflight成功を受領（台帳§73）。
Tesla V100-PCIE-32GB×3はその時点で各util0%・5MiB、Xorgのみで学習プロセスなし。
scratch空き1082.1GiB、初期並列可能数3/3。DSEC E0 Encoder（z蒸留）は`reuse completed reports`で、
head・Depth採点・視差val採点を再利用予定。残りDSEC4条件とM3ED5条件は学習/評価予定。
ユーザーの`&&`連結コマンドはpreflight成功後に本実行へ進む構成。末尾は`Preflight completed`であり、
workerのstarting表示・3GPU実稼働・新しいスコアはまだ未受領。本実行の開始表示前にはcheckpoint照合とCPU decoder検証がある。

2026-11-11ユーザーが3GPU利用を明示希望。common Depthへ`--gpus 0,1,2`を追加し、
1条件1GPU・最大3条件の独立workerで実行できるよう対応。切替手順はdocs/common_depth_parallel.md。
既存のbatch/loss/seed/epoch/split/best選択を維持し、完了head・採点結果を再利用する。
scratch予約を合算し、容量不足ならGPUを待機させる。親がrun lock・最終集計・DSEC提出ZIPを一元管理する。
`--preflight`は既存入力と計画のread-only確認で、GPUでのモデルロード/実行成功は未確認。
旧3465ccd版は直列1GPU。元ターミナルCtrl+C→子処理終了確認→pull→preflight→同run rootで並列再開する手順を案内。
途中headは保全して最初から学習し直すため、切替時点の条件に注意。完了済みheadは再学習不要。
Mac関連stdlib91件（並列18件を含む）・構文34ファイル・CLI/差分確認通過。GPU実行はサーバー未検証。
切替前のGPU利用率・空き容量とpreflight成功は上記続報で確認。サーバーでの並列起動完了は未受領。
既存runner動作中に同run rootへworkerを追加しない。旧run_dense_f3_parallel.pyは今回のcommon/VKITTI構造には使わない。

2026-11-11続報：DSEC E0 Encoder（z蒸留）の公開val採点まで受領。
全体2,975frame/158,944,430画素、pooled MAE2.546841m/RMSE4.210218m/AbsRel0.109634/通常SqRel0.648048。
旧低活動群197frameでMAE2.189689m。best epochは未受領、seed0はコード既定。
出力は`outputs/stage2_common_depth_vkitti_20261110/heads/dsec_E0/stages/continuous.json`、台帳§71。
末尾DINO読込は呼出し順からE0視差val再推論への移行と推定。このscriptは4系列終了まで途中printなし。
他9条件・test ZIP・全体Completed・活動5分位は未確認。学習を再度始めた表示ではない。

2026-11-11進捗ログ受領：`git pull`で54f6111→3465ccd後、引数なし`python -u tools/run_common_depth.py`。
DSEC E0 Encoder（z蒸留）のtrain37/val4特徴抽出とepoch50/50（学習log-L1=0.048680）まで確認。
出力`outputs/stage2_common_depth_vkitti_20261110/heads/dsec_E0/stages`、seed0はコード既定。
最終epochのval評価/重み保存後の表示だが、head成功marker・standalone採点・他9条件・全体完了は貼付ログで未確認。
既定の全体はDSEC5→選択条件のtest552枚ZIP→M3ED5。既存reportのskip状況次第なので残時間は未確定。
M3ED val index26,611 timestampとDSEC公式12系列/552枚preflightも受領。学習/提出完了の意味ではない。
実験台帳§70、原文`docs/evaluation_records/20261111_common_depth_dsec_E0_progress.log`。

2026-11-11 Depth完了後の作業順を整理（計画。新しい学習完了/スコアの受領ではない）：
1. 実config/plan・seed/split・全headの完了を照合し、既存重みを確定する。
2. Semantic/Depthの各dataset5条件を全体＋共通活動5分位で追加評価し、結果表・低活動可視化を作る。
   DSEC Semantic testとM3ED Semantic val、通常SqRelとF³互換値、画素poolとframe平均は区別する。
3. 次の構造比較に使うloss/予算/readoutを仕様監査に沿って確認する。全条件再学習やloss変更が決まったわけではない。
4. 最終段Patchwise LSTM対1層3×3 ConvLSTMを入力/split/loss/予算を揃えて比較し、parameter/FLOPs/latencyも報告する。
5. LSTM配置比較へ進む。純粋な位置の比較と個数の比較を分ける。既存lstm-from-stageは段数も変える点に注意。
6. 有望な差を追加seedで確認し、Semantic/Depthの後に可能ならFlow。Detectionは低優先度を維持。
構造選択・追加調整は開発valで行い、DSEC公式testを調整に使わない。M3ED valを未使用testへ呼び替えない。

2026-11-10ユーザー確認：DAv2/Monodepth2の利用例を踏まえ、通常SqRel（平均誤差²/GT）の現行定義を採用すると了承。
F³コードの分母GT²はF³互換値として区別する。この了承を他のloss・学習予算・splitの一括承認とは扱わない。

2026-11-10説明補足：Semanticは両datasetでfitし、DSECのみ6/2選択後に新headを全8系列でrefit→別test3。
M3EDはtrain3のval-bestを同じ公開val2で報告し、追加refitしない。旧valを学習へ入れた後に汎化性能として採点しない。
SqRelの分母GTはDAv2/Monodepth2でも使う通常定義で、旧欄が誤りという意味ではない。
F³公式コードの分母GT²は別の量。通常SqRelとF³互換SqRelを区別し、定義の違う値を混ぜて比較しない。

2026-11-10仕様監査：ユーザーがStage 1のGEP比較とStage 2全taskの構造・loss・解像度・split・指標・採用根拠を確認希望。
確認用一覧は docs/method_audit_20261110.md。設定を変更した実験ではなく、コード/一次資料/台帳の監査。
現common E0/E1/E2は活動maskなしの全token蒸留。cosine＋正規化L2²は通常3(1−cos)に等価であり、
GEPのInfoNCE/RGB preservation/生成事前学習は入っていない。GEP完全再現のbaselineとは説明しない。
Semantic frozen 1×1＋CE、Depth frozen DAv2 DPT＋log-L1はGEP同条件ではない。
Depth構造/初期化はScaleEvent/DAv2に直接根拠があるが、log-L1と50epoch等は独自設定。
ユーザーが採用根拠を確認する段階。サーバー保存config/plan/source snapshotとの照合は未実施。

2026-11-10追加：ユーザーがM3ED Depthの集計/計算式とF³との差を懸念。
Depthの再評価CLIへF³公式式によるframe等重み平均`metrics_frame_mean_f3`を追加した。
全体・既存低活動/継続時間別・活動5分位で併記し、従来の画素pool欄と既存JSONは保持する。
RMSEはframeごとの平方根の平均、F³のSqRelは分母GT²（従来欄はGT）。
今後の計算/集計を揃えた比較では追加欄を使用する。学習中のloss・pooled val MAEによるbest選択は変更しない。
元のGT mask/評価集合・RGB入力窓・cropは維持し、F³の10点以上/20万イベント超filterは加えない。
追加欄もF³論文と全条件一致ではない。float64計算/固定source revisionとSHAを来歴へ保存する。
先の一括コマンドで追加統計も出力。旧活動reportがあれば`activity_continuous_frame_mean.json`へ別名で追加する。
関連Mac stdlib73件通過。公式式との数値比較・Torch実行はサーバー未検証。新精度なし。
詳細 docs/semantic_depth_activity.md「Depthの計算式とframe平均」。

2026-11-10ユーザー訂正：現在の下流taskの優先順位はSemantic segmentation・Depthが最優先、
その次に可能ならFlow。Detectionは過去に多数実験したが現在は低優先度。
構造比較はDepth比較 → Patchwise LSTM対ConvLSTM → LSTM配置比較の順序を維持する。
SemanticのmIoUとDepth指標にも、同じdatasetの共通train由来活動5分位を接続済み。
DSEC train35/M3ED train3からdataset別にmanifestを生成し、同dataset内の両task・全条件で共有する。
既存Semantic headの再評価入口と、完了済みDepth headだけを採点する`--activity-only`を追加。
手順 docs/semantic_depth_activity.md。Mac stdlib56件・構文・CLI確認通過、Torch/GPU実データはサーバー未検証。

Depth完了後の一括追加評価は`tools/run_semantic_depth_activity.py`。
既存Semantic headの`config.json`からcache/ラベルrootを読み、DSEC test・M3ED valの5条件と、
元Depth runの両dataset公開val5条件を直列評価する。活動manifestはdatasetごとに共用。
`--preflight`で全入力・Depth完了を確認し、`--depth-run`は実際の学習出力rootに合わせる。
既定集約先は`outputs/semantic_depth_activity_20261110/summary.json`。サーバー実行・新スコアは未確認。
一括入口の7件を含むMac関連stdlibテスト63件・CLI・差分確認通過。

2026-11-10追加：ユーザーがDSECのイベント活動%を「イベント量の分位、20%ごとの5群」と明示。
train35だけで境界を固定する活動manifest生成と、Frozen/End-to-end Detectionの群別mAPを実装。
各群を全予測・GTから再採点しJSON/CSVへ保存する。手順 docs/dsec_detection_activity.md。
Macはstdlib24件・構文・差分確認通過。COCO実採点3件・実データ評価はサーバー未検証。新しい学習やmAP結果はない。

2026-11-10ユーザー報告：現在Depthを学習中。最新の比較順序は
Depth比較 → 最終段のPatchwise LSTMと1層3×3 ConvLSTMの比較 → Patchwise LSTMの配置比較。
今回の報告には実行コマンド、現在のdataset/条件/step、seed、split、出力パスは含まれず、
サーバーの直接確認や学習完了・新スコアの受領はしていない。台帳§66参照。

教授の指摘を受け、ユーザーはイベント活動・自車速度による性能差を全ての評価で知りたいと明示。
Depthに限定せず、Semantic・Depth・実施するDetection/Flowと、基本3条件・旧新DDP・
Patchwise LSTM/ConvLSTM・配置比較に共通する評価方針とする。任意taskの新規学習やFlow保留の変更は伴わない。
各評価で全体指標に加え、イベント活動別・速度別を報告し、十分な件数があれば両者の交差集計も行う方針。
既存の低活動/その他・低活動継続時間別評価を出発点とする。具体的な区分・閾値は未確定。
イベント活動と自車速度は別の軸として扱い、速度をイベント量で代用しない。
系列を連続推論して状態を保持した後、同一の時刻集合・区分で条件間を比較する。
区分は予測スコアを見ずに固定し、frame数・有効GT画素数・系列別supportを併記する。
速度データの配備・有効性・時刻整合と、新しい集計の実装・実行は未確認。
速度欠損や非公開GTで採点できない区分は理由・coverageを明記し、公開GT上の分析と公式全体スコアを区別する。
共通要件は docs/downstream_protocol_summary.md「全評価に共通する活動・速度別分析」を参照。
同日の先行研究調査：TAFは画像上相対運動の20%分位5群、TEDNetは局所占有率/変位によるstill/moving別評価。
自車速やevent/sの普遍的な区分境界は確認できず。共通train由来の分位点による活動率/速度区分を候補として整理したが、
この調査時点では群数・数値境界は未採用。続くユーザー指定でDSEC Detection、次に主対象のDSEC/M3ED Semantic・Depthへ
train由来5分位を実装した。
出典と各研究の閾値の用途は同文書「区分方法の先行例と設計案」に保存。
速度情報の公式配布確認：M3EDの公開poseから速度を計算可能。DSECはRTK収録ありでもGPS/カメラ軌跡GTは非公開と
公式著者が説明し、現行配布にも直接速度の経路なし。DSECのLiDAR/IMU bagからの追加推定は別作業。
出典・制約は同文書「Datasetごとの自車速度情報」を参照。サーバー上の実データ確認・速度抽出は未実施。

Depthは tools/run_common_depth.py で単GPU基本3条件＋旧新DDPのE1、DSEC→M3EDの順にVKITTI初期化で実行可能。DSECはpublic valで条件選択して提出ZIP生成、M3EDはprepared GT、公開車載昼間val2系列の評価。今回の学習に使った実設定・進捗は上記ユーザー報告の範囲で扱う。

M3ED Semanticは追加targetsを指定して5条件すべて完了（2026-11-10）。最高はE1 Encoder＋LSTM（h蒸留）・単GPUでval mIoU 38.70%。DSEC・M3EDのSemantic基本比較が揃った。

初回の経緯：M3ED Semantic 5条件は最初の3本がRittenhouseのSemantic targets確認で停止。特徴抽出・head学習前。既存ラベルを確認し、必要ならaten-22でsemanticsだけ別rootへ生成し、sig-gpu5で --extra-target-root を指定する。aten-22のrawは /mnt/ssd-4tb/dataset/m3ed。外付けSSDは未接続のため、outputs配下への出力を試みると解決先 /media/aten-22/AT_2TB のmkdirでPermissionError。既存リンクを保持し、project直下の別名 outputs_local にmetadataと生成targetsを配置して後からscpする手順へ訂正。

DSEC Semantic公式test 3系列、seed 0、E1 Encoder＋LSTM（h蒸留）、凍結h＋linear CE。開発6/2→全8系列で再学習。旧型DDP 59.49%、新型（RVT型）DDP 59.46%（各790,169,600画素）。新型−旧型は−0.03ポイント。出力 `outputs/stage2_dsec_semantic_e1_ddp_compare_20261109/{old_ddp,new_ddp}/test_metrics.json`。新型単GPU 60.48%との差は表示値から旧型−0.99、新型−1.02ポイント。

DSEC E1 Encoder＋LSTM（h蒸留）DDPの実パス訂正（サーバー出力確認）：新型は `outputs/stage1_joined_ddp_full_new_20261106`（joined、R4/S4、蓄積1）、旧型は `outputs/stage1_rvt_ddp_full_20261105`（separate、R1/S1、蓄積4）。いずれも `dsec_E1_w3/checkpoints/step_00033333.pt` が存在。

DSEC Semantic linear probe（seed 0、凍結単GPU Stage 1重み）：E0 Encoder（z蒸留）はz、E1 Encoder＋LSTM（h蒸留）とE2 Encoder＋LSTM（z+h蒸留）はhを使用。開発6/2→全8系列で再学習→公式test3系列の3条件すべて完了（ユーザーログ）。出力は `outputs/stage2_dsec_semantic_linear_20261109/{E0,E1,E2}/test_metrics.json`。公式test mIoUは順に59.73%、60.48%、60.12%。各条件790,169,600評価画素。丸め前の差はE1−E0が+0.76ポイント、E2−E1が−0.36ポイント。

2026-11-09：ユーザー提示の親ログで単GPU Stage 1本番6件の完了を確認。DSEC共通train35系列／M3ED共通train3系列、各seed 0、RVT型Hybrid、99,999更新。両datasetで E0 Encoder（z蒸留）、E1 Encoder＋LSTM（h蒸留）、E2 Encoder＋LSTM（z+h蒸留）が完了。最終重みは `outputs/stage1_joined_baseline_full_20261107/{dataset}_{条件ID}_w1/checkpoints/step_00099999.pt`。次はこれらの重みを固定したSemantic linear probe。

次の優先順は (1) 学習中のDepthを完了して比較（Semantic基本比較は完了）、
(2) 最終段のPatchwise LSTMと1層3×3 ConvLSTMを比較、(3) Patchwise LSTMの配置比較。
FlowはSemantic・Depthの後に可能なら行う追加候補。Detectionは現在低優先度。
DAv2 Metric Outdoor ViT-Sの重みはユーザーが配置済みと報告。
DAv2互換headとVKITTI初期重みを読み込む経路は実装済み。現在のDepth学習の完了・指標を待つ。

実装済み（実GPU未検証、手順 docs/four_stage_depth.md）：ViTの3/6/9/12層後に各1個のLSTMを置き、各段のhを次段とdecoderへ渡す。
LSTMなしは同じ4層のzを読み出す。Flowでは同じ特徴・時刻を使う直接CNNとRAFT型反復headの比較を検討。
現行のE1 Encoder＋LSTM（h蒸留）は最終段にLSTMが1個ある条件で、4段型は別のStage 1条件。

DSEC下流評価はSemantic（mIoU）を必須とし、Depth系とFlowの最終比較には公式testサーバーを使う。
Depth系は左単眼イベントからの視差推定としてDisparityに提出し、推論入力を明記する。
Flowは公式forward flowに提出する。headの選択にはローカルvalを使い、test採点前に設定を固定する。

共通Stage 2: M3ED Semantic 3train/2val（連続状態、旧4trainを保持）とDSEC forward Flow
14train/4val/7testの経路を追加。実行入口tools/run_common_stage2.sh、詳細docs/downstream_protocol_summary.md末尾。
公式Flow時刻ZIP照合済み（416対）。raw/GT/空き容量preflightとGPU実行・提出はサーバーで未確認。


2026-11-07 ユーザー報告で旧方式・RVT型のE1 DDP本番はともに完了。各方式ともseed 0、DSEC共通train 35系列・M3ED共通train 3系列。出力先は旧方式が `outputs/stage1_rvt_ddp_full_20261105`、RVT型が `outputs/stage1_joined_ddp_full_20261105`。各rootのjob名は `dsec_E1_w3` と `m3ed_E1_w3`。単GPU baselineの本番6条件は完了未確認。

2026-11-05 sig-gpu5の本番DDP E1（seed 0、DSEC共通train 35系列／M3ED共通train 3系列）。親ログでDSEC完了、子ログでM3ED step 27,040到達を確認。各33,333更新予定。出力は outputs/stage1_rvt_ddp_full_20261105/{dsec_E1_w3,m3ed_E1_w3}。実設定は各GPU Random1＋Stream1、蓄積DSEC 4／M3ED 2の旧方式。

## サーバーsmoke起動ログ受領（2026-11-05）

ユーザー提示ログではcommon統計DSEC35/M3ED3系列の完了表示後、
`outputs/stage1_common_20261105/smoke`でphase=allを起動。
DSEC E0/E1/E2をGPU0/1/2へ各単GPUで起動した表示まで確認。
表示コマンドはR1+S1、蓄積DSEC4/M3ED2の旧方式であり、RVT joined版ではない。
子jobログ・step・完了結果は未受領。長時間の原因はまだ確定していない。
確認先は同rootの`logs`。以前提示した`stage1_rvt_smoke_20261105/logs`とは異なる。

## RVT型結合batchへ変更（2026-11-05）

ユーザー依頼によりRandom/Streamを同一forwardに結合する経路を追加。
新Stage 1 runnerはDSEC R4+S4=実batch8、M3ED R2+S2=実batch4、蓄積1。
DDP3のglobal24/12、seq長8/16、教師/共通split/総予定frame予算は維持。
Stream stateを先頭部分へ復元し、Random部分はゼロ初期化。保存するのはStream部分のみ。
M3EDは各train系列を非重複2区間に分けた6Streamで枠を確保。区間先頭でreset。
rank間は区間単位に非重複、短いlaneは周回するため提示頻度の差は引き続き残る。
RVTの結合batch方針を参考にした独自samplerであり、RVT全実装再現とは呼ばない。
旧separate経路は保持。新旧signatureが異なるため旧checkpointから再開しない。
Mac stdlib22件/構文確認。結合batch勾配一致・state復元・Hydra・GPU/VRAMはサーバー未検証。
新規outputでGPU smokeを先行。統計は既存common trainのものを再利用できる。
実行中jobの有無・サーバー同期・新smoke完了は未確認。

## 研究の再出発とdataset整理（2026-11-04）

同期方針: ユーザーが今回もGit commit/push→サーバーpullを明示指定。
転送用tarの案は取り下げ、docs/stage1_common_ddp.mdのGit手順を使う。

起動準備更新: ユーザーがDSEC/M3ED E0/E1/E2の学習開始とbatch実験を依頼。
2倍案を問い直し、勾配蓄積だけではなく「DDPを追加し3 GPUで1学習」を明示選択。
tools/start_stage1_common.sh / run_stage1_common.pyとtorchrun対応を追加。
計画は基本6run＋E1のDDP3比較2run。DINOv3、Hybrid、seed0、同一最終重みを各taskへ。
共通trainはDSEC35（F3 train37−Semantic開発2val）、M3ED F3 train3。
公式共通splitではなく既存holdoutを保護するStage 1用pool。M3ED全raw/horseは含まない。
各rank R1+S1、蓄積DSEC4/M3ED2でglobal clips/update=8→24 / 4→12。
基準99,999対DDP33,333更新、warmup999対333、LR固定、予定frame数同一。
rank別Stream shardで提示頻度も変わるため、純粋batch効果ではなく分散方式比較。
詳細・実行手順docs/stage1_common_ddp.md。scriptはCPU preflight→統計→GPU smoke→full。
Mac stdlib21件/構文確認のみ。サーバーへの同期・Gloo/Hydra/NCCL・実学習は未実施。
以下の「未確定」は過去の検討記録。今回の設定は実行準備案として明記し、実測結果と区別。

MVSECをユーザーが候補として提示。提案はDSEC/M3EDで学習したStage 1を固定し、
MVSECをDepth/Flowの追加下流転移評価に使う（MVSECでのStage 1追加は必須にしない）。
MVSECラベルでheadを学習する場合はzero-shotとは呼ばない。
GEPのDepth評価への接続が利点。ただしsplit以外の前処理・距離範囲・head・fine-tuning条件も
合わせなければ公表値との公平な直接比較にはならない。FlowはDepthと独立にprotocol監査。
公式MVSECはDepth/poseとFlow生成code・処理済みFlowリンクを提供。Semanticの標準GTは未確認。
採用・取得・実装・学習は未実施。https://daniilidis-group.github.io/mvsec/download/

Flowもユーザーが下流候補として提示（採用確定ではない）。DSEC公式Flowはtrain GT公開、
test GT非公開で提出評価。M3ED標準配布のFlow GTは未確認。Flow headは未実装。
提案: Semantic/Depthに加える運動表現の追加評価としてDSECで検討し、Stage 1は共通重みを使用。
Flowの開発valを含むholdoutをStage 1前に固定する。入力時刻対・正解時間幅・未来参照の有無と
headへの時間情報をE0/E1/E2で揃える。低活動かつ小変位での低EPEを記憶の証明としない。

Stage 1方針（ユーザー指定）: タスク別の事前学習を避け、データセット×条件ごとに
共通backboneを1回学習して各下流taskに転用する。seed追加時はseedごとの共通重みとする。
教師をDINOv3/V-JEPA 2.1で変える場合は別条件。教師やtask別のcheckpoint選別で
共通表現比較が崩れないよう、Stage 1 checkpoint選択規則も共通化する案。
GEPおよび教師モデルの下流評価を参考にtaskを決めることをユーザーが提案。
一次資料再確認: GEPは分類(N-ImageNet/N-Caltech101)、Semantic(DSEC/DDD17)、
Depth(MVSEC)。DINOv3とV-JEPA 2.1もSemantic/Depthのdense probeを評価。
提案: Semantic必須＋Depth補助、同一frozen backboneから独立head、Detection任意。
これはGEPと同じtask種別を参考にする案で、DSEC/M3ED DepthをGEP protocolと呼ばない。
全採用taskのval/test系列の和集合をStage 1から除外する共通train manifestを先に作る。
具体的split/採用task最終決定/新学習は未実施。新たな公式共通splitの存在を意味しない。
参考: https://rpg.ifi.uzh.ch/docs/CVPRF26_Cao.pdf
https://arxiv.org/html/2508.10104v1 、 https://arxiv.org/html/2603.14482v1

下流評価のユーザー確定方針: Semantic segmentationは必須。Detectionは任意で省略可能。
Depthとの併用を検討中であり、Depth必須や同時multi-task学習は未決定。
提案は同じfrozen backboneに独立したSemantic/Depth headを学習する評価。
両taskの評価系列を事前学習から除外するsplit監査を先に行う。
特にDSEC公式Semantic testと独自開発valを区別し、既存F3 trainを無検査で転用しない。

ユーザー確定方針: ここから先の時系列実験はHybrid dataloaderを標準とする。
初期比較の再出発もRandomへ戻さず、E0/E1/E2でRandom+Streamの入力samplingを揃える。
E0はLSTMなしのz蒸留で状態保持はしない。E1はh、E2はz+hを蒸留し、
Stream側で状態を継承してclip境界でdetach、Random側ではclipごとに状態を初期化する。
混合比・clip長・batch・学習予算は未確定。過去のRandom結果は履歴として保持し、
新Hybrid条件と区別する。今回の方針記録による学習起動・config変更はなし。

ユーザーは研究の軸を整理し、最初のE0/E1/E2から再出発する方針。
主datasetはDSECとM3ED。rawと今回のE0/E1/E2に必要なcacheだけを残す整理を依頼。
M3ED rawは別PCにある（既存記録: aten-22 `/mnt/ssd-4tb/dataset/m3ed`、現存は未再確認）。
まずsig-gpu5のdataset/outputsの容量・配置・symlinkと利用中processを読取専用で棚卸しする。
共有event/RGB/teacher cache、GT/calibrationは旧モデル由来の特徴cacheと区別し、
新条件での再利用可否を確認するまで保持。旧実験の結果・設定・重みは今回のdataset整理と区別する。
新しいsplit/入力窓/学習予算は未確定。samplingは上記Hybridに確定。新学習は未実施。
過去の「M3ED cache全保持」方針は今回の整理方針で見直すが、一括削除はしない。

棚卸し受領: /home 3.5T中3.1T使用、空き244G/93%。dataset2.6T、outputs327G。
旧特徴cacheの整理対象はDSEC_cache/detection_features372G、semantic_features112G、
m3ed_cache/semantic_features65G、downstream_scratch/dense_f3_full_20261027_172342 322G
（表示値合計871G）。削除コマンド提示段階であり実行・回収は未確認。
提示psには学習/特徴抽出processなし（一覧取得時点）。outputsの重み/head/結果は保持。
M3ED half_dagr/rittenhouseはf3_val_addition_20261027_183108/events/同系列へのsymlink。
追加root31Gを削除すると入力参照が壊れるので保持する。
DSEC入力events275G・教師410G、M3ED入力97G・教師343G・GT5.8Gを当面保持し、
E0/E1/E2の入力条件決定後に内部を選別する。outputs内feature_visualization計191Gは
画像/動画と特徴cacheの内訳未確認なので現段階では削除しない。

追加内訳受領: DSEC eventsはgep_rgb270Gとsparse_windows5.6G。
sparse_windowsは短縮窓評価用（末尾50/25/12.5%）なので今回の初期3条件から除外し削除対象。
可視化3rootのcontext/条件別directoryはexport_feature_sequence.pyが生成する連番6桁.ptの
特徴/context cacheに対応。3root限定で連番.ptだけを削除し、動画/画像/JSON/logは保持する手順を提示。
191G全量回収は未確定。前回871G分を含め削除完了ログ/新dfは未受領。

その後のユーザー出力: /home使用2.0T、空き1.3T、61%。可視化3rootは160M/223M/131M。
今回の連番.pt削除対象は0件。容量減少は確認できたが、各旧cacheの削除完了や
可視化cacheが消えた操作の個別帰属はこの出力のみでは確定しない。

## Depth可視化依頼（2026-11-04）

M3EDから着手。tools/visualize_m3ed_dense_probe.pyを追加、RGB/GEP/GT/z/h/concat6画面。
既存continuous特徴+評価済みheadを再利用、固定色スケール、時刻/低活動/MAE表示とCSV。
初回候補はm3ed_alpha1・ucity_small_loop先頭600正解sample。予測結果に基づく場面選定ではない。
Mac AST/helpのみ確認。サーバー動画生成未実施。DSEC版は未追加。

## 最新集計: F3 Depth自然低活動（2026-11-04）

台帳§65に12条件全体指標と活動区分別MAE/supportを保存。全てcontinuous・公開val・既定seed0。
h単独は全4条件で低活動MAEがzより悪化。M3ED alpha1 concatはz比で低活動-0.0865m、
500ms以上-0.1021m改善するが全体+0.0804m悪化。LSTMの一般的優位は示せていない。
同backbone/別head読み出し比較。M3ED alpha1 concat best epoch1、z best epoch50。
次の候補は系列別結果/val曲線/head seedによる再現性確認。新規学習は未指示・未起動。

## 最新: F3 Depth下流全体完了（2026-11-04）

ユーザーから[parallel] completeを受領（台帳§64）。dense_f3_full_20261027_172342の
DSEC/M3ED × baseline/alpha1 × z/h/concat、12head/24公開val評価と差分集計が完了。
次は指標JSONの集計とnatural-summaryによるcontinuous z/h/concat低活動比較。
末尾差分断片だけでは比較名不明のため帰属しない。V-JEPA本学習はこの完了範囲外。
以下の失敗・復旧・未完了メモは過去経緯。

## 最新: F3 Depth並列キャッシュ書込み失敗（2026-11-02）

ユーザー報告で容量不足。M3ED baseline/alpha1両方のval_frameでtorch.save失敗、parallel終了。
台帳§61参照。cache rootはdataset/downstream_scratch/dense_f3_full_20261027_172342。
追加一覧でAvail0/100%を確認。DSEC全6headに_SUCCESSとcontinuous/frame JSONあり（台帳§62）。
現cache254G、M3ED未完val_frame計約45G。旧run中間checkpointのpruneを第一候補に選定。
旧5run prune dry-runは1170ファイル/310.75GiB。--audit-dirで空きのある別FSへ削除記録を保存可能。
旧中間checkpoint削除後、ユーザーdfで空き311G/91%を確認、監査ログoutputsへ保存。
現continuous/DSEC cacheは維持。次はM3ED未完val_frame2件を退避して並列再開。再開未確認。
追加再開ログ（台帳§63）: 未完2件をval_frame_incomplete_20261102_230917へ退避済み。
DSEC全6headは50/50で再利用確認完了。GPU1/2のM3EDは監査・教師ロードまで確認、cache完成/全体完了は未確認。

## 学習サーバーGPU構成（2026-11-02実測）

sig-gpu5はTesla V100-PCIE-32GB ×3（GPU 0/1/2）。ユーザー提示13:41のnvidia-smiでは
GPU0にPython PID20977、548MiB、GPU1/2はXorgのみ。利用率はその瞬間の値。
現Depth runnerはCUDA_VISIBLE_DEVICES既定0で条件を逐次実行し、3GPUへ自動分配しない。
残りM3EDも既存プロセスが後続実行するため、同じrun/cacheへの別プロセス起動は競合する。
今後は独立条件を3GPUへ分配する設計を優先し、単一モデルのbatch拡大/DDPとは区別する。
ユーザーが停止・3GPU再開を依頼。tools/run_dense_f3_parallel.pyとhead resumeを実装。
手順docs/dense_probes.md末尾。完了成果物確認・epoch境界再開・既存worker検知あり。
Mac stdlib3件/構文通過。サーバー停止・再開操作とGPU実検証は未実施。

新しい会話セッションは、最初にこの文書と `docs/experiment_results.md` を読む。
数値の正本は `experiment_results.md` であり、この文書は研究状況を素早く復元するための要約である。

## V-JEPA単画像/動画の実装更新（2026-11-02）

ユーザーが両モードの実装を承認。run_vjepa21_pretrain.pyで--input-mode image|video必須。
imageはRGB1枚を公式画像tokenizer、videoは既定16枚/4fps相当の過去履歴、末尾tubeletのみ。
各tを右端に目標timestamp以下の最新RGBを選択（有理数計算、未来nearest/補間なし）。
系列先頭だけ左反復しprefix maskを記録。欠損時は過去側を採用し重複/遅れを計測する。
生徒ViT-S16+LSTM、Hybrid、h-only、split/統計/EVS入力更新間隔を両条件で固定。
unique RGB+indexでCPUメモリ重複を抑え、padを読まないcollateとmicrobatch教師推論。
最初のbatchのteacher_input_example.json、各学習stepの履歴時間/遅れ/prefix割合をログ集計。
動画16/4は論文primaryの時間設定参照。空間サイズ・末尾抽出・h損失はEventState独自設計。
Mac stdlib17件通過、構文/help確認。PyTorch/公式実重み/GPUテストは未実行。
次はdocs/vjepa21_teacher.mdの両条件10step smokeをサーバーで実行。本学習は未起動。
以下の初期実装/調査メモの「8枚」「単画像未実装」は旧時点の履歴。

## Depth途中ログ受領（2026-11-02）

台帳§60にcontinuous−frameの差を記録。続くheadは47/50 epochまで確認。
追加logs一覧で現在DSEC alpha1 concat（既定順6/12本目）と確認。直前差分はDSEC alpha1 hに対応。
concat完了および全12head完了は未確認。

## 優先TODOとV-JEPA 2.1教師の検討（2026-11-02）

研究設計の方針: ユーザーは論文化を前提に、splitだけでなく各学習parameterの根拠を
先行研究/公式設定、比較条件の固定、train統計、資源上の暫定値に分けて記録することを希望。
引用元の枚数だけを流用せず、fps・時間幅・解像度・評価用途まで対応させる。

1. ユーザー報告でDepth下流は実行中（台帳§59）。完了ログ/精度は未受領。
   学習後の数値確認が先。現在のF3分割は公開valでローカル採点し、hidden testと区別する。
2. 次に自然な低イベント区間を評価。Depth完了ならnatural-summaryでcontinuous結果を再利用。
   z/h読み出し比較が主、resetは補助診断。新規cache/再学習を重複させない。
3. V-JEPA 2.1固定教師をユーザー承認で実装。下記・docs/vjepa21_teacher.md参照。
   実重みロード/GPU smoke/本学習は未実施。既存Depth/低活動評価の優先順は維持。

2026-11-02実装: tools/run_vjepa21_pretrain.py。既存F3 cleanのresolved_configから
split/統計/GEP/学生ViT-S16+LSTMを継承し、新規h-only蒸留。教師ViT-B16は768次元、
projectorだけ出力次元変更。教師はstudent checkpointに含めない。
DSEC/M3EDの元系列から各tまでのRGB8枚（先頭のみ左反復）を取得し、末尾tubeletだけをtへ対応。
Random/Stream clip境界で履歴を変えない。未来RGBなし、同一deterministic矩形geometry、
augmentation/dropout/activity lossなし。GEP cache再利用、DINO教師cache不可、動画特徴cache作成なし。
公式ローカルsourceのclean commitとcheckpoint SHA256を固定、ema_encoder strict load。
Mac stdlib9テストと構文/help通過。PyTorchの時系列/geometry/逆伝播テストはサーバー用で未実行。
次は公式source/重み準備→サーバーテスト→DSEC10step smoke（batch2、teacher microbatch1）。
smokeの時間/VRAM/finite lossを見てfull計画。DINO h-only同条件対照が必要。
履歴8枚はsmoke用の計算量を抑える暫定値。原論文推奨/実験選定の根拠はなく、
本学習の履歴長は未確定。公式hub構築既定num_frames=64と区別する。

追加調査完了: docs/vjepa21_teacher.md末尾「論文・公式コードとの照合」、
docs/vjepa21_source_audit.jsonに固定commit 204698b45b3712590f06245fbfba32d3be539812と12file SHA。
論文Table11はprimary16枚/4fps/256、cooldown64枚/4fps/384。公開B cooldown YAMLは256で不一致。
公開B train entrypointはEMA target更新で、固定外部ViT-G蒸留の完全recipeとして確認できない。
Depth/Semanticの論文評価は単画像probe。動画記憶の優位性の直接根拠にはしない。
次の候補は16枚/4fps相当だが本学習決定ではない。現在の実装は連続RGBでfps選択未対応。
単画像V-JEPA対照も未実装。DINO画像/V-JEPA画像/V-JEPA過去動画の3条件を提案、未起動。
時間サンプリング・単画像モード・prefix処理を設計してからfull設定を確定する。

公式確認: https://github.com/facebookresearch/vjepa2 と https://arxiv.org/html/2603.14482v1 。
2.1はdense/temporally consistent特徴を狙い、ViT-B/16(80M、384)を含む公開重みあり。
公式hubconfにvjepa2_1_vit_base_384等。hub backbonesの2.1既定tubelet_size=2、patch_size=16。
調査時のrepoはfactory._build_teacherがDINO固定、engineでRGBのB,Tをflattenして画像教師へ入力。
EventState projectorsはteacher_dim可変だが、動画入力を維持する教師adapter・時間/空間格子の
整列・loss時刻対応・cache仕様変更が必要。単なるcheckpoint置換ではない。
実装案: 最初はViT-B固定encoderをオンライン利用し、対象時刻までのRGB履歴だけから
末尾tubeletの特徴をhへ蒸留する。全clip出力を各時刻へそのまま配る未来参照を避ける。
2frame tubeletは瞬間値ではないため、教師/生徒双方の対応時間と有効領域を明示する。
画像教師対照にはh-only DINOを同条件で置く。z=DINO/h=V-JEPAの二教師は別の後続ablation案。
モデル差と動画文脈の効果を分けるにはV-JEPA単画像教師の対照も候補。
既存GEP入力は再利用可能、DINO教師特徴cacheはV-JEPA特徴として再利用不可。
まず少量オンラインでVRAM/速度/特徴形状を測り、全量cacheは容量計測後に判断する。
公式mainは動くため採用revisionと重みSHAを固定する。今回取得したhub backbonesには
localhostのDL base URLが残っていたため、実装時は公式READMEの配布重みを明示ローカルロードする設計が必要。
調査後に上記adapterを実装。実重みロード・矩形GPU入力・GPUメモリ・蒸留効果は未検証。

## GEP20／約50ms Semantic推論動画（2026-11-02）

ユーザーが追加学習なしのSemantic予測＋RGB＋イベント画像動画を希望。
tools/visualize_dsec_gep20_semantic.sh / visualize_dsec_semantic_windows.pyを追加。
既定は全領域baseline同士、h、val zurich_city_07_a。旧hybrid_targets dsec_z_hとgep20 baselineを使用。
20msはrawから生成、legacyは既存GEP cache、Semantic crop/正規化を再利用。
全入力時刻一致を検査し、系列先頭から状態保持、途中出力でも先行入力を推論。
MP4/CSV/manifestだけ保存。全特徴cache再生成/追加学習なし。手順docs/dsec_gep20.md末尾。
Mac stdlib2テスト/構文/help通過。サーバー推論・動画生成は未確認。

## 評価目的の再確認（2026-11-02）

ユーザーは、信号待ちを含む自然な低イベント区間でのLSTMの貢献を主目的として再確認。
恣意的な毎frame state resetを主検証としない。既存reset機能/結果は補助診断として保持する。
baseline/alpha1は両方LSTMありで、損失比較であってLSTM有無の比較ではない。
まず既存のcontinuous z対hを同じ自然低活動区間で比較する案。
これは同一encoderの読み出し比較であり、独立に学習したLSTMなし対照の代替とはしない。
主張を強める追加候補は、同一split/入力窓/教師/学習予算と同型headで学習した非再帰対照。
低イベント区間は予測結果を見ずにtrain由来閾値等で固定し、通常区間・継続時間別も併記。
信号待ち（場面）と低イベント率（観測量）は同一視せず、物体保持は同一車両の可視性/移動/退出も確認する。
2026-11-02実装: run_dense_f3_pipeline.sh naturalでresetなしの12head/12評価とz対h/concatを生成。
natural-summaryで完了済みcontinuous結果だけから集計。比較はreadoutモードで同一cache/母集団を検査。
手順docs/dense_probes.md末尾。Mac stdlib20テスト通過、GPU実行未確認。
独立LSTMなし対照の追加学習、信号待ち場面ラベル、物体追跡評価は未実装・未起動。
以下のDepth完了報告/未確認事項は維持する。

## 最新状況：F3 clean事前学習4条件完了（2026-10-31）

ユーザーがsplit/先行研究比較の検討を一旦区切り、既存4モデルのDepth下流学習へ進むよう指示。
F3 split・既存train-only統計・最終100k重みを維持し、run_dense_f3_pipeline.sh depthをサーバーで実行する。
RUN_ROOT=/home/iASL/Arata_repo/EventState/outputs/dense_f3_full_20261027_172342。
CACHE_ROOT例=/home/iASL/Arata_repo/dataset/downstream_scratch/dense_f3_full_20261027_172342。
GPU0で4条件逐次、特徴train continuous/val continuous+frame、z/h/concatの12head/50epoch/seed0、
val MAE選択、24評価と状態差/モデル差集計。test不使用、cache自動削除なし。
実際の下流起動/完了/新Depth精度は未確認。重い処理はMacでは実行しない。

EventVGGT原論文v2/公開READMEを同日確認。評価はEventScape/MVSEC/DENSEで、DSEC splitは提示なし。
MVSECはDay2 train→Day1/Night1–3、zero-shotはEventScape学習→MVSEC/DENSE。
公開checkpoint.ptはEventScapeのみで学習とREADME明記、training/eval codeはTODO。
DSEC学習系列混入は公開記載上なしだが、教師の元学習集合/実checkpoint全履歴の監査ではない。
詳細はdocs/dsec_published_split_audit.mdのEventVGGT節。DSEC再評価は別の追加実験、実装/起動未実施。

同日ユーザーから、独自splitを除外し公式/先行研究splitのみでtrain→評価系列重複を監査するよう明示指示。
正本は新規docs/dsec_published_split_audit.md/.json（全系列と交差行列、一次ソースURL/取得SHAを保存）。
公式DSEC41/12、disparity41/12、Det41/6/13、Semantic8/3、Flow18/7は各split内・相互のtrain→評価交差0。
F3 Depth公開37/4とDepthAnyEvent公開31/10は別分割（HTTP再取得確認）。各split内交差0。
公式train41→F3 valは4、→DepthAnyEvent validationは10。F3 train37→DepthAnyEvent validationも9。
以前の35系列共通事前学習案/本repo Semantic6/2は今回の監査に含めない。再学習やsplit変更なし。
先行研究の事前学習コード使用歴は公式splitと別途監査。ScaleEvent参照revisionのdsec.txtは公式test10系列を含むが、
実論文checkpointが同設定で作られたか未確認。GEPのvalid_dsec=公式testも勾配学習と区別。

ユーザーから4条件終了と `Completed stage=pretrain run_root=.../dense_f3_full_20261027_172342` を受領（台帳§58）。
組合せはDSEC/M3ED × baseline/alpha1。baselineはz/h全域、alpha1はz activeのみ/h全域。
両方LSTMあり。alpha1はhを非活動限定にする条件ではない。
F3 train37/train3のみ、各seed0/100k、Hybrid sampling、augmentation/dropoutなし、RGB間隔GEP。
既存runnerは各job成功と最終checkpoint非空確認後に完了表示。保存config/loss/実重みロードは未確認。
次は同RUN_ROOTでDepth特徴抽出→z/h/concatの12head→continuous/frameの24評価。
新しいDepth精度結果はまだない。既存Mac中継/サーバー追加cacheは保持する。

2026-10-31にGEP比較のsplitを調査。GEP論文DepthはMVSEC(day2 train、day1/night1–3 validation)、
DSEC/M3ED Depthではない。詳細と比較案はdocs/dense_probes.mdのGEP節。
今回F3 splitは維持。GEPを追加評価する案とMVSEC公表protocol追試案は提案段階、未実装/未起動。
GEP公開DSEC事前学習重みはF3 valの使用履歴を要監査。論文Depth上限なしと公開config30mの差も確認。

同日、DSEC全タスク共通splitを調査。公式の元train/testは土台として共通だが、ラベル提供系列や
task別valが異なり、全task同一train/val/testの標準は確認できず。詳細はdocs/dense_probes.md。
全下流splitを維持し、val/testの和集合を事前学習から除外する共通backbone案は設計可能。
Detection+Semantic開発+F3 Depthなら候補41−Depth4val−Semantic2val=35（Flow等は別途監査）。
これは提案例であり公式共通splitではない。現DSEC37重みはSemantic開発valを含む。
再学習やsplit変更は未開始、今回完了した4モデルの成果物は保持する。

## M3ED F3 val index作成成功（2026-10-28、経緯）

sig-gpu5で `m3ed_f3 val: 26611 target timestamps; public labels=True` を受領（台帳§57）。
M3ED train16425/val26611のindex作成を確認。公開train3/val2を維持。
val indexはoutputs/dense_f3_full_20261027_172342/targets/m3ed_val.json。
rittenhouseイベントをhalf_dagrへリンクし、追加rootの2val正解からindexを作る提示手順が成功。
対象HDF5の読出し/index化は確認できたが、Macとのchecksum照合結果と全event tensor検査は未受領。
次は4つのtrain/val index存在確認後、同RUN_ROOTでpretrain（4条件/seed0/100k、smoke継続なし）。
DSEC index成功は未受領のため事前確認で不足なら停止。本学習/Depth精度はまだ未確認。

## rittenhouse追加前処理完了（2026-10-27、以下はval index前の経緯）

2026-10-28: ユーザーから「おそらく転送はできた」と報告。完了ログ/ファイル照合は未受領のため未確認。
次はMac中継先とsig-gpu5転送先をrsync checksum dry-runで照合し、問題なければサーバー側で
不足イベント系列をリンクしてM3ED val indexのみ作成する。旧train indexとMac中継データは保持。

転送経路の更新: ユーザー環境ではaten-22からsig-gpu5への直接転送は不可。
Macから両方へのSSH alias aten-22/sig-gpu5が設定済み（Macのconfigを接続せず確認）。
Macへpull→sig-gpu5へpushの2段階手順を提示。転送自体はまだ未確認。
Mac中継先の例は~/Downloads/m3ed_f3_transfer_20261027_183108。
転送対象は追加events/targetsと既存ucity_small_loop targets、val統計は除外する。

ユーザーログでaten-22の追加イベント/RGBとDepth生成完了を確認（台帳§55）。
出力 `/media/aten-22/AT_2TB/dataset/m3ed_rittenhouse_20261027_183108`。
イベント/RGB側9752時刻、Depth有効9746frame/134289031pixel。Depth_GT missing=[]。
完了メッセージはmetadata.jsonとtargets/_SUCCESS存在チェック後。sig-gpu5転送/val indexは未実施。
次は新規追加rootへevents/targetsを転送し、既存ucity_small_loop targetsも同rootへ転送、
既存half_dagrに不足rittenhouseをリンクしてF3 val indexだけ作る。既存train indexを保持。
event_statistics.jsonはval由来なので転送/正規化利用から除外する。DSEC index成功は未受領。

## 別サーバーのM3ED raw/既存targetsを確認（2026-10-27、経緯）

ユーザー指定パス: M3ED raw=`/mnt/ssd-4tb/dataset/m3ed`、追加処理出力の親=`/media/aten-22/AT_2TB/dataset`。
rittenhouse専用の日時付き `m3ed_rittenhouse_<日時>/{events,targets}` を出力親配下に作る手順へ更新。
最新出力先の控えは同じ親のm3ed_rittenhouse_latest.txt。既存成果物は保持。
これらはaten-22側の前処理用パスであり、sig-gpu5の学習用datasetパスと区別する。
実行/完了は未確認。val由来event_statistics.jsonは既存train-only統計へ混用しない。

追加確認（台帳§54）: aten-22のucity_small_loopはtasks=[depth,semantics,pose]、
max_depth_delta_us=50000、Depth保存範囲0.1–200m。Depthを含むことをmetadataで確認。
outputs配下のrittenhouse/metadata.json検索は該当なし（他の保存先の不存在までは未確認）。
rawのあるサーバーでrittenhouseだけ新規rootへDAGR/GEP(percentile90)→Depthを生成する手順を提示。
既存train/ucity_small_loopは再処理しない。新規イベント/targets生成・sig-gpu5転送はまだ未実施。

ユーザー提示treeで別サーバーに全F3昼間train/valのdata.h5/depth_gt.h5があることを確認（台帳§53）。
rawの絶対パスは上記追記で確定。追加ダウンロードを前提にしない。
aten-22の `~/project/research/EventState/outputs/m3ed_downstream` はmetadata.json/_SUCCESS/targets.h5形式。
city_hall/horse/penno_big_loop/penno_small_loop/ucity_small_loopがあり、rittenhouseはない。
既存targetsのtasks/depth内容の互換性はmetadataで要確認。イベントcacheとは別成果物。
次はucity_small_loopのmetadata/tasksを確認、rittenhouseのprepared event metadataを探す。
既存イベントがあればrittenhouse Depth正解のみ追加生成、なければrittenhouseだけDAGR/GEP前処理。
生成先は新規root。val由来のevent_statistics.jsonをtrain-only統計へ混用しない。
sig-gpu5へは不足系列だけ転送し、既存train indexやtargetsを保持してval indexのみ生成する。

## M3ED train index成功、valのrittenhouse正解未完了（2026-10-27、経緯）

M3ED F3 train indexは16,425時刻で成功。valは既存m3ed_downstream/car_urban_day_rittenhouseの
_SUCCESS不在で停止（台帳§52）。正解未生成/部分生成の区別は未確認、ucity_small_loopへ未到達。
RUN_ROOTのtargets/m3ed_train.jsonは保持し、targets一括再実行は既存train indexで拒否されるため避ける。
次はraw data/depth HDF5とprepared eventsの存在確認→新しいval専用rootで2valのdepth準備→
prepare_dense_targets.py --role valだけ実行。旧M3ED targetsは上書きしない。
raw M3ED rootは未確認。DSEC追加取得/index作成成功は今回ログに含まれず未確認のまま。

## Depth正解index作成のDSEC停止・配置確認記録（2026-10-27）

追加の配置確認でdataset配下maxdepth8に視差directory/ZIPは見つからず、calibrationは既存パスに存在（台帳§51）。
RUN_ROOTは `/home/iASL/Arata_repo/EventState/outputs/dense_f3_full_20261027_172342` と確定。
公式train_disparity.zip追加取得を案内する。約12GBは公式ページ表記、実際の取得/展開は未確認。
公式ページの検索索引は確認できたが、この環境からのページ直読はtimeout。
配布URLは既存download_dsec.shと同じtrain_coarse規則を使用する（HTTP到達は未確認）。
既存calibration/統計/smokeは再生成不要。DSECだけのtargets再実行後、M3EDを別途確認する。

サーバーsig-gpu5でtargets段階が最初のinterlaken_00_cのDSEC視差ディレクトリ不在で停止（台帳§50）。
指定rootはdataset/DSEC/train_disparity、探索先はSEQ/disparity/eventまたはSEQ/event。
実際のラベル配置/ZIP存在は未確認。パス違いと未取得を切り分ける必要がある。
既存download_dsec.shはevents/images/calibrationのみで、disparity取得には対応していない。
今回のtargetsは最初のtrain系列で停止し、新しいtarget indexの書き出し前。
この実行列では本学習/Depth評価へ未到達。RUN_ROOTはoutputs/dense_f3_latest_run.txtから復元する。
まずサーバーで読取専用の配置確認を依頼し、split変更やラベル欠損系列の除外はしない。

## 統計生成・Depth用4条件smoke通過（2026-10-27）

ユーザーから統計生成とDSEC/M3ED × baseline/alpha1の4条件smokeが全て通過したとの報告（台帳§49）。
直前提示条件はRGB間隔GEP、F3 train37/train3、seed0・100step。詳細ログ/実出力日時は未受領。
次は同じ統計でsmokeから継続せず各100k stepのclean本学習、F3 train/val Depthの評価。
サーバー用 `tools/run_dense_f3_pipeline.sh` にpretrain/targets/depthの3段階コマンドを追加。
4 backbone、z/h/concatの12 head（50epoch/seed0）、同一headのcontinuous/frame計24評価。
低イベント率は既存train p10で固定、val MAEでhead選択。official testのローカル採点はしない。
M3ED正解の既定参照は既存m3ed_cache/m3ed_downstream。全5系列のdepthが必要。
新規特徴cacheは保持し、自動削除しない。本学習/GT整列/Depth評価はまだ未実施。
Macではbash構文とCLI引数の静的照合のみ。サーバーで実行する手順はdocs/dense_probes.md。

## Depth preflight全通過の報告（2026-10-27、以下はsmoke前の記録）

ユーザーから修正後テストが全て通過したとの報告を受領（台帳§48）。件数/所要時間のログは未受領。
次は既存GEP cacheを使い、DSEC F3 train37とM3ED F3 train3だけで正規化/低イベント率p10を算出。
既存RGB教師cacheを再利用し、baseline/alpha1各100stepのclean smokeを実行するコマンドを提示。
seed0、GPU0で4条件を順次実行する例。統計生成・smokeの実行/完了はまだ未確認。
統計予定: DSEC_cache/dsec_f3_gep_stats.json、m3ed_cache/m3ed_f3_gep_stats.json。
smoke予定: outputs/dense_f3_smoke_<日時>/{dsec,m3ed}_{baseline,alpha1}。
この例は既存RGB間隔GEP入力。DSEC固定20msは別統計と--window-us指定が必要で、混用しない。

## Depth preflightの修正記録（2026-10-27）

ユーザーからサーバーpreflight `6 failed, 47 passed in 13.22s`を受領（台帳§47）。
5件は監査でOmegaConf設定全体をresolveし、compose時にoutput.directoryのHydra resolverが失敗。
監査対象フィールドだけの選択/解決へ修正し、リーク検査は維持。
合成train CLIの1件はstderrが表示されず根本例外未確定。失敗時stdout/stderrを表示するよう修正。
保存名`.dense-XXXX`がPyTorchで空アーカイブ名になる不具合も見つけ、既存atomic_torch_saveへ統一。
Mac stdlib18＋既存split guard8件通過、AST/diff確認。保存往復/失敗時保持のサーバーテストを追加。
修正後Torch/Hydra/合成CLIはサーバー再実行待ち。新しい学習・精度結果はまだない。
次は修正同期→同じ3テストファイルでpreflight再実行。全通過後にtrain統計/clean smokeへ進む。

## Depth／視差評価の実装（2026-10-27、以下は初回preflight前の記録）

ユーザーが、他モデルと比較できる公開splitを維持し、事前学習/下流train・val・testの
リークを防いだ他タスク評価の実装を指示。まずDSEC/M3EDのDepthとDSEC視差を追加。
手順・参照・検証境界は `docs/dense_probes.md`。
F3公開revision 833e2c65233f9787449ce0675ae41e3f6e9c193aのDepth設定から、
DSEC37train/4val、M3ED車載昼間3train/2valをそのまま保存。
公式DSEC41train/12hidden-test、M3ED昼間6labeled-train/2hidden-testの別protocolも監査用に追加。
M3EDのF3 valをtestへ改称しない。公式testのGT/RGBは非公開でローカル採点不可。
M3ED hidden-testのイベントのみ前処理・時刻生成は未対応。ローカル比較はF3 train/valを使う。

`event_state/dense/` と toolsのprepare/cache/train/evaluate/compare_dense_*、
compute_dense_normalization.py、run_dense_pretrain.py、audit_dense_protocol.pyを追加。
特徴はfrozen z/h/concat、headは非再帰2層Conv。Depth/視差指標、同一headの保持/reset比較、
低イベント発生率（train p10以下）と継続時間別の集計を実装。従来の活動画素率も選択可能。
DSECはSemanticの440行cropを流用せず全480x640。M3EDは既存中央352x640で解像度差を明記。
DSEC公式testはdisparity headのuint16 PNG出力経路を追加。提出/公式checkerは未実行。

既存DSEC train41重みはF3の4valを含むため、新strict評価では拒否する。
M3ED旧4train/1valもucity_small_loopの事前学習検証使用がF3 valに重複。
統計も下流trainだけから再計算し、coefficients/系列を新checkpointへ保存する。
旧成果を消さず、clean再事前学習用launcher（既定はコマンド表示、明示--executeで実行）を用意。
factoryの新protocol分岐以外、既存protocolの検査は維持する。
Mac: 新規stdlib16件＋既存split guard8件通過。CLI help・AST・diff確認。
Torch/NumPy/Hydra数値・合成CLI統合テストはサーバー用に追加したが未実行。
実データ整列/実重みの全画角推論/GPU学習/新しい精度結果は未確認。
次はサーバーpreflight→必要GTとprepared系列の確認→train統計→clean smoke。
今回、Optical Flow/Poseの下流headは追加していない。

## 研究目的の明確化（2026-10-26）

ユーザーの主目的は、過去にイベントで観測した物体について、イベント発生が弱まった／途絶えた後も
RGB教師から蒸留した表現とLSTM状態によって認識を保持できるかを検証すること。
非活動領域全般のmIoU改善と、特定物体の時間的保持を区別する。
ユーザーは「イベントが弱まった車が道と推論され、周囲の輪郭から道路を補完しているのではないか」
と問題提起。対象run・系列・時刻・head・seed・動画は未受領であり、原因も現象の定量的確認も未実施。
詳細は台帳§46。既存reset評価は履歴依存を支持するが、観測済み物体の低活動移行後の保持は未検証。
次の診断候補は、同一車両のイベント減少前後でRGB/ラベル・イベント・z/h予測・車/道確率を追い、
同一headのcontinuous/resetを比較すること。新しい学習や評価実装・サーバー実行は未開始。
固定20ms Detection数値の回収も引き続き未完了。

## 最新の数値受領状況（2026-10-23）

GEP20下流は追加系列修正を使って--resumeし全完了（台帳§44）。両モデルのcache removed/all completeを受領。
出力outputs/dsec_gep20_downstream_20261021。12head+Semantic活動別6件。
Semantic活動別数値を受領（§45）: alpha1−baseline全体z+0.068/h+0.033/concat+0.083point。
活動領域は小幅改善、非活動は小幅低下。低活動frame対象0件。単一seedでalpha1の明確な優位性は未確認。
concat全体baseline60.670/alpha1 60.753。約50msより双方約+0.55pointだが、窓短縮の因果効果は未確定。
次はDetection数値の集計・受領。以下の停止/再開待ちは過去記録。

## 2026-10-21の停止・修正記録

GEP20下流はbaseline detection_cache_valでexit1（台帳§43）。サーバーテスト12 passed/3.39s、起動前空き322G。
Semantic3headの学習/評価/活動別とDetection train cache/warpは次stageへ進行。alpha1未到達。
根本例外判明: zurich_city_16_aのtrain/test画像・イベントの揃った物理splitが見つからない。
停止時空き143G、96%。今回の例外は容量ではない。標準train/testに対象系列なし、dsec_det_extraありと確認。
原因は追加系列配置への対応漏れ。RawGEPFeatureSourceがextra/train|testを探索し、datasetの明示sequence_rootで
images/events/calibrationを直接読む修正済み。標準の事前学習探索は拡大しない。
既知の修正前3ファイルhashだけ許可するresume互換を追加、owner/run identityは維持、extra_layout_resume.jsonに監査記録。
完了済みstage/cache/headを保持し同コマンド--resumeで再開。未知の変更や重み/パス差は拒否。
Mac stdlib9テスト/AST/diff通過。追加配置のTorch/実データ確認はサーバーテスト待ち。
完了marker/cacheは保持。コード変更なしなら--resume可能、変更時は保存code identityも確認。

DSEC GEP20 fullのbaseline/alpha1両方complete（台帳§42）。サーバーテスト2 passed/2.01s。
出力outputs/dsec_gep20_full_20261019_235316。両条件のstep_00100000.pt存在をユーザーls出力で確認、各280M。
重みのロード/config/lossと下流精度は未確認。
ユーザーの下流移行指示により20ms raw特徴抽出とrun_hybrid_target_downstream.sh --suite gep20を実装。
既存checkpoint設定から窓を読み、同じDSECSequenceDatasetのraw/rectification経路を再利用。
12head+Semantic活動別6評価、モデル単位でowned cache削除、summary.json/activity_comparison.json生成。
手順docs/dsec_gep20.md。Mac stdlib8テスト+AST/dry-run通過。Torch/実データ下流は未実施。
サーバー用出力予定outputs/dsec_gep20_downstream_20261021。以下のfull未実施は過去記録。

## 2026-10-19の準備・評価記録

ユーザーがGEPの約50ms→20msで同様の学習を希望。DSEC固定20msオンライン事前学習経路を追加。
提案2条件baseline/α1、Hybrid4+4/batch8/clip8、augmentation/dropoutなし、正規化は既存値固定。
RGB教師cacheを再利用、元HDF5からGEPを逐次生成し全量event cache追加を避ける。
tools/run_dsec_gep20_pretrain.py（smoke/full、GPU0/1独立job）、手順docs/dsec_gep20.md。
Mac静的確認のみ。サーバーsmoke/full未実施。下流20ms抽出は未実装、旧cache exporterは誤用を拒否。

state probe全24評価completeのユーザー報告（台帳§38）。サーバーテスト10 passed/2.07s。
出力outputs/semantic_state_probe_20261019/summary.tsv、起動前空き328G。
掲載コードではpaired identityとz不変性チェック通過後にcompleteを表示する。
数値受領・台帳§39へ保存（小数3桁）。continuous全体は旧値と表示精度で一致、z差は0。
h保持の全体差: DSEC h-only+3.832/z+h+4.365、M3ED h-only+2.891/z+h+1.270。
DSEC hの非活動差は約+6.1。M3EDでは活動側の効果が大きく、z+h concat全体-0.164/低活動-0.664。
状態保持の一律優位や「M3ED低活動ほど効く」は主張しない。DSEC低活動frameは対象0でN/A。
ユーザーがM3ED α1のcontinuous活動別評価を承認。新規抽出1回+3head、全領域baselineの既存JSONを再利用。
run_semantic_state_probeに--policies continuousを追加、tools/manifests/m3ed_alpha1_state_probe.jsonで重み指定。
比較ツールtools/compare_semantic_activity_probes.pyは母集団一致を検査し、α1−全領域を出力。
手順docs/semantic_state_probe.md。新出力outputs/m3ed_alpha1_activity_probe_20261019。サーバーでcache/z/h/concat全complete（台帳§40）。
比較数値受領・§41へ保存。α1−全領域のz全体+1.486、活動+0.225、非活動+1.944、低活動frame+2.356。
h/concatも非活動・低活動frameでより大きな改善。単一seedの観察であり機序/有意差は未確定。
新規z37.146は旧37.14701と約0.001point差、原因未検証。旧値と別評価として保存。
次候補は保存config・クラス内訳確認、pretrain seed追加とDSEC同条件比較（未承認）。
Mac stdlib 3テスト・AST・dry-run通過。resetの結果は履歴依存の補足であり、主な損失比較とは区別する。
以下の「未起動」「サーバー待ち」は本報告前の記録。

ユーザーが次の優先項目として(1)状態保持/reset比較、(2)活動別評価を希望。
初期の提案スコープはDSEC/M3ED Semantic validation、既存Hybrid h-only/z+hのbackboneとheadを固定。
continuous（系列境界のみreset）対frame reset（各フレーム前にh/c双方をreset）を同一フレームで比較。
z/h/concatを評価し、zを状態操作に対する対照にする。系列先頭から未ラベルフレームも通す。
同じ活動マスクで全画素/active/inactiveのconfusion matrixと画素数・クラスsupportを集計。
低活動フレーム別はtrainで固定した閾値を使用し、val精度で閾値を調整しない。
低活動は物理的停止の真値ではない。固定headのreset劣化は学習済みモデルの履歴依存を示すが、
状態なしで再学習したモデルに対する優位性とは区別する。
容量対策はvalidationのみ、モデル/方策単位で逐次処理、原則オンライン集計または一時cache再利用。
コード確認: DSEC semantic cacheはcontinuous/frameとinclude-activityあり。
M3ED semantic cacheはcontinuous固定、既存semantic evaluatorには活動別集計がなく追加実装が必要。
統合評価を実装: tools/run_semantic_state_probe.sh/.py、evaluate_semantic_state_probe.py。
M3ED cacheへframe reset/activity保存、活動別metricと入力同一性検査を追加。
4モデル×2方策×3head=24評価、validation cache逐次生成・所有cacheのみ成功後削除。
低活動フレームは今回train閾値推定を行わず、事前固定10%以下（CLI変更可）。
手順: docs/semantic_state_probe.md。Macはstdlibテスト/AST/bash/dry-run検証、Torch/GPUはサーバー待ち。
実験は未起動。実重みでcontinuous値の再現とz不変性を確認してから解釈する。

ユーザーから20ch学習完了の報告あり（台帳§37）。linear/histogramのどちらか、run名・最終step・exportは未確認。
20chはkart向けsubタスクとして区切り、論文本体の次の優先順位を相談中。
提案は既存重みのcontinuous/reset比較と活動別評価→有力条件のpretrain seed追加→3GPU/batch拡大比較。
この順序は提案であり、新しい実験の実行承認・起動はまだない。

実験一覧をdocs/experiment_list.mdへ作成。22系列を整理し、test/val・旧実験/新実験・完了/未確認を分離。
元数値の正本はexperiment_results.md。M3ED α1 z37.14701はα系列内最高であり、
旧Hybrid dropout Linear+CE37.611やDice38.392を含む全実験の最高値ではない。
以下の20ch未完了記述は過去時点の記録。今回の完了報告の対象runは未特定。


histogram fullはpreflight 1 failed/17 passedで学習未開始（台帳§36）。
誤ってGEPへ入った時間境界分岐をvoxelへ移動。none=[start,end)、GEP/linear=(start,end]。
旧histogram統計は不適合としてhistogram_version=2で拒否、新規v2統計を生成する。
ローカル修正済み・静的確認済み、サーバー同期→Torchテスト→v2統計→smoke→fullが次。


20ch `outputs/voxel20_encoder_160_full_20261014_181246` が63,100stepまで進行（台帳§35）。
直近区間loss0.20225–0.21193、projected cosine約0.93、生z cosine約0.06。
linear版と推定、保存config未照合。局所的に安定/緩やかな改善で完全収束とは断定しない。
0.93はprojector後でありexport encoder単体の教師類似度ではない。100k継続を提案。
次はtrain.logのloss/z_cosine/z_projected_cosineの区間平均と学習率・skip状況を確認。
学習lossの停滞だけで下流性能や汎化の収束とは判断しない。


ユーザー指示: kart/OpenEBの時間補間なしを維持し、モデル解像度対応＋EventState補間なし学習を追加。
160/320 histogram preset: 40ms/10bin/[start,end)、sum pooling縮小、padding→固定正規化。
新規統計は解像度別、linear版JSON/重みは混用不可。ランチャー第4引数none、既定linear。
kartにevs_model/evs_contractとportable loaderを追加。モデルJSON→OpenEB full config生成、
センサmoduleにevs_tensor_config明示指定を追加（mission転送は未追加）。
契約2テスト/静的検証通過、既存EVSテストはMac PyYAML不足。Torch/GPU/ROSは未実施。
詳しい実行手順: docs/voxel20_encoder_320.md、docs/kart_evs_encoder_integration.md。
今回OpenEB driverソース/既定configは変更なし。実行中linear学習の停止なし。
DSEC rectificationとkart raw座標の差は残り、完全なセンサ入力一致とは主張しない。


ユーザー指示でkartのDINOv3固定版をEventStateのadc254450203739c8149213a7a69d8d905b4fcfaへ統一。
e2e.repos/contract.pyとkartのpolicy/README/testを変更、stdlib contract3テスト通過。
実checkout/モデルロード/ONNX/Jetsonは未検証。旧RGB成果物のSPEC拒否を維持し移行条件を文書化。
以下のkart未変更/commit相違は変更前の調査記録。EVS入力仕様の対応は別途必要。


ユーザーは20ch学習完了後、kartのRGB DINOv3 E2Eを模倣してEVS encoderを実装する方針。
kart現行コードを読み取り、接続計画をdocs/kart_evs_encoder_integration.mdへ保存。
OpenEB既定tensorと学習表現は未一致（補間/bin・空間処理・窓・正規化）。
DINOv3固定commitもkartとEventStateで異なる。EVS用入力契約とモデル版を明示して接続する。
今回kart側は未変更。20ch smoke終了のユーザー報告あり、ログ/exportは未受領。
fullコマンド提示済み、起動/完了は未確認。


20chサーバーpreflightの4テストファイルが `15 passed in 3.58s`（ユーザー提供ログ、台帳§34）。
/home空き333G。次は未作成ならraw train41固定統計生成→160版100step smoke。
実DSEC/GPU学習・exportはまだ未確認。以下のpreflight未実施記述は今回の報告で更新。

ユーザーが一旦activity ablationから20ch固定RGB教師蒸留の実行へ進むことを希望。
直近の解像度要望に合わせ、まず160×120（上下padding後160×128）の手順を提示。
サーバーでpreflight→未作成ならraw train41統計生成→100step smoke→100k full。
GPU0・単体encoderのz蒸留、LSTMなし、オンラインイベント/教師、全量cache不要。
既存alpha結果は保存済み、追加seed/reset検証は後続候補として残す。20ch実行ログはまだ未受領。

activity-alpha下流21 headが全complete、各モデルcache removed、all completeとユーザー報告（台帳§32）。
出力 `outputs/hybrid_activity_alpha_downstream_20261011`。
DSEC alpha0/0.5/1 × Semantic/Detection × z/h/concat=18、M3ED alpha1 × z/h/concat=3。
全21評価JSONを受領し元JSON保存・台帳§33に既存M3ED6件を含む27欄を記録。
今回α表の最高: DSEC Det α1 z=36.91390、DSEC Sem α0.5 concat=60.32212、M3ED α1 z=37.14701%。
DSEC Detの既存全領域z+h concat37.06807は維持、M3EDは旧soft z36.99275比+0.15426 point。
DSEC Sem α0.5 concatとα0 concat差は+0.02777 pointで単一seedの優位未確定。
次候補は有力αのseed追加・continuous/reset対照。20ch準備と別のGEP系評価として管理。
今回 `$PRETRAIN` の展開値は未確認（予定はhybrid_activity_alpha_full_20261009_021017）。
以下のactivity-alpha「下流未起動」は過去の準備記録。今回の完了報告で更新。


2026-10-12: ユーザーがRGB DINOv3固定教師→20ch event encoder蒸留を選択。
320×240、DSEC train41、z蒸留、temporal identityでencoder単体重みを作る準備を追加。
`configs/experiment/voxel20_encoder_320.yaml` と `tools/run_voxel20_encoder.sh`。
rawオンラインvoxel/オンライン教師により全量cache不要。raw逐次固定統計ツールとencoder exportを追加。
学習augmentation/dropoutなし、Hybrid4+4、clip8、100k、checkpoint10k。
再帰状態はないのでHybridの記憶効果を測る実験ではない。
EventStateの時間線形補間+bilinear縮小を使用し、kartの補間なし40ms tensorとは未互換。
入力契約と固定係数を重みに添付。手順・制約は `docs/voxel20_encoder_320.md`。
Mac静的確認のみ、サーバーpreflight→統計→100step smoke→fullが次の作業。学習未起動。

2026-10-12追記: ユーザーがkart等への重み移植と学習後の動画可視化を要求。
exportにEventState非依存の `event_encoder_model.py` を同梱するよう追加。
公式固定版DINOv3＋torchでstrictロード、入力前処理とtokens/map出力APIを提供。
`tools/visualize_voxel20_encoder.py` はexport重みからRGB/events/z-PCA動画を逐次生成。
基底・色範囲は動画内固定、全量特徴cache不要。移植先実動作と動画生成は未検証。
サーバーpreflightにはportable load/前処理一致/出力一致/欠損キー拒否テストを追加。

2026-10-12追記: 160×120学習を追加。ランチャー第3引数160で選択、既定320。
全画角を160×120へresizeし、RGB/eventsとも上下4px raw-zero paddingして160×128入力。
80 tokens、feature map384×8×10。padding後にイベント固定正規化を適用。
content寸法とモデル入力寸法を分けてcheckpoint/exportに保存。portable loader/動画も両解像度対応。
同じresize前train41統計を再利用可能。padding境界patchも蒸留lossに含む。
Mac静的確認のみ、サーバーのTorchテストとsmokeは未実行。

以下は検討時点の経緯。

2026-10-12: ユーザーは20ch tensor入力ViTの事前学習重み作成を以前から希望し、storageを懸念。
大量の既存cache削除や全量20ch cache生成は今回まだ決定していない。
コード上DSECはevent_cache_dir=nullならrawイベントから各窓をvoxel化できる。
既存GEP/教師cacheを残し、raw→20chオンライン生成で容量を抑える案を検討する。
固定正規化統計ツールは現状全train41のvoxel cacheを読む仕様なので、raw逐次統計経路の追加が必要。
教師cacheは入力表現と独立だが教師時刻/幾何整合を維持する。JetPilot完全互換は未実装。
20ch旧experimentはnonzero_standardizeを上書きするため固定正規化presetとの組合せに注意。
ユーザー指定のkartを読み取り確認: openeb_tensor_cuda_async.yamlは20ch/212x120、
10bin/極性別/polarity_major/時間補間なし/40ms窓/4ms stride。
kart RGB経路は424x240→212x120 resize→正規化→224x128中央padding（左右6/上下4）。
このpadding契約はRGB経路のもの、20ch学習へは明示的な実装/教師対応の検証が必要。
212x120の20ch FP16は約0.970MiB/frame、10万frame約94.8GiB（付帯情報を除く）。
480x640全量保存の約1/12.1。低解像度ならcache方式も再検討可能だが総frame数と教師整合が未確定。
入力patch embeddingは20ch化に伴い再初期化、全体scratchとは異なる。学習・容量整理は未実施。

activity-alphaの新規4条件fullが全complete/all completeとユーザー報告（台帳§31）。
出力: outputs/hybrid_activity_alpha_full_20261009_021017。
DSEC alpha0/0.5/1、M3ED alpha1の正常終了。最終checkpoint存在・ロード・lossは未確認。
次は100k重み4件と現在の空き容量を確認し、下流shの--suite activity-alphaで21 headを実行。
予定出力outputs/hybrid_activity_alpha_downstream_20261011、専用scratch hybrid_activity_alpha_20261011。
下流は未起動。M3ED alpha0/0.5の既存6 head再利用を含め27欄を比較する。
以下の未実行記述は準備時点の経緯。

ユーザーが次のactivity重みablationへ進むことを承認。既存ランチャーに`--suite activity-alpha`を追加。
新規4条件: GPU0 DSEC alpha0、GPU1 DSEC alpha0.5、GPU2 DSEC alpha1→M3ED alpha1。
M3ED Hybrid alpha0/0.5は§23の既存結果を再利用。Random DSECの旧結果は主比較へ混ぜない。
zはactiveのみ、h重みはinactive1/active alpha、重み和正規化。alpha1も全域z+hとは別条件。
Hybrid/no augmentation/no dropout/seed0、DSEC8/clip8、M3ED4/clip16、full100k、checkpoint10k。
事前学習出力prefixはhybrid_activity_alpha_<stage>_<timestamp>。
下流shも`--suite activity-alpha`対応: 新規4モデルの計21 head（DSEC18＋M3ED3）、valのみ。
新規output/cacheルートで順次処理、全head成功後のモデルcache削除・resumeを継承。
既存M3ED6件と合わせたalpha表は27欄。activity thresholdや全体のz/h loss比は今回変えない。
stdlib9テスト通過。Hydra/Torch合成検証を両suiteへ拡張しサーバーpreflightで実行。
MacではMLテスト/学習未実行。次は同期→smoke（skip-testsなし）→full→下流。

DSEC Hybrid h-only追加6 headの全評価工程、complete and cache removed、all completeを
ユーザー提供ログで確認。出力: outputs/hybrid_h_only_downstream_20261006（台帳§29）。
Semantic/Detection各z/h/concat、既存100k h-only重みを使用。全6評価JSON受領（台帳§30）。
DSEC h-only Det z/h/concat=34.36370/36.08733/35.67439%、Sem=59.42277/60.17204/60.23975%。
元JSONはdocs/evaluation_records/hybrid_h_only_downstream_20261006_metrics.jsonへ保存。
今回18 head＋既存M3ED z+h3件で3タスク×7欄の単一seed validation基本表が完成。
Det最高はz+h concat37.06807、DSEC Sem最高はh-only concat60.23975（z+h concat比+0.14261）。
h-onlyのhはzを全3タスクで上回るが、h-onlyのzがz-onlyのzを上回るのはM3EDのみ。
長期記憶因果・小差の有意性は未証明。次候補はseed追加/reset対照/activity重みablation、未起動。
以下の追加評価未起動・候補確認待ちは過去の経緯。

Hybrid新規4モデルの下流12 headが全complete、モデルごとのcache removed、all completeの報告あり。
出力: `/home/iASL/Arata_repo/EventState/outputs/hybrid_target_downstream_20261004`（台帳§26）。
DSEC z-only=Semantic/Detection各z、DSEC z+h=各z/h/concat、M3ED z-only=z、h-only=z/h/concat。
既存比較モデルを加えるオプションは未指定。DSEC h-onlyとM3ED z+hの9 headは今回に含まない。
全12評価JSONを受領し台帳§27とdocs/evaluation_records/hybrid_target_downstream_20261004_metrics.jsonへ保存。
DSEC Det z-only z=34.97487%、z+h z/h/concat=34.57715/35.55526/37.06807%。
DSEC Sem z-only z=59.55237%、z+h z/h/concat=59.70888/59.39196/60.09714%。
M3ED Sem z-only z=34.85108%、h-only z/h/concat=36.09034/36.17936/36.38303%。
M3ED h-onlyのzはz-only比+1.23926 point、同h-only内h−zは+0.08902。
既存全域z+h（§23）よりh-onlyが同じ入力3比較で高い。activity soft z=36.99275が依然最高。
DSEC concat利得は入力次元/容量差を含む。長期記憶効果・単一seedの有意差は未証明。
次はDSEC既存Hybrid h-onlyの設定と同validation指標を照合し不足probeを埋める。
ユーザーが次の評価実行を希望。下流runnerに`--only dsec_h_only`を追加し、
`--dsec-h-checkpoint`指定で既存4モデルを再実行せずDSEC Semantic/Detection各z/h/concat計6 headを実行可能。
新しいoutput/cacheルートを使う（完了済みrunへモデルを追加してresumeするとidentity不一致）。
outputs/dsec_hybrid_aug/hybrid_noaug_cache/checkpoints/step_00100000.pt（276M）と保存configをユーザー提示で確認。
seed0/h-only/Hybrid4+4/clip8/train41/正規化/教師/モデル/optimizer/100k/no aug/no dropoutは
今回の起動設定と整合。checkpoint保存周期のみ旧1000対新10000、コードrevision一致は未確認。
空き348Gを再確認。下流6 headを新規outputs/hybrid_h_only_downstream_20261006へ実行する段階。
cacheはdataset/downstream_scratch/hybrid_h_only_20261006。新規評価は未起動。
モデル選択のdry-run・未指定checkpoint拒否を含むstdlib5テストが通過。
以下の下流未起動・容量確認待ちは過去の経緯。

ユーザー提供ログでHybrid新規4条件のfull全complete/all completeを確認（台帳§25）。
出力: `/home/iASL/Arata_repo/EventState/outputs/hybrid_targets_full_20261001_231617`。
DSEC z-only/z+h、M3ED z-only/h-onlyのプロセス正常終了。
追加lsで全4条件のstep_00100000.pt存在を確認（265M/280M/265M/275M）。ロード・lossは未確認。
/home空き91G（98%使用）。現下流shはDSECモデル内でSemantic＋Detectionの変換前後cacheを
全head成功まで保持するため、91Gで足りるとは未確認。既存cache容量を調べてから12 headを実行する。
下流は未起動。activity損失重みのablationは今回4条件＋下流の後の候補として保留。
追加du報告: DSEC教師410G/events275G、Semantic特徴112G、Detection特徴activity_20260923_hが372G。
M3ED Semantic特徴は323G、うち評価済みactivity_random_hybrid_20260930が258G（Random/Hybrid各129G）。
容量整理の第一候補はこの258Gの再生成可能な特徴のみ。結果・head/事前学習重み・入力/教師/targetは保持。
削除実施は未確認。追加duでDSEC Detectionは3条件各124G（rectified64G＋dsec_det61G）と確認。
同次元・同frame数なら今回z+hのDetectionは約248–250G、Semantic等を含め開始空き330G以上が目安。
厳密な上限ではない。M3ED特徴削除後の想定349Gなら収まる見込みだが実df確認が必要。
続報dfで/home空き348G・使用率90%を確認。上記の容量確認待ちは解消。
推定上は下流12 headを開始可能。実ピーク容量・下流起動/完了は未確認。
以下の230705 run失敗・再実行待ちは過去の経緯で、今回の正常終了とは区別する。

Hybrid蒸留対象4条件のfull起動後、ランチャーが子プロセスの非ゼロ終了を検出して停止した報告あり。
出力: `/home/iASL/Arata_repo/EventState/outputs/hybrid_targets_full_20261001_230705`。
`--stage full --skip-tests`、DSEC z-only/z+h・M3ED z-onlyの起動表示まで確認。
追加ログでDSEC z+hのHydra合成エラーを確認: dataset.activity_maskがstructに存在せずoverride失敗。
DSEC z-only/M3ED z-onlyはruntime/cache検証開始まで確認、学習step到達は未確認。
ランチャーを `++dataset.activity_mask=false` に修正し、キー有無の両方に対応。
ランチャーは1条件失敗時に他の実行中プロセスも終了させる設計。全4条件完了とは扱わない。
次は修正版をサーバーへ同期し、preflight付きsmoke→成功後fullを新規出力へ実行する。
サーバー再実行・下流起動は未実施。

### 今後の研究方針（ユーザー指定）

ユーザーが事前学習後の下流一括shと、成功したモデルの新規下流cache自動削除を明示承認。
`tools/run_hybrid_target_downstream.sh`（stdlib Python本体あり）を追加。
必須: --pretrain-root <hybrid_targets_full実出力> --output-root <新規結果> --cache-root <新規専用scratch>。
標準は今回4モデル、DSEC Semantic/Detection・M3ED Semanticの計12 headを順次実行。
既存比較モデルも含める場合 --dsec-h-checkpoint と --m3ed-zh-checkpoint を追加し計21 head。
既存h-onlyの設定整合は別途確認。既存M3ED z+hの結果は取得済みで、再実行は必須ではない。
デフォルトGPU0、--gpuで変更。容量優先のため同時に1モデルのみ。z-onlyはz、他はz/h共用→z/h/concat。
Frozen、seed0、50epoch、FP16、Semantic Linear+CE/batch8、Detection dsec-det/batch16。
DSECはtrain/valのみ（Semantic6/2、Detection41/6）、M3ED train4/validation1。testは実行しない。
Detectionはrectified→公式座標へ変換し評価。モデル成功後に専用cache全体を削除。
所有marker・run identity・symlink拒否で削除範囲を固定し、全headのbest/last ZIP CRCと
有限なvalidation指標を確認してから削除する。完全なTorchロード保証ではない。
結果/ログ/重みはoutput-rootへ保持。M3ED入力・教師・ラベルや既存特徴cacheは削除対象外。
--resumeは同一設定・入力checkpoint hashを検査して完了モデル/工程をskipし、headはlast.ptから再開。
既存trainerの再開方式を使うため、中断なし実行との乱数列の完全一致は保証しない。
失敗時はそのモデルのcacheを保持。DSEC1モデル分のrectified/公式座標特徴等のピーク容量は必要。
Macではstdlib4テスト（CLI計画、削除保護、結果検証、失敗→再開の模擬処理）とshell構文を検証。
実データ・GPU実行は未実施。事前学習完了後に新規専用パスを指定して起動する。

ユーザーが4条件のaugmentation/dropoutなしを承認し、実行準備を依頼。
`tools/run_hybrid_target_ablation.py` を追加（既定smoke、--stage full、--dry-run、--skip-tests）。
GPU0=DSEC z-only、GPU1=DSEC z+h、GPU2=M3ED z-only→M3ED h-only（同GPU順次）。
Hybrid、seed0、全域cosine+二乗L2、DSEC Random4+Stream4/clip8、M3ED2+2/clip16、FP16。
100k step、warmup1000。smokeは100step/warmup10で、fullへ重みを継続しない。
DSEC train41・val無効、M3ED train4/val1・train4統計を検証してコピー、val周期1000。
モデル構成は全てLSTMで揃え、新しいz_distill_lstm presetはh損失無効。z-onlyのhは下流不使用。
全領域のz+hは既存h_distill_lstm_zloss、h-onlyはh_distill_lstm presetを使う。
出力は `outputs/hybrid_targets_<smoke|full>_<日時>/<dsec_z_only|dsec_z_h|m3ed_z_only|m3ed_h_only>`。
ログはルートlogs、起動コマンド全体はlaunch.json。保存は1万stepごと、最終step_00100000.ptを下流へ使う。
既存出力上書き拒否。起動前20GiB空きを要求。下流特徴の容量はこの予算に含めない。
事前学習のみを起動するランチャーであり、下流抽出は自動起動しない。完了後に最終重みと容量を確認し、
DSEC Detection/Semantic、M3ED Semanticの不足probeを実施する。
Macではstdlibテスト2件（両stageの計画/不正値拒否・模擬子プロセスでGPU順次実行/上書き拒否）と
AST検査が通過。Hydra/Torchの設定・勾配テストを追加し、サーバーsmoke前にpreflightで実行する。
実学習・ML依存テストは未実行。サーバーでは変更ファイル一式を同期しsmoke→fullの順に実施。

ユーザーは不足4条件＋下流タスクを進める案を提示：DSEC Hybrid z-only/z+h、
M3ED Hybrid z-only/h-only。基準batch（DSEC8、M3ED4）、全域蒸留、事前学習augmentation/dropoutなしで
蒸留対象を比較する方針案。DSEC既存Hybrid h-onlyは設定照合後再利用、M3ED既存Hybrid baseline_e2も再利用。
新規4条件の起動は未実施。z-onlyもsamplingを合わせるが状態保持を学ぶ条件ではない。
下流はDSEC Detection/Semantic、M3ED SemanticでFrozen probe、z-only→z、他→z/h/concat。
ユーザーからaugmentationの効果について質問あり。台帳§7ではDSEC augの下流完了報告はあるが
mAP未転記のため効果未判定。サーバーのoutputs/dsec_detection_frozen_hybrid_aug_online配下の
test_metrics.jsonを取得して比較する。既知の事前学習loss悪化のみでaug無効とは判断しない。
event dropoutの小幅改善と空間augmentationは別要因として扱う。

今後の時系列モデル事前学習はHybridを標準とする。Random-onlyの新規比較は原則追加せず、
既存結果をablationとして保持する。Hybrid内のRandom枝は維持し、pure Streamへの変更ではない。
系列境界のreset、clip境界のdetachも維持する。これは研究方針であり既存再現用configの既定値は未変更。
ユーザーは初期DSEC-Det実験のHybridでの再検証と、3 GPUを1学習に使う大batch検証を検討している。
過去値はE0 z=37.852%、E1 h=38.693%、E2 h=36.869%、Hybrid h-only=39.209% mAP。
従ってh-only Hybridは既評価だが、z+h/活動分担の結論をHybridへ一般化する検証は残っている。
提案順序：まず従来batch/clip/splitでHybrid h-only・全域z+h・activity候補を比較、
次に有力条件を固定してeffective batchを比較する。全て未起動。
現在のtrain.py/training経路にはDDP・distributed sampler実装なし。3 GPUの既存運用は独立3実験。
gradient_accumulationは実装済みだが、Streamでは連続clipを同じ更新に蓄積するため、
独立系列を増やすDDP batch拡大と同一ではない。DDPには系列をrankごとに分けるsampler、
状態のrank内保持、全rankの更新同期・保存/評価制御が必要。
batch拡大とHybrid導入を同時に変えず、総観測frame数とoptimizer更新数を併記する。
既存testを繰り返し設定選択に使わず、Detection valを用いる。低活動continuous/reset評価も残す。

### 論文ablationの計画（2026-10-01、未起動）

ユーザーはDSEC/M3EDを基盤として、(1)global batch 1倍/3倍と1 GPU/3 GPU、
(2)Random/Hybrid、(3)蒸留対象z/h/z+h、(4)タスク、(5)Scratch/Fine-tuning/Frozenを整理したい。
特にh-only蒸留後のzと、z+h蒸留後のz/h/concatを調べる意向。
Hybridを主設定、Randomはsampling ablationとし、条件の揃った既存結果を優先利用する。
Randomの劣位・Frozenの優位・M3EDでHybrid効果が大きいことは予想であり、全設定への確定事項ではない。

中心となる表は事前学習蒸留対象×下流入力。z-only→z、h-only→z/h/concat、
z+h→z/h/concatの計7 headをdataset/taskごとに比較する。
z-onlyの未学習temporalをh/concatの主比較に入れない。h-onlyでもh lossからencoderへ勾配が流れ、
raw zは学習される。z projectorは未学習なのでその出力をz probeとして使わない。
concatは次元/パラメータ数が増えるので、同じ入力同士で比較し容量差にも注意する。
全域蒸留の対象比較と、activity hard/softの領域分担比較は別の軸として扱う。

追加実験の優先順位案:
1. 既存h-only Random/Hybridのcheckpoint・正規化・splitを照合し、まずz probe、必要ならconcatを追加。
   DSECではh-only hとHybrid hが既評価。M3EDの旧h-onlyは新train4統計と異なり得るため、
   最新z+h結果との厳密比較には設定照合後に必要なh-onlyだけ再学習する。
2. Hybrid・基準batchで蒸留対象×probeの不足欄を埋める。DSEC Detection/Semantic、M3ED Semanticを主対象。
   同じpretrain checkpointを複数タスクへ転用し、下流FTしたbackboneを別タスクへ混ぜない。
3. 代表条件でglobal batchを比較。従来基準はDSEC8/M3ED4で、3倍候補は24/12（下流batch8と区別）。
   GPU数とglobal batchを同時に変えた比較は複合効果。DDP動作確認は可能な範囲で同一global batchも確認。
   同じ100k stepでは3倍の入力を消費するので、総frame予算を揃える比較と最大性能探索を分ける。
   学習率・schedule・総更新数・総frame数・Random/Stream比・系列数・GPU時間を記録する。
   M3ED train4では1系列1streamの現samplerでstream batch6を構成できない。
   系列重複、区間分割、勾配累積はそれぞれ独立性/履歴/更新間隔を変えるので単純な3倍DDPとは呼ばない。
   この設計とDDP実装が確定するまでは3 GPUの本学習を起動しない。
4. 有力条件のhead seed追加、低活動subsetと同じheadのcontinuous/reset対照を実施する。

Hybrid効果は同条件の絶対差（point）を主とし、相対改善率100*(Hybrid-Random)/Randomも併記。
dataset間では共通Semantic・同じhead/lossで比較するが、ラベル品質/分布等も違うため、
差を停止頻度だけに帰属しない。停止区間や活動率別の検証が必要。
Scratch/FT/FrozenはDSEC Detectionで既存証拠あり、追加優先度は低い。
最終HybridやM3EDへの一般化を主張する場合のみ代表条件で追加確認する。
過去スコアは条件付きで有効。大batchで改善なしでも普遍的な最高値とはしない。

### M3ED下流結果の詳細

ユーザーの --resume-cache 実行ログでRandom3条件→Hybrid3条件の全completeを確認。
Frozen Semantic h/z/concat計18 headが完了した報告（詳細は台帳§22）。
出力: `outputs/m3ed_semantic_activity_random_hybrid_20260930/<random|hybrid>/<条件>/<h|z|concat>/seed_0/validation_metrics.json`。
seed0・Linear+CE・50 epoch・batch8・FP16・continuous・既存train4/validation1。
18件のJSONを受領し台帳§23へ記録。全件3,218,555,646評価pixels、11クラスIoU平均も整合。
mIoU（%、h/z/concat）はRandom baseline=34.62334/35.46450/35.22061、
Random hard=35.84324/36.23875/36.30305、Random soft=35.29993/35.97274/35.95024、
Hybrid baseline=34.97230/35.66049/35.51019、Hybrid hard=35.94215/36.54401/36.50717、
Hybrid soft=36.08211/36.99275/36.78864。
Hybridは同条件Randomを全9比較で上回る。最高はHybrid soft z=36.99275%、
同じHybrid baseline z比+1.33227 point。単一pretrain/head seed・単一val系列で有意差未検証。
hは全モデルでz未満、concatのz超えはRandom hardのみ。長期記憶改善はまだ証明されない。
best epochはJSONの0始まりを+1で解釈。hは6件中5件がepoch50、concatは5件がepoch5。
次の提案は低活動subset・同じheadによるcontinuous/reset評価、必要に応じhead seed追加。
resetは特徴再計算が必要。追加評価は未起動。
下記の停止・削除・再開待ちは過去の経緯。削除実績・現在空き容量は未確認。

### 2026-09-30の容量整理・再開経緯

ユーザーの整理dry-runで指定4組・計12条件の中間checkpoint 1,080個、290.75 GiB（logical size）が
削除候補と確認できた。各条件90個、通常24.28 GiB、z-only22.99 GiB、Hybrid各24.50 GiB。
まだdry-runで削除未確認。次は同じ4組へ--apply→dfで回収確認→容量に応じ下流--resume-cache。

ユーザーが過去cache/checkpointの取捨選択・削除を許可。まず完了済み事前学習の中間重みを整理する。
`tools/prune_intermediate_checkpoints.py` を追加（既定dry-run、--applyで削除）。
対象提案はdsec_activity_full_20260923_000937、dsec_activity_h_relaxation_full_20260925_182735、
m3ed_activity_full_20260927_192110、m3ed_activity_hybrid_full_20260929_131030の4組。
各checkpoints内に100k最終重みのZIP構造・data.pklがある場合のみ、100k未満のstep重みを
1万step間隔へ間引く。10k刻み・最終・最新・best・非stepファイル・symlinkを保持する。
ZIP確認はTorchロード保証ではない。ログ/指標/下流head/cacheには触れない。
削除候補と結果をoutputs/checkpoint_prune_<timestamp>.jsonlへ保存。
一時fixtureでdry-run不変、削除対象、未完了run/cache/best保護とauditをstdlib検証済み。
サーバー削除・回収容量は未確認。容量確認後に--resume-cacheで下流抽出を再開する。

追加ログで容量枯渇を確認：特徴のtorch.save中にiostream error、/home空き831M（100%）、
inode使用1%。新規Random特徴cacheは各23G、合計68G。削除・移動は未実施。
次は別filesystemの空きと事前学習checkpoint群の容量を確認し、容量確保後に再開する。
ランチャーに --resume-cache を追加（途中特徴再利用・ログ追記、既存head出力は上書き拒否）。
系列forwardは状態を再構築するため先頭から実施する。構文・dry-run通過、実サーバー再開は未実施。
以下の「原因未確定」は追加ログ受領前の記録。

下流ランチャーをユーザーが起動したが、Random全3条件がfailedで終了しHybridへ未移行。
起動前/homeは空き68G・使用率98%。容量不足はユーザーの推測で、例外ログ未受領のため未確定。
次は `outputs/m3ed_semantic_activity_random_hybrid_20260930/logs/random_<条件>.log` 末尾と
停止後df（容量/inode）・新規cacheのduを確認。再実行は既存ルート拒否になるため診断後に準備する。
入力・教師・target等のM3ED既存cacheは削除しない。下記「下流未起動」は起動前の記録。

Hybrid全3条件もユーザー提示ログでcompleteを確認。出力は
`outputs/m3ed_activity_hybrid_full_20260929_131030`。最終step・重みの存在とロードは未確認。
Randomは最終100k・各277M確認済み。ユーザーの指示で下流Semanticへ移行する（台帳§22）。
`tools/run_m3ed_semantic_activity_comparison.sh` を準備：全6最終checkpointの存在確認、
Random3条件→Hybrid3条件、各GPU1ジョブ。各モデルのcontinuous z/hを共用しh/z/concat計18 head。
Frozen Linear+CE、seed0、50 epoch、batch8、FP16、既存train4/validation1・11クラス疑似ラベル。
test不使用。出力prefixは `outputs/m3ed_semantic_activity_random_hybrid_20260930`、
cacheは `m3ed_cache/semantic_features/activity_random_hybrid_20260930`。空き容量確認後サーバーで実行。
exporterのtrain抽出が事前学習split検査に拒否される問題を修正（元split検証後に抽出loaderを構築）。
Macの構文・dry-runは通過、ML依存検証・下流起動は未実施。以下の未起動記述は過去の経緯。

### 2026-09-29までの経緯

M3ED activityの本番事前学習について、ユーザー提供ログでbaseline_e2 / activity_only /
active_z_h_softの全3条件のcomplete表示を確認。出力ルートは
`/home/iASL/Arata_repo/EventState/outputs/m3ed_activity_full_20260927_192110`。
`--event-statistics /home/iASL/Arata_repo/dataset/m3ed_cache/half_dagr/event_statistics_train4.json
--stage full --skip-tests` を指定。詳細は実験台帳§21。
後続ログで全条件100k stepと最終checkpoint各277Mの存在、launch.txtのbatch4・seed0を確認。
Random clip16、train4/validation1。保存config・ロード・下流精度は未確認。
最終loss・勾配は有限だが、末尾にbaseline/soft各1件のoverflowあり。詳細は台帳§21。
ユーザーは長い状態保持を学ばせるためHybridでも学習する方針を表明。
`tools/run_m3ed_activity_comparison.sh --sampling hybrid` を追加。同じ3条件をGPU0/1/2で、
Random2＋Stream2、clip16、等重み、100k、同じtrain4統計・split・DINO初期値から新規学習する。
Streamはclip間で状態を保持しdetachする。勾配の範囲は16フレームのまま。
出力prefixは `m3ed_activity_hybrid`。既定Randomは維持。Hybridは未起動。
Macでは構文・両samplingのsmoke/full dry-run・不正引数拒否を確認。
Torch/Hydra・streamテストはサーバーpreflightで実施する。
次はサーバー同期→Hybrid smoke→full。その後同じ最終stepでFrozen Semantic比較、
低活動subset・continuous/reset評価へ進む。下流起動報告はない。
ユーザーがRandom/Hybridの両事前学習完了後にSemantic Segmentation評価へ移行する方針を明示。
Hybrid Stream経路をコード確認：各系列の最初の有効frame1から16刻みの非重複clipを読み、
系列名ごとに状態を保持・detach。系列の選択順だけshuffleし、系列内順序は維持する。
新系列・epoch境界でreset、Random側は独立clipでStream状態を変更しない。
frame0は先行イベント窓がなく対象外。Streamでは末尾16未満の端数を除外するため、
全フレームを必ず消費する仕様ではない。学習max_steps到達時も系列途中で終了し得る。
stdlibだけで実samplerクラスを抽出し100 seed×3 epochの順序・被覆・lane継続を検証、通過。
実データ・Torchによる状態継承の実行確認は今回未実施。コード上、想定した連続読み込みを妨げる不具合は見つからなかった。
以下の2026-09-27時点の「M3ED未起動」「統計再計算→smoke」は過去の経緯であり、
現在の状態はこの最新状況を優先する。M3EDキャッシュは引き続き保持する。

## 1. 研究の中心

イベントカメラの現在特徴 `z` と、LSTMの時系列状態 `h` にRGB基盤モデルの知識を蒸留し、
物体検出・Semantic Segmentationなどへ転用可能な汎用表現を学習する。

現在の中心仮説は次のとおり。

- `z` は現在イベントが活発な領域を表現する。
- `h` は過去の観測を保持し、現在イベントが少ない領域を補完する。
- Random clipだけでなくStream/TBPTTを混ぜるHybrid学習で状態継承を学ばせる。
- ただし現結果ではHybridの改善は小さく、長期記憶が獲得された証拠はまだ弱い。
- 次の主実験はactivity-awareな `z/h` 複合蒸留である。

ScaleEvent（CVPR 2026）は高activity領域だけをRGB教師へ蒸留する。EventStateではこれを拡張し、
`z`をactive領域、`h`をinactive領域へ蒸留する。ただし一度も観測されていない領域への
無理な蒸留を避けるため、将来的には「現在inactiveかつ過去Kフレームでactive」の
history-aware maskを検討する。

詳細仕様は `docs/scale_event_distillation.md` を参照する。

## 2. 学習サーバーの固定パス

```text
repository:
/home/iASL/Arata_repo/EventState

DSEC root:
/home/iASL/Arata_repo/dataset/DSEC

DSEC GEP-RGB event cache:
/home/iASL/Arata_repo/dataset/DSEC_cache/events/gep_rgb

DSEC DINOv3 teacher cache:
/home/iASL/Arata_repo/dataset/DSEC_cache/dinov3_vits16

DINOv3 ViT-S/16 checkpoint:
/home/iASL/Arata_repo/models/dinov3/dinov3_vits16_pretrain_lvd1689m-08c60483.pth

M3ED prepared event cache:
/home/iASL/Arata_repo/dataset/m3ed_cache/half_dagr

M3ED DINOv3 teacher cache:
/home/iASL/Arata_repo/dataset/m3ed_cache/dinov3_vits16_640x352

M3ED downstream targets:
/home/iASL/Arata_repo/dataset/m3ed_cache/m3ed_downstream
```

GPUはTesla V100 32 GBが3台で、通常 `CUDA_VISIBLE_DEVICES=0,1,2` を使う。

## 3. 事前学習条件の呼称

| 条件 | 蒸留 | 時系列 | dropout | sampling |
|---|---|---|---|---|
| E0 | `z` | なし | なし | Random |
| E1 | `h` | LSTM | なし | Random |
| E2 | `z+h` | LSTM | なし | Random |
| E3 | `h` | LSTM | あり | Random |
| E4 | `z+h` | LSTM | あり | Random |
| Hybrid | `h` | LSTM | 条件による | Random + Stream |

Randomはclipごとに状態を初期化してclip内BPTT、Streamは状態をclip間で継承し境界でdetachするTBPTT。
Hybridは両方のmicro-batchを同じoptimizer stepで学習する。

## 4. DSEC分割と漏洩方針

事前学習は必ず `dataset=dsec_det_train41` を用いる。DSEC-Det公式train 41系列のみで
100,000 stepのfinal fitを行い、事前学習validationは無効。公式Detection val/testと
Semantic testを事前学習へ入れない。

- Detection: train 41 / val 6 / test 13。
- Semantic開発: 公式train 8系列をtrain 6 / val 2に分けてepoch選択。
- Semantic最終: 8系列でheadを再学習し、公式test 3系列で評価。
- Semantic開発valの `zurich_city_07_a`, `08_a` はラベルなし事前学習には含まれるが、
  公式trainに属する。公式testは未使用。

正確な系列名は次を参照する。

- `tools/manifests/dsec_det_official_split.yaml`
- `tools/manifests/dsec_semantic_split.yaml`

## 5. 主要結果の要約

詳細値と出力パスは `docs/experiment_results.md` を正本とする。

### DSEC Detection（Frozen backbone）

- E1 `h` Random: mAP `0.38693`
- Hybrid `h` Random+Stream: mAP `0.39209`
- Hybridは対応するE1より `+0.00516`。
- Scratch no-memory: `0.25065`、Scratch LSTM: `0.26290`。
- 全層Fine-tuningはFrozenを上回らなかった。

### DSEC Semantic（Frozen）

- E1 Linear+CE: mIoU `0.60383`
- Hybrid Linear+CE: mIoU `0.60843`
- Hybrid GEP patch+CE+Dice: mIoU `0.61462`
- 改善の中心はDiceであり、GEP patch単体では改善しなかった。

### M3ED Semantic validation（Frozen Hybrid h）

- Random no-dropout, Linear+CE: `0.36889`
- Hybrid no-dropout, Linear+CE: `0.37388`
- Hybrid dropout, Linear+CE: `0.37611`
- Hybrid dropout, Linear+CE+Dice: **`0.38392`**
- Hybrid dropout, GEP patch+CE: `0.37552`
- Hybrid dropout, GEP patch+CE+Dice: `0.38280`

M3EDの最高値はLinear+CE+Diceの38.392%。異なる18クラス／RGB-event融合などの
公開手法とはプロトコルが異なるので直接SOTA比較しない。E2VIDの39.40%は参考値に留める。

## 6. 現在の実装・直近の作業

activity-aware蒸留と下流activity weightingを実装済み。作業ツリーにはユーザー／別セッションの
未コミット変更があるため、上書き・reset・checkoutをしない。

主比較はGPU 0/1/2で次の3条件を走らせる。共通の学習設定を使い、3番目は損失形式も変える追加比較である。

1. 従来E2相当の `z+h` 全領域蒸留
2. `activity_dual`: activeを`z`、inactiveを`h`へ従来cosine+MSEで蒸留
3. `scale_event_dual`: 同じ領域分担にScaleEvent型構造損失を追加

100 step smokeはユーザーから完了報告あり。保存先は
`/home/iASL/Arata_repo/EventState/outputs/dsec_activity_smoke_20260922_231607`。
続いてユーザーが `--stage full --skip-tests` で100,000 stepの3条件を起動した。
2026-09-24にユーザー提供ログで3条件とも100,000 step到達と
`checkpoints/step_00100000.pt`（各277M）の存在を確認。重みのロード検証は未実施。
最終stepのloss・勾配は有限、optimizer skipは0（全期間の集計ではない）。
次は従来の分割・下流損失でFrozen評価を行う。新しい重みで下流特徴を再抽出する。
ただし先にサーバーストレージを整理する。2026-09-24のユーザー提供容量一覧では
`/home`は98%使用・空き77G。DSEC下流特徴はDetection 671G、Semantic 53G、
M3ED Semantic特徴は65G。旧特徴キャッシュの内訳・再生成元を確認中で削除は未実施。
DSEC GEP RGB入力270Gとデータ本体は次の特徴抽出でも必要。
M3ED関連は別PCでの再生成が必要なため、全キャッシュを保持し削除対象から除外する。
旧DSEC Detection/Semantic特徴の削除をユーザーが実施予定（削除完了・空き容量は未確認）。
下流はまず3条件のh特徴で従来E2と同じFrozen Detectionを比較する。
キャッシュは新しい専用ディレクトリへ作成し、Semanticとz/concat評価は別段階で進める。
その後ユーザーから3条件のFrozen Detection hの完了とtest結果を受領。
seed 0のmAPはbaseline_e2=0.37778238、activity_only=0.37342058、
scale_event_full=0.37427887。下流activity重みなし。詳細は実験台帳§14。
出力は `outputs/dsec_detection_activity_20260923_h/<条件名>/seed_0/test_metrics.json`。
Semantic h（Frozen Linear+CE）も3条件完了し、test JSONを受領。
mIoUはbaseline_e2=0.60053234、activity_only=0.58973430、scale_event_full=0.58832850。
全条件790,169,600 pixels、seed 0、開発6/2→全8系列で再学習→test 3系列。
出力は `outputs/dsec_semantic_activity_20260923_h/<条件名>/seed_0/test_metrics.json`。
詳細は実験台帳§15。次は予定済みのz/concat比較。
次の起動手順はSemanticの3条件×z/concat（計6 head）。GPUごとに1条件を担当し、
zとhを一度に新規 `semantic_features/activity_20260923_zh/<条件名>` へ保存する。
同じcacheを使ってz→concatを順次学習する。既存runnerは要求featuresの完全一致でcacheを
検査するため、この共用手順ではcache生成とhead学習を個別CLIで実行する。
出力予定は `outputs/dsec_semantic_activity_20260923_zh/<条件名>/<z|concat>/seed_0`。
Frozen Linear+CE、seed 0、batch 8、開発50 epoch、6/2→8再学習→test 3を維持。
2026-09-25に全3条件のz/concat完了表示と6実験のtest JSONを受領（台帳§16）。
z/concatのmIoUはbaseline=0.59591928/0.59959334、
activity_only=0.59787214/0.59868795、scale_event_full=0.59579199/0.59930571。
activity zはbaseline z比+0.195 pointだが、concatでは両条件ともbaseline未満。
単一seedであり、activity特有の相補性・低活動領域改善は未確認。
Semanticの予定したh/z/concat比較は完了。Detection z/concatと低活動領域評価は未実施。
事前学習3条件の`--suite h-relaxation`は、ユーザー提示ログでsmoke・fullとも全条件のcomplete表示を確認。
smoke出力は `outputs/dsec_activity_h_relaxation_smoke_20260925_103516`、
full出力は `outputs/dsec_activity_h_relaxation_full_20260925_182735`。
ユーザー提示ログで全条件100,000 stepと最終checkpointの存在を確認（262M/277M/277M）。
最終lossはz-only=0.10806、h-all=0.20348、h-soft=0.20148。ロード検証は未実施。
2026-09-26の空き容量は268G（/home使用率92%）。次はSemanticのtrain/valだけ特徴抽出し、
Frozen Linear+CE・seed0・50 epoch・batch8で開発6/2評価する。z-onlyはzのみ、他2条件はh/z/concat。
新しいcache予定先は `DSEC_cache/semantic_features/h_relaxation_20260925_182735/<条件名>`、
出力予定先は `outputs/dsec_semantic_h_relaxation_20260925_182735/<条件名>/<feature>/seed_0`。
2026-09-27、上記Semanticの全3条件のcomplete表示を受領。提示済み手順では計7 headの
開発学習とbest checkpointのvalidation評価まで完了したことを示す。
7件のval JSONを受領（全633,036,800 pixels）。mIoUはz-only/z=0.59365503、
h-allのz/h/concat=0.59764789/0.58961109/0.60040464、
h-softのz/h/concat=0.59887872/0.59001120/0.60152263。best epochは未受領。
softの上回り幅は小さく単一seed。次は既存baseline_e2/activity_onlyの同じval結果を確認し、
旧hard maskからの回復を比較する。既存test値とは直接比較しない。
この追加比較での公式train8再学習・test評価はまだ実施していない。
active_z_only（h蒸留なし）、active_z_h_all（h全領域）、active_z_h_soft（h inactive=1/active=0.5）。
全条件cosine+二乗L2、従来と同じtrain41・100k・batch8・clip8・seed0。
LSTM構成は揃えるがz-onlyのtemporal/h projectorは未学習なので下流はzのみ評価する。
既存hard maskはalpha=0のまま維持し、新条件は下流validationで比較する。
ローカルの構文・dry-run検査済み。サーバーpreflightの個別テスト結果は未受領。本番は--skip-testsで実行。
concatの入力次元増加を考慮し、同じfeature同士で事前学習条件を比較する。
単一seedのFrozen hでは検出・Semanticとも改善は確認できていない。
本番の出力先は `outputs/dsec_activity_full_20260923_000937`、
各条件のコンソールログはその配下の `logs/<条件名>.log`。
サーバーでは `source env/bin/activate` を使い、依存関係はuvで管理する。
起動ツールは
`tools/run_dsec_activity_comparison.sh`。正確な仕様と検証条件は
`docs/scale_event_distillation.md`を読む。

## 7. activity-aware実験の解釈上の注意

### 2026-09-27の継続方針

最新のユーザー意図は次の2本柱へ具体化された（以下の過去の提案より優先）。

1. 信号待ちシーンがあるM3EDで学習・評価する。
2. 低アクティビティシーンを抽出したデータセットで評価する。

狙いは停止前に観測した情報をhが停止中に保持し、発進後に更新できるかの検証。
M3EDの実際の対象系列・停止区間・利用可能ラベル・既存splitとの対応はこれから確認する。
既存のtrain/val/test分割を先に固定し、評価区間を学習へ混ぜない。低活動抽出は評価subsetとして扱い、
低活動区間だけで事前学習する指示とは解釈しない。低活動評価の対象をDSEC/M3ED双方にするかは未確定。
信号待ち/自車停止という場面ラベルと、イベント活動量の数値によるsubsetは区別する。
区間選定はモデル結果を見ずに行い、停止前・停止中・発進後を記録する。
continuous評価では停止前から状態を継承し、resetとの対照を用意する。区間の独立サンプル化で
履歴を失わないmanifest方式を検討。M3EDキャッシュは引き続き保持、学習起動・抽出実装は未実施。

ユーザーは比較の余地がある間はDSECを継続し、その後M3EDへ移る可能性を示した。
M3EDへの移行・新しい学習はまだ未起動。以下は次の検証の提案順序。

ユーザーが検証1を実施する方針を承認。baseline_e2/activity_only × h/z/concatの6評価用
サーバーコマンドを提示する。hは `dsec_semantic_activity_20260923_h/<条件>/seed_0/development/best.pt`、
z/concatは `dsec_semantic_activity_20260923_zh/<条件>/<feature>/seed_0/development/best.pt` を使用。
対応するactivity_20260923_h/zhキャッシュを再利用し、GPU0=h、1=z、2=concatで各2条件を順次評価。
保存先は `outputs/dsec_semantic_activity_validation_20260927/<条件>/<feature>/validation_metrics.json`。
全6評価の完了・JSONを受領（台帳§19）。baselineのh/z/concatは
0.58854159/0.59643383/0.59942271、hardは0.58259270/0.59838694/0.60128082。
hの制約緩和でh単独は約+0.70〜0.74 point回復するが、concatのsoft−hardは+0.02418 point。
次はbaseline/hard/softのconcatでhead seed1,2を追加し、既存seed0と比較する提案。未起動。
ユーザーの訂正により、下流headはseed1を3 GPUで実行し全条件完了後にseed2を3 GPUで実行する。
GPU0=baseline_e2、GPU1=activity_only、GPU2=active_z_h_soft。各GPUは常に1ジョブ。
Frozen concat Linear+CE、開発6/2、50 epoch、batch8、FP16を維持。既存特徴cacheを再利用。
出力予定は `outputs/dsec_semantic_concat_seeds_20260927/<条件>/seed_<1|2>`。
seed0や事前学習を再実行せず、testも評価しない。
ユーザー提示ログでseed1→seed2の各3条件、全6ジョブのcomplete表示を確認（台帳§20）。
出力ルートは `outputs/dsec_semantic_concat_seeds_20260927`。
6件のvalidation JSONを受領、best epoch番号は未受領。3 head seedのconcat mIoU平均±標本SDは
baseline=59.86771±0.06484%、hard=60.09768±0.02698%、soft=60.09124±0.05400%。
hard/softは全head seedでbaselineを上回るが、soft−hard平均は−0.00643 pointでsoft優位は未確認。
次は同じ二値マスクでactive/inactive別のval評価を行う提案。事前学習seedは固定であり効果の再現性全体は未検証。

20ch事前学習の参考実装としてユーザーが `/Users/at/project/competition/JetPilot` を指定。
読み取り調査のみ実施。ROS2の `jetpilot_e2e_inference/src/event_tensor_cuda_backend.cu` に
CUDA rolling ringのイベント集計があり、Python側 `e2e_learning/data/event_tensor.py` にCPU参照実装がある。
既定は10時間bin×正負2極性、40ms窓・4ms stride、212×120、polarity_major（正10→負10）、
時間補間なし、float32。CUDAは新規イベントをatomicAddでリングへ集計しsnapshotで出力・正規化する。
窓は[start,end)、snapshotはイベント起点のbin境界整列が必要。DSECの既存窓・教師時刻との整合は未検証。
ユーザーの明確化: リングはオンライン用であり学習前処理への移植は不要。
揃える対象は20ch生成アルゴリズムとモデル入力値（dtype、正規化、極性順、bin境界、座標処理）。
JetPilotのrosbag_extractor.pyではFP32集計後FP16保存、dataset.pyではFP32へ戻して
(tensor-mean)/stdを適用。CUDA側はFP32集計から同式を適用し、mean/std既定は0/1だが設定可能。
保存時FP16丸めと推論時FP32集計の差、実際のmean/std設定の一致は未検証。
移植時は同一イベント・窓・幾何変換・正規化係数を入力し、集計後と正規化後をそれぞれ比較する。
リング実装の共通化や全量キャッシュ方針の決定は目的ではない。移植・学習は未着手。
その後のユーザー依頼で、DSEC voxelに `channel_layout=polarity_major` と
前処理 `--event-cache-dtype float16` を追加。既定time_major/FP32と旧cache互換性は維持。
学習側のrepresentation生成へlayoutを渡し、manifestの順序・保存dtypeを検査してFP32へ読み込む。
JetPilotとの時間補間・窓境界・正規化の完全互換化と20ch学習起動は未実施。
Macでは構文・CLI引数のstdlib検査のみ通過。追加Torchテストは未実行。
ユーザー依頼により、20chの固定正規化経路も追加。
`compute_dsec_event_normalization.py` は公式train41の未正規化voxel cacheのみから、
ゼロ画素を含むチャネル別mean/stdをFP64逐次集計してJSON保存する。
`dataset=dsec_det_train41_voxel20` と `dataset.representation.fixed_normalization_file` で適用。
train.pyで係数と仕様をconfigへ埋め込んでからcheckpoint/logを作成し、学習・評価で固定使用。
JetPilotへは同じ20個の係数を渡す。実際の統計生成・20ch学習は未実施。
stdlibの契約検証3件を実行して通過。Torch/OmegaConfの数値・移植テストは追加済みだが未実行。

1. 既存baseline_e2/activity_only（必要ならscale_event_fullも）の開発bestと既存cacheを使い、
   同一Semantic valでh/z/concatを評価。train8で再学習したfinal headをdev val評価に使わない。
2. baselineと有力候補を絞り、固定backboneでhead seedを0/1/2へ増やす。
   これはhead学習のばらつき検証であり、pretrain seedの再現性検証とは区別する。
3. 同じ二値活動マスクでactive/inactive別のval指標と画素数・クラス別supportを測る。
   baselineと候補の両方でcontinuous/reset評価を揃え、時系列状態の寄与を調べる。
   resetやgapを使う場合は特徴を再計算し、既存continuous特徴の置換で済ませない。
4. 対応baselineと候補をDSEC Detection valでも比較。新規特徴cache容量を確認し条件を絞る。
5. 有力差があれば事前学習seedも追加して確認し、条件固定後にSemantic train8再学習→test、
   Detection val選択→testを実施。改善がなければその結果を記録してDSECを一区切りにする。

下流activity weightingの追加比較は上記の事前学習比較が整理できた後の別実験とする。
細かな活動量定義は引き続き今後の展望。M3EDへ進む場合は既存splitとcache互換性を確認し、
baseline＋候補に絞る。M3EDキャッシュは別PCでの再生成が必要なため保持する。

- 「event activityでlossを変える」一般概念自体は新規ではない。
- EventDAM（ICCV 2025）とScaleEvent（CVPR 2026）は高activity領域を重視する。
- EventStateの差分は、時系列状態`h`を低activity領域へ割り当てる点。
- 現在inactiveでも過去にactiveだった領域へ限定するhistory-aware maskはまだ今後の候補。
- active/inactive率、各枝のloss、低activity区間の下流性能を必ず記録する。
- 通常mAP/mIoUだけでは長期記憶を証明できない。continuous/reset、gap長、低activity subset、
  静止物体の評価が必要。

## 8. 新しい結果を受け取ったとき

次の情報を `docs/experiment_results.md` に追記する。

1. 条件名と変更点
2. dataset/split
3. seed
4. checkpoint stepまたはbest epoch
5. mAP/mIoUなどの正式な評価値
6. `test_metrics.json`または`validation_metrics.json`の出力パス
7. smoke、途中値、単一seedである場合の注記

会話だけに数値を残さない。

## 9. DSEC論文用の単一フレームPNG出力

`tools/export_dsec_detection_frame.py`で、DSEC-Detの1フレームからRGB、GEP Event、
PCA特徴、Detection結果、manifestを個別PNG/JSONとして出力できる。

ポスター素材として使用した既知のフレーム:

```text
sequence: zurich_city_14_b
timestamp: 55314607586
visualizer frame: 414 / 576
model: Hybrid no-augmentation cached-teacher
feature: h
```

サーバー上での再生成例:

```bash
cd ~/Arata_repo/EventState
source env/bin/activate

DET_DIR="outputs/dsec_detection_frozen_hybrid_noaug_cache/HYBRID/seed_0"
FEATURE_CACHE="/home/iASL/Arata_repo/dataset/DSEC_cache/detection_features/hybrid_noaug_cache_step100000/dsec_det/HYBRID"
EXPORT_DIR="$DET_DIR/publication/zurich_city_14_b_timestamp_55314607586"

CUDA_VISIBLE_DEVICES=0 python tools/export_dsec_detection_frame.py \
  --source "HYBRID:$DET_DIR/best.pt:$FEATURE_CACHE:h" \
  --event-cache-dir /home/iASL/Arata_repo/dataset/DSEC_cache/events/gep_rgb \
  --labels-root /home/iASL/Arata_repo/dataset/DSEC/dsec_det_labels \
  --dataset-root /home/iASL/Arata_repo/dataset/DSEC \
  --role test \
  --sequence zurich_city_14_b \
  --timestamp 55314607586 \
  --output-dir "$EXPORT_DIR" \
  --device cuda \
  --precision fp16 \
  --score-threshold 0.25 \
  --detection-background rgb
```

現在のスクリプトは既定でrectification paddingを全画像共通の有効領域へcropする。
paddingを意図的に残す場合だけ `--keep-padding` を付ける。PCAは選択フレームだけでfitせず、
対象シーケンス全体からfitする。Macへコピーした素材の既知の保存先は次である。

```text
/Users/at/Library/Mobile Documents/com~apple~CloudDocs/プレゼン/プレゼン/中間発表/自分/素材/
```

### M3ED activity事前学習の起動対応（2026-09-27、未実行）

ユーザーの次の希望はM3EDで損失を変えた事前学習と、信号待ち／低activity区間の評価。
確認時にはactivityがDSEC限定でM3ED loaderがmaskを返していなかったため、今回対応を追加した。
`tools/run_m3ed_activity_comparison.sh` でGPU順にbaseline_e2 / activity_only（hard）/
active_z_h_soft（alpha=0.5）を起動する。既存のh-only M3ED checkpointの流用ではなく、
3条件とも同じDINO初期値からz+hを学習する。Random、clip16、batch4、seed0、GEP RGB、
augmentation/dropoutなし。既存train4/validation1固定、validation有効。full100k、smoke100step。
20ch入力への変更は混ぜない。下流比較では同じ最終step checkpointを使う。

M3ED loaderはDSECと同じPairedSequenceTransformで正規化前GEPからevent_activityを生成する。
prepared/teacher cacheを読み取り専用で使い、raw不要。dataset.rootにもprepared_rootを渡せる
（M3ED loaderはraw rootを参照しない）。大きな新規入力cacheは作らないがcheckpointは増える。
正規化は既存prepared_root/event_statistics.jsonを既定で読み、train4だけの統計であることを
検証する。欠落・別系列を含む場合は起動しない。実サーバーの統計ファイルは未確認なので、
エラー時は由来を確認し、train4から計算した統計を指定する。過去runの漏洩を断定しない。

Mac検証: AST4ファイル、shell構文、stdlibによるsmoke/full dry-runと不正統計拒否が通過。
Torch/Hydraテストおよび実データ学習は未実行。サーバー同期後、まずsmokeのpreflightを実行。

### M3ED smoke前の正規化統計で停止（2026-09-27）

ユーザーのサーバーで既存event_statistics.jsonの系列情報がtrain4と一致せず、
normalization validation failedで学習開始前に停止した。実際のJSON内容は未確認なので、
どの系列を含むか／過去実験への影響はまだ不明。
`tools/compute_m3ed_event_normalization.py`を追加。既存prepared GEPをtrain4だけ読み、
従来prepare_m3edと同じ中央352x640（rows4:356）で全画素のmean/stdをfloat64集計し、
別名event_statistics_train4.jsonへ保存する。rawも教師cacheも不要、既存ファイル上書き拒否。
次の手順はサーバー同期→統計再計算→--event-statisticsで新JSON指定→smoke。
MacはAST/--helpのみ確認、数値テストはtests/test_m3ed_activity.pyに追加しサーバーで実行する。

2026-11-07追加方針: 既存F3 val結果とは別に、M3EDは公式F³ローダ/採点、DSECはhidden test視差提出へ。
tools/run_f3_depth_benchmarks.sh、手順docs/dense_probes.md末尾。開始条件はM3ED raw2系列・公式ソース・依存の準備、
DSEC公式時刻ZIP/元データ/校正/固定dsec_alpha1 concat。サーバー推論・実提出・新スコア未確認。

2026-11-07 DSEC提出の追記: 1Hzは出力指定、蓄積窓は公開valだけで比較して選び全test系列に固定。
DSEC_WINDOW_MSとdsec-valを実装。test系列の事前学習混入は許さない。実GPU比較・提出は未実施。
