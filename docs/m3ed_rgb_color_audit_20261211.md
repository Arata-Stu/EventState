# M3ED RGB/BGR・教師特徴・Stage1の監査（2026-12-11）

## 結論と確認境界

**動画表示だけの問題とは扱えない。** 公式M3EDの3chカラー配列がBGRで保存される経路と、EventStateがその配列を無交換でPIL PNGへ保存し、同じPNGからRGB前提のDINO教師特徴を抽出する経路を確認した。既存教師cacheがこの画像を使っていれば、Stage1の蒸留targetと学習済み重みへ波及する。

一方、対象raw HDF5・学習時に使ったPNG／教師token本体はMacにない。ユーザーは2026-12-11に「rawは今参照できない」と回答した。sig-gpu5のSSH認証もこちらからは通らないため、**個々の既存cacheが実際にどちらの色順の画像から作られたかは未確定**。コード経路の欠陥、動画の色、実cacheの由来、学習精度への影響量を分ける。既存データ・cache・checkpointの修正／再生成／削除、GPU学習の起動や停止は行っていない。

## 一次情報とローカルコード

1. [M3ED公式converter](https://github.com/daniilidis-group/m3ed/blob/main/build_system/bag_processing/rosbag2hdf5.py#L573)は `compressed_imgmsg_to_cv2(msg)` の結果を無変換で返し、同436–439行でHDF5へ書く。[cv_bridge公式](https://github.com/ros-perception/vision_opencv/blob/noetic/cv_bridge/python/cv_bridge/core.py#L93)の既定passthroughはOpenCV imdecodeの結果をそのまま返し、変換時も入力をbgr8として扱う。3chカラーのBGR経路が根拠。1chの無彩色はR/B交換の意味を持たない。公式コードの現在の仕様確認であり、個別rawファイル作成時のcommitまで直接証明したものではない。
2. `tools/prepare_m3ed.py:380` は `/ovc/rgb/data` を読み、cv2.remap後に同393行の `_atomic_png` へ渡す。同249行はPIL `Image.fromarray` で保存し、BGR→RGB交換がない。remap自体も色順は変えない。したがってこの標準経路なら、保存されたPNGのRGBスロットにBGR由来の値が入る。
3. `tools/cache_m3ed_dinov3_features.py:95` は同じ `aligned_rgb/<timestamp>.png` を列挙し、同204行から `load_teacher_image`、同214行でDINO tokenを抽出する。
4. `tools/cache_dinov3_features.py:500–509` はPILでRGBとして読み、CHW化・中心crop／resize・RGB用mean/std正規化だけを行う。R/B交換はない。[固定DINOv3版の公式README](https://raw.githubusercontent.com/facebookresearch/dinov3/adc254450203739c8149213a7a69d8d905b4fcfa/README.md)もRGB化とImageNet RGB mean/stdを指定する。正規化は色順変換の代わりにならない。
5. `event_state/data/m3ed.py:357–360,495–514` は保存済みpatch_tokensをsampleへ入れ、`event_state/training/engine.py:219–226` はcacheがあればそれを優先する。同569行以降でz/hの蒸留targetへ渡す。オンライン教師も同PNGのRGB読み込みから入り、交換処理はない。
6. `tools/run_stage1_common.py:94,128–130` は共通M3ED教師cache `m3ed_cache/dinov3_vits16_640x352` を指定し、教師と学生初期化のDINO checkpointも指定する。今回のT32レビューreceiptはその系統のStage1 checkpointを参照している。

```text
rawのBGR配列 → 無交換でPIL PNG → RGBとしてDINOへ入力
            ├→ 参照動画
            └→ 教師patch token cache → Stage1のz/h蒸留 → 学習済みencoder/LSTM
```

このため、参照動画だけをR/B交換しても、既存の教師tokenやStage1重みへの影響は解消しない。以前の射影後cosine約0.98も「その教師との一致度」であり、教師入力の色順が正しい証拠ではない。

## 影響範囲

| 対象 | 確認内容・判定 |
| --- | --- |
| M3ED参照動画 | 元動画から色の取り違えが見え、参照パネルのみ交換版を作成済み（台帳§142）。教師経路と同PNGを読む |
| M3ED教師cache | 無交換PNGをDINOへ渡す経路を確認。実tokenが現PNG／交換PNGのどちらと一致するかはサーバー監査待ち |
| M3ED Stage1 E0/E1/E2・配置／skip／mask／系列長等 | 影響cacheを使っていれば蒸留targetへ波及。E1だけの問題ではない。既存モデルからの追加学習・共同微調整も初期値経由の依存が残る |
| 学生GEPイベント入力 | 生イベントx/y/t/pから独立に作る（prepare_m3ed.py:397以降、event_representation.py:95以降）。カメラRGBの色順を入力する経路はない |
| M3ED Semantic疑似ラベル | 当repoは公式 `*_semantics.h5` の整数predictionsを読み、幾何整合と19→11クラス変換を行う（prepare_m3ed_downstream.py:472以降）。誤ったprepared PNGから今回再生成してはいない。公式生成側の全正否を確認したという意味ではない |
| M3ED Depth／pose target | 公式配列を時刻／幾何整合する経路で、今回のRGB配列のチャンネル順から直接変わる経路は見つからない |
| DSEC | cv2.imread→warp→cv2.imwrite→PIL RGBと入出力の規約が対応している（prepare_dsec.py:295,663、dsec.py:1145）。今回確認したM3ED固有の無変換保存問題をDSECまで広げない |

## 既存の整合検査で通る理由

- M3ED教師metadataの `input.color_space="RGB"` はgeneratorが固定値として記録する宣言。実画素の由来を検査した結果ではない。
- Stage1起動時もこの宣言・モデル・crop・正規化・grid等を照合する。宣言どおりのPNGファイルでも、その画素の由来がBGRなら見逃す。
- M3ED教師generatorは `source_image` の相対パスをtokenへ保存するが、入力PNGのhashやR/B変換履歴を記録しない。同名PNGが後で直されても既存tokenは変わらない。
- hashが一致することはbyteの不変性を示し、色の意味の正しさまでは保証しない。
- prepared PNG／教師tokenは既存ファイルを再利用するため、コードだけ直して同じ場所へ再実行しても旧ファイルが残り得る。検証前に上書きしない。

## サーバーでの実体照合

読み取り監査 `tools/audit_m3ed_teacher_color.py` を実装した。実Stage1 checkpointのconfigからprepared／teacher cache／DINO重みを取得し、train3の初期frameを除く中間1frameずつを固定選択する。既存PNGとR/B交換PNGから同じDINO特徴を再抽出し、実cacheとのRMSE／MAE／cosineを比較する。重みSHA・モデル／画像パス／timestamp等も照合する。checkpointはmemory-mapでconfigだけを読み、既定CPU4threadsで既存GPUジョブと競合させない。

```bash
(
  set -eo pipefail
  cd /home/iASL/Arata_repo/EventState
  git pull --ff-only
  mkdir -p outputs
  CUDA_VISIBLE_DEVICES="" env/bin/python -u tools/audit_m3ed_teacher_color.py \
    --compare-features --device cpu \
    --output outputs/m3ed_teacher_color_audit_20261211 \
    2>&1 | tee outputs/m3ed_teacher_color_audit_20261211.log
)
```

GPUを使わず、入力データ／cache／checkpointは読み取り専用。新しい監査出力先へreportと少数の候補画像を書くだけ。既存出力先があれば上書き拒否する。ネットワークからモデル／コードを取得せず、学習に使ったローカル重みと既存DINO実装を照合する。

判定は `as_stored_png_match`／`rb_swapped_png_match`／`both_match_ambiguous`／`neither_match_unresolved`。これは**どちらの画像候補が保存tokenと整合するか**であり、raw未参照のまま物理的な正色を単独で証明するものではない。両方近い無彩色画像、両方合わない実装／入力変更は未確定のまま残す。数frameの結果を全cache・全checkpointの完全監査と呼ばない。

Macでは分類／固定サンプル選択／metadata照合／既存出力・symlink保護／ML未importの18件のstdlibテスト、2ファイルAST、helpが成功。実際のDINO特徴再抽出・既存cacheとの数値照合はサーバー実行待ちで、ここでは行っていない。根拠と確認範囲は [監査記録](evaluation_records/20261211_m3ed_rgb_color_audit.json)へ保存した。

## 次の扱い

実体監査までは、M3ED結果を正しいRGB教師条件の証拠として断定しない。同じcacheを共有した対照実験の記録価値は残るが、正しい色順の教師で順位・効果量が変わらない保証はない。この件だけでLSTMの不調の全原因を説明したとも判断しない。

影響が確認された場合は、旧結果と入力を保存したまま、色順を明記した新prepared RGBと新教師cacheを別rootへ生成し、まずE0/E1等の基準条件から再評価する。イベントGEP／活動統計や整数targetまで一律に再生成する必要はコード上ない。既存targetの差し替えや全実験の自動再学習は今回の監査に含めない。
