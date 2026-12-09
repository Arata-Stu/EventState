"""Signed car-versus-road branch maps on the native retention-review canvas."""
from event_state.evaluation.sequence_retention_panels import RetentionPanels, as_percent


class BranchPanels(RetentionPanels):
    """A fixed shared color scale, with independent semantic reference colors."""

    def __init__(self, *args, heatmap_limit=8.0, roi=None, **kwargs):
        import math
        super().__init__(*args, **kwargs)
        self.heatmap_limit = float(heatmap_limit)
        if not math.isfinite(self.heatmap_limit) or self.heatmap_limit <= 0:
            raise ValueError("Heatmap limit must be finite and positive")
        from event_state.evaluation.sequence_retention_metrics import validate_roi
        self.roi = None if roi is None else validate_roi(roi,self.width,self.height)

    def signed_color(self, margins):
        import numpy as np
        value = np.asarray(margins, dtype=np.float32)
        if value.shape != (self.height, self.width) or not np.isfinite(value).all():
            raise ValueError("Branch heatmaps require finite native-size signed logits")
        strength = np.minimum(np.abs(value) / self.heatmap_limit, 1.)[..., None]
        neutral = np.asarray([242., 242., 242.], dtype=np.float32)
        positive = np.asarray([25., 112., 210.], dtype=np.float32)
        negative = np.asarray([224., 121., 30.], dtype=np.float32)
        end = np.where((value >= 0)[..., None], positive, negative)
        return np.rint(neutral + strength * (end-neutral)).astype(np.uint8)

    def draw(self, *, rgb, events, target, attributions, metrics, timestamp, row):
        import numpy as np
        from PIL import Image, ImageDraw
        blank = np.full((self.height, self.width, 3), 35, dtype=np.uint8)
        roi_note = "" if self.roi is None else f"黄枠=固定ROI {self.roi}（追跡ではありません）"
        panels = [(("RGB（参照のみ）", "学生には入力しません", roi_note), rgb if rgb is not None else blank),
                  (("GEP events", "元の因果的なイベント窓", ""), events),
                  (("InternImage 疑似ラベル", "灰色は無効・欠測画素", "instance GTではありません"),
                   self.color(target) if target is not None else blank)]
        for condition in self.conditions:
            result = attributions[condition]["keep"]
            length = "T16" if condition.endswith("seq16") else "T32"
            bias = float(np.asarray(result["margins"]["bias"])[0, 0])
            alpha = float(result["alpha"])
            prediction = result["predictions"]["actual"]
            semantic = metrics[f"{condition}_h_keep"]
            captions = [
                (f"{condition} | 現在zの寄与", "E1 Encoder＋LSTM（h蒸留）・12層後スキップ",
                 "同じh-head、biasを含めない"),
                (f"{condition} | 再帰枝 αuの寄与", "E1 Encoder＋LSTM（h蒸留）・12層後スキップ",
                 f"α={alpha:+.5f} | uは現在入力と過去状態の両方を含む"),
                (f"{condition} | 実際のh予測（履歴保持）", "E1 Encoder＋LSTM（h蒸留）・12層後スキップ",
                 f"{length} car IoU={as_percent(semantic['car_IoU'])} | bias={bias:+.4f}"),
            ]
            panels.extend([(captions[0], self.signed_color(result["margins"]["z"])),
                           (captions[1], self.signed_color(result["margins"]["memory"])),
                           (captions[2], self.color(prediction))])
        canvas = Image.new("RGB", self.size, "#141414")
        draw = ImageDraw.Draw(canvas)
        for index, (lines, pixels) in enumerate(panels):
            if pixels.shape != (self.height, self.width, 3):
                raise ValueError("Branch panel geometry changed")
            x, y = index % 3 * self.width, index // 3 * (self.height + self.header)
            for number, line in enumerate(lines):
                draw.text((x+6, y+1+21*number), line, fill="white", font=self.font)
            canvas.paste(Image.fromarray(pixels), (x, y+self.header))
            if self.roi is not None:
                x0,y0,x1,y1 = self.roi
                draw.rectangle((x+x0,y+self.header+y0,x+x1-1,y+self.header+y1-1),outline="#ffe48a",width=2)
        bottom = 3 * (self.height+self.header)
        elapsed = (timestamp-self.scene["q1_start_us"])/1e6
        draw.text((8, bottom+1), f"{self.scene['sequence']} | source={timestamp} us | "
                  f"動画={(timestamp-self.scene['start_us'])/1e6:.3f}s | 低活動開始から{elapsed:+.3f}s",
                  fill="white", font=self.font)
        draw.text((8, bottom+23), f"共通色軸: 車−道路 logit ±{self.heatmap_limit:g} | "
                  "青=車を支持、橙=道路を支持、白=0。範囲外は飽和表示、CSVは未clip。",
                  fill="white", font=self.small)
        draw.text((8, bottom+45), "h-headのbias・特徴FP16丸め・head AMP誤差は別集計。"
                  "開始1回resetとの差はCSV/グラフ。枝の寄与は内部cellの記憶内容ではありません。",
                  fill="#cccccc", font=self.small)
        draw.text((8, bottom+64), f"Events={row['event_count']:,}/{row['window_us']/1000:.3f}ms | "
                  f"{row['event_rate_hz']/1e6:.3f} M events/s | {row['group']} | 同一物体の追跡は行いません。",
                  fill="#cccccc", font=self.small)
        canvas.paste(self.chart, (0, bottom+79))
        x = self.x(timestamp)
        draw.line((x, bottom+78, x, bottom+144), fill="#ffd07b", width=2)
        draw.text((8, bottom+145), "z + αu + bias → FP32基準。特徴丸めとAMPの差を加えて実際のh予測と照合。",
                  fill="#cccccc", font=self.small)
        return canvas


__all__ = ["BranchPanels"]
