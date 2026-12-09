"""Native-size, common-palette panels for a two-model state-retention review."""
from functools import lru_cache

READOUTS = ("z", "h_keep", "h_onset_reset")
READOUT_NAMES = {"z": "z（履歴なし）", "h_keep": "h（状態保持）", "h_onset_reset": "h（開始時1回リセット）"}


@lru_cache(maxsize=4)
def fonts(path):
    from PIL import ImageFont
    return ImageFont.truetype(str(path), 16), ImageFont.truetype(str(path), 15)


def as_percent(value):
    return "N/A" if value is None else f"{100 * value:.2f}%"


class RetentionPanels:
    """Nine synchronized panels; metrics are full-frame semantic class metrics."""
    header, footer = 66, 166

    def __init__(self, scene, records, cutpoints, font_path, conditions, frame_size):
        import numpy as np
        from PIL import Image, ImageDraw
        from tools.visualize_dsec_semantic_sequences import PALETTE, DSEC_SEMANTIC_11_CLASSES
        self.scene, self.conditions = scene, tuple(conditions)
        if len(self.conditions) != 2:
            raise ValueError("Retention panels require exactly two model conditions")
        self.height, self.width = frame_size
        self.size = 3 * self.width, 3 * (self.height + self.header) + self.footer
        if min(self.size) <= 0 or any(v % 2 for v in self.size):
            raise ValueError("Retention panels must have positive, even video geometry")
        self.font, self.small = fonts(str(font_path))
        self.palette, self.class_names = np.asarray(PALETTE), tuple(DSEC_SEMANTIC_11_CLASSES)
        shown = [r for r in records if scene["start_us"] <= r["timestamp"] < scene["end_us"]]
        self.ymax = max(1., max(r["event_rate_hz"] for r in shown), cutpoints[-1]) * 1.05
        self.chart = Image.new("RGB", (self.size[0], 64), "#141414")
        draw = ImageDraw.Draw(self.chart)
        q0, q1 = self.x(scene["q1_start_us"]), self.x(scene["q1_end_us"])
        draw.rectangle((q0, 0, q1, 63), fill="#272438")
        for cut in (cutpoints[0], cutpoints[-1]):
            y = 62 * (1 - cut / self.ymax)
            draw.line((12, y, self.size[0] - 12, y), fill="#555555")
        points = [(self.x(r["timestamp"]), 62 * (1 - r["event_rate_hz"] / self.ymax)) for r in shown]
        if len(points) > 1:
            draw.line(points, fill="#65cfff", width=2)
        draw.line((q0, 0, q0, 63), fill="#bc9cff")
        draw.line((q1, 0, q1, 63), fill="#bc9cff")

    def x(self, timestamp):
        return 12 + (self.size[0] - 24) * (timestamp - self.scene["start_us"]) / self.scene["duration_us"]

    def color(self, labels):
        import numpy as np
        image = np.full((*labels.shape, 3), 35, dtype=np.uint8)
        valid = (labels >= 0) & (labels < 11)
        image[valid] = self.palette[labels[valid]]
        return image

    def draw(self, *, rgb, events, target, predictions, metrics, timestamp, row):
        import numpy as np
        from PIL import Image, ImageDraw
        blank = np.full((self.height, self.width, 3), 35, dtype=np.uint8)
        panels = [(("RGB（参照用）", "学生には入力しません", ""), rgb if rgb is not None else blank),
                  (("GEP events", "因果的な元のRGB間隔", ""), events),
                  (("InternImage 疑似ラベル", "無効・欠測画素は灰色", "instance GTではありません"),
                   self.color(target) if target is not None else blank)]
        for condition in self.conditions:
            length = "T16" if condition.endswith("seq16") else "T32"
            for readout in READOUTS:
                value = metrics[f"{condition}_{readout}"]
                description = (f"{length} | frame mIoU={as_percent(value['mIoU'])}"
                               f" | car IoU={as_percent(value['car_IoU'])}")
                panels.append(((f"{condition} | {READOUT_NAMES[readout]}",
                                "E1 Encoder＋LSTM（h蒸留）・12層後スキップ", description),
                               self.color(predictions[condition][readout])))
        canvas = Image.new("RGB", self.size, "#141414")
        draw = ImageDraw.Draw(canvas)
        for index, (lines, pixels) in enumerate(panels):
            if pixels.shape != (self.height, self.width, 3):
                raise ValueError("Retention panel RGB geometry changed")
            x, y = index % 3 * self.width, index // 3 * (self.height + self.header)
            for number, line in enumerate(lines):
                draw.text((x + 6, y + 1 + 21 * number), line, fill="white", font=self.font)
            canvas.paste(Image.fromarray(pixels), (x, y + self.header))
        bottom = 3 * (self.height + self.header)
        elapsed = (timestamp - self.scene["q1_start_us"]) / 1e6
        if timestamp < self.scene["reset_input_us"]:
            phase = "介入前・共通の履歴"
        elif timestamp == self.scene["reset_input_us"]:
            phase = "この入力窓の直前にh/cを1回リセット"
        elif timestamp <= self.scene["q1_end_us"]:
            phase = "Q1連続区間・両枝とも状態更新を継続"
        else:
            phase = "Q1区間終了後・活動回復も確認"
        draw.text((8, bottom + 1), f"{self.scene['sequence']} | source={timestamp} us | "
                  f"動画={(timestamp-self.scene['start_us'])/1e6:.3f}s | 低活動開始から{elapsed:+.3f}s | {phase}",
                  fill="white", font=self.font)
        draw.text((8, bottom + 23), f"Events={row['event_count']:,} / {row['window_us']/1000:.3f} ms | "
                  f"{row['event_rate_hz']/1e6:.3f} M events/s | {row['group']} | "
                  "全画面・クラス別評価。紫背景は対象Q1区間。同一物体の追跡は行いません。", fill="white", font=self.small)
        x = 8
        for name, color in zip(self.class_names, self.palette):
            draw.rectangle((x, bottom + 49, x + 12, bottom + 61), fill=tuple(int(v) for v in color))
            draw.text((x + 16, bottom + 45), name, fill="white", font=self.small)
            x += 31 + int(draw.textlength(name, font=self.small))
        canvas.paste(self.chart, (0, bottom + 79))
        x = self.x(timestamp)
        draw.line((x, bottom + 78, x, bottom + 144), fill="#ffd07b", width=2)
        draw.text((8, bottom + 145), f"活動軸: 0–{self.ymax/1e6:.2f} M events/s、native入力時刻・補間なし", fill="#cccccc", font=self.small)
        return canvas
