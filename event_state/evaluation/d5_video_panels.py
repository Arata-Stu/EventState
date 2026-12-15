"""Synchronized native-pixel Semantic predictions, car errors and D5 memory maps."""
from __future__ import annotations

import math

from .placement_feature_panels import _class_palette, _fonts
from .selective_memory_panels import _ramp
from .sequence_memory import LABELS
from .sequence_retention_metrics import CAR_CLASS, IGNORE_INDEX, validate_roi
from .sequence_retention_panels import as_percent
from tools.render_sequence_retention_episode import checked_mask


_W, _H = 640, 352
_HEADER = 48
_ROW = _H + _HEADER
_POLICIES = ("D1", "D2", "D5")
_ACCENTS = ("#91c7ff", "#ffc477", "#63e0c4")
_INK, _MUTED, _ROI = "#f2f6fb", "#becddd", "#ffeb57"
_TP, _FP, _FN = (68, 230, 152), (255, 88, 72), (77, 191, 255)


def _car_iou(prediction, target):
    """Per-frame IoU over valid pixels of the entire image, excluding absent unions."""
    import numpy as np

    if target is None:
        return None
    truth = target == CAR_CLASS
    predicted = (prediction == CAR_CLASS) & (target != IGNORE_INDEX)
    union = np.count_nonzero(truth | predicted)
    return np.count_nonzero(truth & predicted) / union if union else None


def _car_overlay(rgb, prediction, target, ignored_color):
    """The dimmed reference remains visible where both masks agree on non-car."""
    import numpy as np

    overlay = np.zeros((_H, _W, 3), dtype=np.uint8) if rgb is None else rgb // 3
    predicted, truth = prediction == CAR_CLASS, target == CAR_CLASS
    overlay[predicted & truth] = _TP
    overlay[predicted & ~truth] = _FP
    overlay[~predicted & truth] = _FN
    overlay[target == IGNORE_INDEX] = ignored_color
    return overlay


class D5Panels:
    """Each of the nine tiles uses the same 640x352 crop and pixel coordinates."""

    size = (3 * _W, _HEADER + 3 * _ROW)

    def __init__(self, sequence, font=None):
        import numpy as np
        from PIL import Image, ImageDraw

        self.ja = ja = bool(font)
        self.main, self.small = _fonts(str(font) if font else None)
        self.palette = np.frombuffer(_class_palette()[0], dtype=np.uint8).reshape(256, 3)
        self.past_lut = _ramp((13, 21, 34), (25, 86, 106), (20, 160, 156),
                              (123, 212, 162), (255, 242, 148))
        self.write_lut = np.array([(28, 42, 59), (255, 164, 67)], dtype=np.uint8)
        self.template = Image.new("RGB", self.size, "#101b2b")
        ink = ImageDraw.Draw(self.template)

        def title(row, col, name, accent="#8aa0b9"):
            x, y = col * _W, _HEADER + row * _ROW
            ink.rectangle((x, y, x + _W - 1, y + _HEADER - 1), fill="#1b2b40")
            ink.rectangle((x, y, x + 4, y + _HEADER - 1), fill=accent)
            ink.text((x + 16, y + 24), name, anchor="lm", font=self.main, fill=_INK)

        def chip(x, y, rgb, text):
            ink.rectangle((x, y - 7, x + 16, y + 8), fill=tuple(map(int, rgb)), outline="#92a2b6")
            ink.text((x + 23, y), text, font=self.small, fill=_MUTED, anchor="lm")

        scene = {"car_urban_day_ucity_small_loop": "UCity small loop",
                 "car_urban_day_rittenhouse": "Rittenhouse"}.get(sequence, sequence)
        ink.text((16, 24), "M3ED   /   " + scene, font=self.main, anchor="lm", fill=_INK)
        backbone = ("E1_b12_skip_seq32   E1 Encoder＋LSTM（h蒸留）・12層後スキップ・T32" if ja else
                    "E1_b12_skip_seq32   E1 Encoder + LSTM (h distill.) / Block 12 skip / T32")
        ink.text((960, 24), backbone, font=self.small, anchor="mm", fill=_MUTED)
        title(0, 0, "RGB   参照画像" if ja else "RGB   Reference")
        title(0, 1, "GEP   イベント入力" if ja else "GEP   Event input")
        title(0, 2, "InternImage   疑似ラベル" if ja else "InternImage   Pseudo-label")
        chip(_W * 2 + 380, 72, self.palette[CAR_CLASS], "車" if ja else "Car")
        chip(_W * 2 + 475, 72, self.palette[IGNORE_INDEX], "除外画素" if ja else "Ignored")
        names = ("LSTM with history", "Local activity rule", "Learned event-only gate")
        for i, key in enumerate(_POLICIES):
            title(1, i, f"{key}   {LABELS[key] if ja else names[i]}", _ACCENTS[i])

        title(2, 0, "D5   車の予測" if ja else "D5   Car pixels", _ACCENTS[2])
        title(2, 1, "D5   過去の重み" if ja else "D5   Past weight", _ACCENTS[2])
        title(2, 2, "D5   書き込み" if ja else "D5   Write gate", _ACCENTS[2])
        y = _HEADER + 2 * _ROW + 24
        chip(194, y, _TP, "TP 一致" if ja else "TP Correct")
        chip(329, y, _FP, "FP 誤検出" if ja else "FP Extra")
        chip(476, y, _FN, "FN 見逃し" if ja else "FN Missed")
        ink.text((_W + 256, y), "0%", anchor="rm", font=self.small, fill=_MUTED)
        bar = Image.fromarray(self.past_lut[None]).resize((164, 14), Image.Resampling.NEAREST)
        self.template.paste(bar, (_W + 266, y - 7))
        ink.text((_W + 440, y), "100%", anchor="lm", font=self.small, fill=_MUTED)
        chip(2 * _W + 239, y, self.write_lut[0], "0 保持" if ja else "0 Keep")
        chip(2 * _W + 373, y, self.write_lut[1], "1 更新" if ja else "1 Update")

    def draw(self, *, rgb, events, target, predictions, past_weight, write, relative_s, roi):
        import numpy as np
        from PIL import Image, ImageDraw

        if not math.isfinite(relative_s):
            raise ValueError("Expected finite time relative to Q1")
        if roi is not None:
            x0, y0, x1, y1 = validate_roi(roi, _W, _H)
        if target is not None:
            target = checked_mask(target, (_H, _W), target=True)
        masks = {k: checked_mask(predictions[k], (_H, _W)) for k in _POLICIES}
        p, w = np.asarray(past_weight), np.asarray(write)
        if (p.shape != (22, 40) or w.shape != p.shape or not np.isfinite(p).all()
                or (p < 0).any() or (p > 1).any() or not ((w == 0) | (w == 1)).all()):
            raise ValueError("Expected 22x40 D5 past weights in [0,1] and binary writes")
        canvas = self.template.copy()
        ink = ImageDraw.Draw(canvas)

        def value(row, col, text, color=_MUTED):
            ink.text(((col + 1) * _W - 16, _HEADER + row * _ROW + 24), text,
                     anchor="rm", font=self.small, fill=color)

        def tile(row, col, pixels, *, patches=False):
            shape = (22, 40, 3) if patches else (_H, _W, 3)
            if pixels.shape != shape or pixels.dtype != np.uint8:
                raise ValueError(f"Expected uint8 RGB array {shape}")
            image = Image.fromarray(pixels)
            if patches:
                image = image.resize((_W, _H), Image.Resampling.NEAREST)
            if roi is not None:
                draw = ImageDraw.Draw(image)
                box = (x0, y0, x1 - 1, y1 - 1)
                draw.rectangle(box, outline="#131923", width=3)
                draw.rectangle(box, outline=_ROI, width=2)
            canvas.paste(image, (col * _W, 2 * _HEADER + row * _ROW))

        def missing(row, col, message):
            ink.text((col * _W + _W // 2, 2 * _HEADER + row * _ROW + _H // 2), message,
                     anchor="mm", font=self.main, fill=_MUTED)

        ja = self.ja
        clock = "Q1 開始から" if ja else "From Q1 onset"
        ink.text((1904, 24), f"{clock}   {relative_s:+.2f} s", anchor="rm", font=self.main, fill=_INK)
        if roi is not None:
            value(0, 0, "黄枠は固定領域" if ja else "Yellow box = fixed region", _ROI)
        value(0, 1, "数値は各フレームの全画面集計" if ja else "Full-frame values at this instant")
        if rgb is None:
            missing(0, 0, "対応するRGB画像なし" if ja else "No aligned RGB image")
        else:
            tile(0, 0, rgb)
        tile(0, 1, events)
        if target is None:
            for row, col in ((0, 2), (2, 0)):
                missing(row, col, "対応する疑似ラベルなし" if ja else "No matching pseudo-label")
        else:
            tile(0, 2, self.palette[target])
            tile(2, 0, _car_overlay(rgb, masks["D5"], target, self.palette[IGNORE_INDEX]))
        for i, key in enumerate(_POLICIES):
            tile(1, i, self.palette[masks[key]])
            value(1, i, ("車IoU   " if ja else "Car IoU   ") + as_percent(_car_iou(masks[key], target)),
                  _ACCENTS[i])
        tile(2, 1, self.past_lut[np.rint(p * 256).astype(int)], patches=True)
        tile(2, 2, self.write_lut[w.astype(int)], patches=True)
        value(2, 1, f"{p.mean():.1%}", _ACCENTS[2])
        value(2, 2, f"{w.mean():.1%}", _ACCENTS[2])
        return canvas
