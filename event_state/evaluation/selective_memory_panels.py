"""Synchronized M3ED Stage 1 features and patch-wise selective-memory diagnostics."""

from __future__ import annotations

import math

from .placement_feature_panels import _fonts

DELTA_LIMIT = 0.10
_TILE = (480, 264)  # 12 pixels per patch, no interpolation across a 40 x 22 patch grid.
_HEADER = 36
_ROW = _TILE[1] + _HEADER
_IDS = ("E0", "E1", "M1", "M2")
_ACCENTS = ("#91c7ff", "#c2b1ff", "#63e0c4", "#ffc477")
_TEXT = "#f3f7fb"
_MUTED = "#bdccdf"
_ROI = "#ffeb57"


def _ramp(*stops):
    import numpy as np

    # A distinct center bin keeps an exact zero delta neutral.
    x = np.linspace(0, len(stops) - 1, 257)
    channels = [np.interp(x, range(len(stops)), channel) for channel in zip(*stops)]
    return np.rint(np.stack(channels, axis=-1)).astype(np.uint8)


def _roi_box(roi):
    """Convert a half-open box in the 640 x 352 crop to inclusive display pixels."""
    x0, y0, x1, y1 = roi
    if not (0 <= x0 < x1 <= 640 and 0 <= y0 < y1 <= 352):
        raise ValueError("ROI must lie inside the aligned 640x352 crop")
    return (math.floor(.75 * x0), math.floor(.75 * y0),
            math.ceil(.75 * x1) - 1, math.ceil(.75 * y1) - 1)


class MemoryPanels:
    """Use a single projection supplied by the caller and fixed diagnostic scales."""

    size = (4 * _TILE[0], 4 * _ROW)

    def __init__(self, sequence, font=None):
        import numpy as np
        from PIL import Image, ImageDraw

        self.ja = ja = bool(font)
        self.main, self.small = _fonts(str(font) if ja else None)
        self.past_lut = _ramp((13, 21, 34), (25, 86, 106), (20, 160, 156),
                              (123, 212, 162), (255, 242, 148))
        self.write_lut = np.array([(28, 42, 59), (255, 164, 67)], dtype=np.uint8)
        self.delta_lut = _ramp((107, 198, 255), (41, 108, 216), (24, 28, 41),
                               (195, 47, 66), (255, 140, 123))
        self.template = Image.new("RGB", self.size, "#101b2b")
        ink = ImageDraw.Draw(self.template)

        def heading(row, col, label, accent):
            x, y = col * _TILE[0], row * _ROW
            ink.rectangle((x, y, x + 479, y + _HEADER - 1), fill="#1b2b40")
            ink.rectangle((x, y, x + 4, y + _HEADER - 1), fill=accent)
            ink.text((x + 16, y + 18), label, anchor="lm", font=self.small, fill=_TEXT)

        scene = {"car_urban_day_ucity_small_loop": "UCity",
                 "car_urban_day_rittenhouse": "Rittenhouse"}.get(sequence, sequence)
        top = (("RGB   参照画像", "GEP   イベント入力", "DINOv3   RGB教師の特徴") if ja else
               ("RGB   Reference", "GEP   Event input", "DINOv3   RGB teacher features"))
        for col, label in enumerate((*top, f"M3ED   /   {scene}")):
            heading(0, col, label, "#8aa0b9")
        ink.text((240, 168), "対応するRGB画像なし" if ja else "No aligned RGB frame",
                 anchor="mm", font=self.main, fill=_MUTED)

        names = (("Encoder（z蒸留）", "Encoder＋LSTM（h蒸留）", "Encoder＋Memory（y蒸留）",
                  "Encoder＋LSTM＋Memory（y蒸留）") if ja else
                 ("Encoder (z distill.)", "Encoder + LSTM (h distill.)", "Encoder + Memory (y distill.)",
                  "Encoder + LSTM + Memory (y distill.)"))
        for col, key in enumerate(_IDS):
            heading(1, col, f"{key}  {names[col]}", _ACCENTS[col])
        for row, token in ((2, "z"), (3, "h")):
            titles = ((f"Memory 適用前の {token}", "過去の寄与   r(1−w)", "書き込み   w",
                       "教師との類似度の変化   Δcos") if ja else
                      (f"Before memory   {token}", "Past weight   r(1-w)", "Write   w",
                       "Teacher cosine change"))
            for col, title in enumerate(titles):
                heading(row, col, f"{_IDS[row]}  {title}", _ACCENTS[row])

        # Leave the first line for the two clocks. Legend and heatmaps share their LUTs.
        x = 3 * _TILE[0] + 16

        def note(dx, y, label, anchor="lm"):
            ink.text((x + dx, y), label, anchor=anchor, fill=_MUTED, font=self.small)

        def bar(lut, dx, y, width):
            gradient = Image.fromarray(lut[None]).resize((width, 12), Image.Resampling.NEAREST)
            self.template.paste(gradient, (x + dx, y - 6))

        note(0, 91, "PCA 色軸は全条件共通   /   cos は教師との類似度" if ja
             else "Shared PCA colors    /    cos = similarity to teacher")
        ink.line((x, 111, x + 447, 111), fill="#30445c")
        note(0, 136, "過去の寄与" if ja else "Past weight")
        note(165, 136, "0%", "rm")
        bar(self.past_lut, 177, 136, 207)
        note(447, 136, "100%", "rm")
        note(0, 170, "書き込み" if ja else "Write")
        for i, dx in enumerate((141, 293)):
            ink.rectangle((x + dx, 163, x + dx + 19, 177), fill=tuple(self.write_lut[i].tolist()),
                          outline="#8ba0b4")
            note(dx + 30, 170, (("0   保持", "1   更新") if ja else ("0   Keep", "1   Update"))[i])
        note(0, 208, "Δcos  =  Memory 適用後 − 適用前" if ja else "Cosine change  =  after - before memory")
        bar(self.delta_lut, 0, 234, 448)
        note(0, 264, "−0.10 以下   低下" if ja else "-0.10 or less")
        note(224, 264, "0", "mm")
        note(447, 264, "向上   +0.10 以上" if ja else "+0.10 or more", "rm")

    def draw(self, *, rgb, events, colors, past, write, delta, cosine,
             elapsed_s, relative_s, activity_group, roi):
        import numpy as np
        from PIL import Image, ImageDraw

        canvas = self.template.copy()
        ink = ImageDraw.Draw(canvas)
        box = _roi_box(roi) if roi is not None else None

        def place(row, col, values, *, patch=True):
            values = np.asarray(values)
            expected = (22, 40, 3) if patch else (352, 640, 3)
            if values.shape != expected or values.dtype != np.uint8:
                raise ValueError(f"Expected an RGB uint8 array of shape {expected}")
            method = Image.Resampling.NEAREST if patch else Image.Resampling.BILINEAR
            tile = Image.fromarray(values).resize(_TILE, method)
            if box is not None:
                overlay = ImageDraw.Draw(tile)
                overlay.rectangle(box, outline="#131923", width=2)
                overlay.rectangle(box, outline=_ROI)
            canvas.paste(tile, (col * _TILE[0], row * _ROW + _HEADER))

        def value(row, col, text, fill):
            ink.text(((col + 1) * _TILE[0] - 14, row * _ROW + 18), text,
                     anchor="rm", fill=fill, font=self.small)

        def feature(row, col, key, accent):
            if not math.isfinite(cosine[key]):
                raise ValueError(f"Nonfinite cosine for {key}")
            place(row, col, colors[key])
            value(row, col, f"cos  {cosine[key]:.4f}", accent)

        value(0, 3, f"{'活動' if self.ja else 'Activity'}   {activity_group}", "#9be4e6")
        ink.text((1456, 60), f"{'Q1 開始' if self.ja else 'Q1 onset'}   {relative_s:+.2f} s",
                 anchor="lm", font=self.main, fill=_TEXT)
        ink.text((1904, 60), f"{'再生' if self.ja else 'Video'}   {elapsed_s:.2f} s",
                 anchor="rm", font=self.small, fill=_MUTED)
        if box is not None:
            # The highlighted crop is a visual locator; the numbers are full-frame means.
            value(0, 0, "黄枠は固定ROI   /   数値は全画面平均" if self.ja
                  else "Yellow ROI   /   Full-frame means", _ROI)
        if rgb is not None:
            place(0, 0, rgb, patch=False)
        place(0, 1, events, patch=False)
        place(0, 2, colors["teacher"])
        for col, key in enumerate(_IDS):
            feature(1, col, key, _ACCENTS[col])

        for row, key in enumerate(("M1", "M2"), 2):
            feature(row, 0, key + "_pre", _ACCENTS[row])
            p, w, d = (np.asarray(source[key], dtype=np.float32) for source in (past, write, delta))
            if any(a.shape != (22, 40) or not np.isfinite(a).all() for a in (p, w, d)):
                raise ValueError("Expected finite 22x40 grids for past weight, write and cosine change")
            if (p < 0).any() or (p > 1).any() or not ((w == 0) | (w == 1)).all():
                raise ValueError("Expected past weights in [0, 1] and binary writes")
            place(row, 1, self.past_lut[np.rint(p * 256).astype(int)])
            place(row, 2, self.write_lut[w.astype(int)])
            signed = np.rint(np.clip(d / DELTA_LIMIT, -1, 1) * 128).astype(int)
            place(row, 3, self.delta_lut[128 + signed])
            for col, text in enumerate((f"{p.mean():.1%}", f"{w.mean():.1%}", f"{d.mean():+.4f}"), 1):
                value(row, col, text, _ACCENTS[row])
        return canvas
