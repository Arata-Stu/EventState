"""Synchronized Semantic and patch-feature panels for the M3ED E0/E1 review."""

READOUTS = ("E0_z", "E1_z", "E1_h", "E1_reset")
HEAT_LIMIT = 0.25
_TILE = (480, 264)
_TOPS = (78, 406, 710)
_ACCENTS = ("#85caff", "#63ddc5", "#c4b0ff", "#ffc66b")


def _heat_colors():
    """One fixed ramp for all frames, including the on-screen scale."""
    import numpy as np

    stops = [(13, 23, 40), (55, 68, 143), (160, 59, 135), (240, 102, 75), (255, 234, 129)]
    values = np.linspace(0, len(stops) - 1, 256)
    channels = [np.interp(values, range(len(stops)), channel) for channel in zip(*stops)]
    return np.rint(np.stack(channels, axis=-1)).astype(np.uint8)


class ReadoutPanels:
    """Three trained readouts and an h-head control using only the current window."""

    size = (1920, 1080)

    def __init__(self, sequence, font_path):
        from PIL import Image, ImageDraw
        from .placement_feature_panels import _class_palette, _fonts

        ja = bool(font_path)
        main, self.small = _fonts(str(font_path) if ja else None)
        self.palette, classes = _class_palette()
        self.heat = _heat_colors()
        self.template = Image.new("RGB", self.size, "#0e1725")
        draw = ImageDraw.Draw(self.template)
        draw.text((14, 5), f"M3ED    {sequence}", font=main, fill="#f4f8ff")
        draw.rectangle((0, 44, 1919, 77), fill="#1b2b3e")
        headings = (("RGB  参照のみ", "GEP  イベント入力", "InternImage  疑似ラベル", "h の履歴差") if ja else
                    ("RGB reference only", "GEP event input", "InternImage pseudo-label", "History effect on h"))
        for col, label in enumerate(headings):
            draw.text((col * _TILE[0] + 14, 48), label, font=self.small, fill="#edf4ff")
        draw.text((1632, 48), "0", font=self.small, fill="#edf4ff")
        self.template.paste(Image.fromarray(self.heat[None]).resize((176, 12)), (1654, 55))
        draw.text((1842, 48), f"{HEAT_LIMIT}+", font=self.small, fill="#edf4ff")
        # Labels and missing observations are static. A present image covers the placeholder.
        for col, what in ((0, "RGB"), (2, "疑似ラベル" if ja else "label")):
            label = f"同時刻の{what}なし" if ja else f"No {what} at this timestamp"
            draw.text((col * 480 + 95, _TOPS[0] + 118), label, font=main, fill="#abbccc")

        if ja:
            names = ["E0 Encoder（z蒸留）"] + ["E1 Encoder＋LSTM（h蒸留）"] * 3
            modes = ("LSTMなし", "学習時のみLSTM", "履歴保持", "診断・毎窓リセット")
            features = ("z 特徴", "z 特徴", "h 特徴・履歴保持", "h 特徴・毎窓リセット")
            legend = ("背景", "建物", "フェンス", "人", "ポール", "道路", "歩道", "植生", "車", "壁", "交通標識", "除外")
            notes = ("特徴色は系列内で固定したPCAの第1〜3成分。E0のz、E1のz、E1のhはそれぞれ別の色軸です。右2列のhのみ同じ色軸で比較できます。",
                     "右上は同じ入力に対する 1 − cos(h 履歴保持, h 毎窓リセット)。明るいほど履歴による特徴の変化が大きく、精度の改善量は示しません。")
        else:
            names = ["E0 Encoder (z distillation)"] + ["E1 Encoder + LSTM (h distillation)"] * 3
            modes = ("No LSTM", "LSTM at training only", "History kept", "Control, reset each window")
            features = ("z features", "z features", "h features with history", "h features after reset")
            legend = [name.replace("_", " ") for name in classes] + ["ignored"]
            notes = ("Feature colors use the first three PCA components, fixed over time per representation. Only the two h columns share a color basis.",
                     "Top right shows 1 - cos(h with history, h reset) on the same input. Brighter patches indicate larger feature changes. Accuracy can increase or decrease.")

        for i, key in enumerate(READOUTS):
            x = i * _TILE[0]
            draw.rectangle((x, 342, x + 479, 405), fill="#2f2930" if i == 3 else "#192939")
            draw.rectangle((x, 342, x + 479, 345), fill=_ACCENTS[i])
            draw.text((x + 14, 347), names[i], font=main, fill="#f5f7ff")
            readout = "z" if i < 2 else "h"
            draw.text((x + 14, 377), f"Semantic   {readout}   /   {modes[i]}", font=self.small, fill=_ACCENTS[i])
            draw.text((x + 14, 677), f"{key}    /    PCA   {features[i]}", font=self.small, fill=_ACCENTS[i])
        for i, label in enumerate(legend):
            x = 14 + 160 * i
            offset = 3 * (255 if i == len(classes) else i)
            color = tuple(self.palette[offset:offset + 3])
            draw.rectangle((x, 988, x + 17, 1005), fill=color, outline="#92a7b9")
            draw.text((x + 25, 983), label, font=self.small, fill="#e4eef8")
        for i, note in enumerate(notes):
            draw.text((14, 1017 + 28 * i), note, font=self.small, fill="#bed0e3")

    def _mask(self, labels, *, target=False):
        import numpy as np
        from PIL import Image

        labels = np.asarray(labels)
        if labels.shape != (352, 640) or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("Expected a 352x640 integer Semantic mask")
        if labels.min() < 0 or (labels.max() > 10 and (not target or ((labels > 10) & (labels != 255)).any())):
            raise ValueError("Unexpected Semantic class ID")
        tile = Image.fromarray(labels.astype(np.uint8, copy=False)).resize(_TILE, Image.Resampling.NEAREST)
        tile.putpalette(self.palette)
        return tile.convert("RGB")

    def draw(self, *, rgb, events, target, predictions, features, history_distance,
             timestamp_us, elapsed_s, event_rate_hz, activity_group):
        import numpy as np
        from PIL import Image, ImageDraw

        if set(predictions) != set(READOUTS) or set(features) != set(READOUTS):
            raise ValueError("Expected E0/z, E1/z, E1/h and the E1/h reset control")
        canvas = self.template.copy()
        draw = ImageDraw.Draw(canvas)
        timing = (f"t = {elapsed_s:.3f} s      {timestamp_us} us      "
                  f"{event_rate_hz / 1e6:.3f} M events/s      {activity_group}")
        draw.text((1906 - draw.textlength(timing, font=self.small), 9), timing, font=self.small, fill="#dceefa")

        def place(pixels, col, row, *, patch=False):
            pixels = np.asarray(pixels)
            expected = (22, 40, 3) if patch else (352, 640, 3)
            if pixels.shape != expected or pixels.dtype != np.uint8:
                raise ValueError(f"Expected uint8 RGB pixels of shape {expected} in panel {row}, {col}")
            mode = Image.Resampling.NEAREST if patch else Image.Resampling.BILINEAR
            canvas.paste(Image.fromarray(pixels).resize(_TILE, mode), (col * _TILE[0], _TOPS[row]))

        if rgb is not None:
            place(rgb, 0, 0)
        place(events, 1, 0)
        if target is not None:
            canvas.paste(self._mask(target, target=True), (2 * _TILE[0], _TOPS[0]))
        values = np.asarray(history_distance, dtype=np.float32)
        if values.shape != (22, 40) or not np.isfinite(values).all():
            raise ValueError("Expected a finite 22x40 cosine distance grid")
        strength = np.rint(np.clip(values / HEAT_LIMIT, 0, 1) * 255).astype(np.uint8)
        place(self.heat[strength], 3, 0, patch=True)
        for col, key in enumerate(READOUTS):
            canvas.paste(self._mask(predictions[key]), (col * _TILE[0], _TOPS[1]))
            place(features[key], col, 2, patch=True)
        return canvas
