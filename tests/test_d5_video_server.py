"""CPU checks for a scored D5 video replay on the training server."""
import csv
from io import StringIO
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from event_state.activity_quantiles import canonical_sha256
from event_state.evaluation import d5_video as video
from event_state.evaluation.d5_video_panels import D5Panels
from event_state.evaluation.sequence_memory import MemoryBackend
from event_state.evaluation.sequence_memory_metrics import evaluate
from tools.render_sequence_retention_episode import InputProgress


def test_replay_draws_the_scored_masks_and_gates_without_altering_csv(tmp_path, monkeypatch):
    name = video.UCITY
    scene = dict(id="fixture", sequence=name, warmup_frames_before_start=1, frames=3,
                 timestamps_us=[100_000, 6_100_000, 22_100_000], q1_start_us=100_000,
                 reset_input_us=6_100_000, q1_end_us=20_100_000, end_us=22_140_000)
    rgb_dir = tmp_path / name / "aligned_rgb"
    rgb_dir.mkdir(parents=True)
    (rgb_dir.parent / "metadata.json").write_text("{}")
    Image.new("RGB", (640, 360), (3, 4, 5)).save(rgb_dir / "6100000.png")
    clock = [0, 50_000, *scene["timestamps_us"]]
    frames = {t: dict(sequence_name=name, previous_timestamp=start, timestamp=t,
                      event_count=1, events=torch.ones(3, 360, 640)) for start, t in zip(clock, clock[1:])}
    monkeypatch.setattr("event_state.dense.source.prepared_frames", lambda *_: frames.values())
    activity = SimpleNamespace(source_metadata_sha256={name: canonical_sha256({})},
                               lookup=lambda seq, t: frames[t])
    backend = MemoryBackend.__new__(MemoryBackend)
    backend._torch, backend.device = torch, torch.device("cpu")
    backend.prepared_root, backend.cfg, backend.identity = tmp_path, None, {}
    backend.model = SimpleNamespace(event_encoder=SimpleNamespace(patch_size=16), project_h=None)
    seen = []

    def extract(frame, *, continuous, bare_z):
        backend._timestamp = frame["timestamp"]
        seen.append((backend._timestamp, bare_z))
        z = torch.ones(880, 2)
        return z, torch.zeros(880), dict(bare_z=z, h=z[None, None]), (22, 40)

    def controller(current, active, saved):
        write = torch.ones_like(active)
        if saved is not None:
            write[::2] = 0
        return current, current, torch.full_like(active, .5), write, None

    mask = np.full((352, 640), 8, np.uint8)
    backend.extract = extract
    backend.ground_truth = lambda seq, t: mask if t == 6_100_000 else None
    backend._prediction = lambda *args: mask
    backend.configure(teacher=None, controller=controller, occupancy=.01, stability=.95, roi=video.UCITY_ROI)
    reference = StringIO()
    expected = evaluate(scene, backend, activity, InputProgress(scene), csv.writer(reference))
    backend.reset()
    seen.clear()
    draw = D5Panels.draw
    drawn = []

    def inspect(panel, **kw):
        drawn.append(kw["relative_s"])
        assert kw["roi"] == video.UCITY_ROI and kw["events"].shape == (352, 640, 3)
        assert kw["predictions"]["D5"] is mask
        if kw["relative_s"] == 6:
            assert kw["target"] is mask and kw["rgb"][0, 0].tolist() == [5, 4, 3]
        else:
            assert kw["target"] is None and kw["rgb"] is None
        assert kw["past_weight"].shape == kw["write"].shape == (22, 40)
        assert kw["past_weight"][0, :2].tolist() == [.5, 0.]
        assert kw["write"][0, :2].tolist() == [0., 1.]
        return draw(panel, **kw)

    def encode(ffmpeg, path, stamps, end, size, pixels):
        assert path == tmp_path / "comparison.mp4" and stamps == scene["timestamps_us"]
        assert end == scene["end_us"] and size == D5Panels.size
        assert [len(buffer) for buffer in pixels] == [3 * size[0] * size[1]] * 3

    monkeypatch.setattr(D5Panels, "draw", inspect)
    monkeypatch.setattr(video, "encode_native_video", encode)
    monkeypatch.setattr(video, "ffmpeg_executable", lambda: "ffmpeg")
    result = video.render(scene, tmp_path, backend, activity, dict(font=None, rgb_order="swap-rb"), None)
    assert result == expected
    assert (tmp_path / "frames.csv").read_bytes() == reference.getvalue().encode()
    assert seen == [(50_000, False), (100_000, True), (6_100_000, True), (22_100_000, True)]
    assert drawn == [0., 6., 22.]
    assert {f.name for f in tmp_path.glob("*.png")} == {m["filename"] for m in video.landmarks(scene).values()}
    backend.reset()
    with pytest.raises(ValueError, match="entire scored replay"):
        evaluate(scene, backend, activity, InputProgress(scene), csv.writer(StringIO()), render_d5=next)
