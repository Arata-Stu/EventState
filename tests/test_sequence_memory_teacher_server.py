"""Small CPU fixtures, to be run in the training server environment."""
from PIL import Image
import pytest
import torch

from event_state.evaluation.sequence_memory_teacher import MemoryTeacher
from test_sequence_memory_teacher_stdlib import TRAIN, cache_metadata, fixture
from tools import cache_dinov3_features as cache


def test_cache_is_exact_and_read_only(tmp_path, monkeypatch):
    backend, frame = fixture(tmp_path)
    teacher = MemoryTeacher(backend, "cache")
    path = cache_metadata(teacher)
    tokens = torch.full((880, 384), 1.234567, dtype=torch.float16)
    payload = dict(format_version=2, dataset="M3ED", split="all", sequence_name=TRAIN,
                   timestamp=20, frame_index=1, source_image=f"{TRAIN}/aligned_rgb/20.png",
                   grid_size=[22, 40], input_size=[352, 640], cache_dtype="float16",
                   model_identifier=teacher.model["identifier"], checkpoint_identifier=teacher.model["checkpoint"],
                   patch_tokens=tokens)
    torch.save(payload, path)
    saved = path.read_bytes()
    monkeypatch.setattr(cache, "load_teacher", lambda *_: pytest.fail("cache should not load a model"))
    out = teacher.get(frame)
    assert out.dtype == torch.float32 and torch.equal(out, tokens.float())
    assert path.read_bytes() == saved and not out.requires_grad
    teacher.verify()
    blank_patch = tokens.clone()
    blank_patch[500].zero_()
    for change in (dict(timestamp=21), dict(checkpoint_identifier={"sha256": "wrong"}),
                   dict(patch_tokens=tokens.float()), dict(patch_tokens=tokens[:-1]),
                   dict(patch_tokens=blank_patch),
                   dict(patch_tokens=torch.full_like(tokens, float("nan")))):
        torch.save({**payload, **change}, path)
        with pytest.raises(ValueError):
            MemoryTeacher(backend).get(frame)


@pytest.mark.parametrize("source,red", [("auto", 240), ("png", 240), ("png-rb", 40)])
def test_png_crop_color_freeze_and_no_download(tmp_path, monkeypatch, source, red):
    backend, frame = fixture(tmp_path)
    path = backend.prepared_root / TRAIN / "aligned_rgb/20.png"
    image = Image.new("RGB", (640, 360))
    image.paste((240, 80, 40), (0, 4, 640, 356))
    image.save(path)
    saved = path.read_bytes()
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    teacher = MemoryTeacher(backend, source)
    monkeypatch.setattr(cache, "load_teacher", lambda *_: pytest.fail("missing offline source"))
    with pytest.raises(FileNotFoundError, match="no download"):
        teacher.get(frame)
    hub = tmp_path / ("facebookresearch_dinov3_" + "a" * 40)
    hub.mkdir()
    (hub / "hubconf.py").touch()

    class TinyTeacher(torch.nn.Module):
        def forward_features(self, x):
            assert not self.training and not torch.is_grad_enabled()
            assert x.shape == (1, 3, 352, 640)
            assert torch.allclose(x[:, 0], torch.full_like(x[:, 0], (red/255 - 0.485)/0.229))
            return {"x_norm_patchtokens": x[:, 0, :1, :1].expand(1, 880, 384)}

    def load(args, weights):
        assert args.source == "local" and args.repository == str(hub.resolve())
        assert weights == str(teacher.weights)
        return TinyTeacher()

    monkeypatch.setattr(cache, "load_teacher", load)
    result = teacher.get(frame)
    assert result.shape == (880, 384) and result.dtype == torch.float32 and not result.requires_grad
    assert torch.equal(result, result.half().float())
    assert path.read_bytes() == saved and not teacher.cache.exists()
    teacher.verify()
