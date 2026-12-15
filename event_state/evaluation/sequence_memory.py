"""Selective memory replay on the verified final residual E1 checkpoint."""
from __future__ import annotations

from event_state.evaluation.sequence_activity_gate import CONDITION
from event_state.evaluation.sequence_retention_backend import SequenceRetentionBackend

LABELS = {
    "D0": "現在窓z・z専用head",
    "D0h": "現在窓h・毎窓リセット",
    "D1": "既存LSTM・履歴保持",
    "D2": "局所活動で選択",
    "D3": "現在の教師との類似度で選択（Oracle）",
    "D4": "保存時からの教師変化で選択（Oracle）",
    "D5": "学習済みゲート・イベントのみ",
}
ORACLES = ("D3", "D4")


def policies(*, event_only, learned):
    return tuple(k for k in LABELS if not (k in ORACLES and event_only)
                 and (k != "D5" or learned))


def validate_thresholds(occupancy, stability):
    if not 0 < occupancy <= 1 or not -1 <= stability <= 1:
        raise ValueError("Expected active pixel fraction in (0,1] and teacher cosine in [-1,1]")


def patch_weights(bounds, grid, patch_size, device):
    """Average diagnostic values by their actual intersection with the crop."""
    import torch
    x0, y0, x1, y1 = bounds
    rows, cols = grid

    def overlap(lo, hi, count):
        start = torch.arange(count, device=device) * patch_size
        return ((start + patch_size).clamp(max=hi) - start.clamp(min=lo)).clamp(min=0)

    return (overlap(y0, y1, rows)[:, None] * overlap(x0, x1, cols)).float().flatten()


class PatchMemory:
    """All policies share the current candidate, never each other's state or decisions."""

    def __init__(self, *, occupancy, stability, controller=None):
        validate_thresholds(occupancy, stability)
        self.occupancy, self.stability = occupancy, stability
        self.controller = controller
        self.reset()

    def reset(self):
        self.features = {}
        self.ages = {}
        self.saved_teacher = None
        self.timestamp = None

    def advance(self, current, activity, timestamp, *, project_h, teacher=None):
        import torch
        from event_state.models.selective_memory import cosine

        if self.timestamp is not None and timestamp <= self.timestamp:
            raise ValueError("Non-increasing memory timestamps")
        if self.timestamp is not None and (teacher is None) != (self.saved_teacher is None):
            raise ValueError("Teacher availability cannot change within a sequence")
        if current.ndim != 2 or activity.shape != current.shape[:1]:
            raise ValueError("Mismatched current tokens and patch activity")
        if not torch.isfinite(current).all() or not ((activity >= 0) & (activity <= 1)).all():
            raise ValueError("Invalid memory candidate or activity")
        dt = (timestamp - self.timestamp) / 1e6 if self.timestamp is not None else 0.
        outputs, gates = {}, {}

        def store(key, value, updated, read, write):
            self.features[key] = updated
            if self.timestamp is None:
                age = torch.zeros_like(activity)
            else:
                age = (1 - write) * (self.ages[key] + dt)
            self.ages[key] = age
            # Reading immediately after a write contributes no past information.
            gates[key] = dict(read=read, write=write, past_weight=read * (1 - write), age_s=age)
            outputs[key] = value

        def choose(key, read):
            # Hard decisions: keep and read the old token or replace it entirely.
            if self.timestamp is None:
                read = torch.zeros_like(activity, dtype=torch.bool)
            value = torch.where(read[:, None], self.features.get(key, current), current)
            store(key, value, value, read.float(), (~read).float())

        choose("D2", activity < self.occupancy)
        if self.controller is not None:
            out, new, read, write, _ = self.controller(current, activity, self.features.get("D5"))
            store("D5", out, new, read, write)
        if teacher is not None:
            if not torch.isfinite(teacher).all() or (teacher.norm(dim=-1) == 0).any():
                raise ValueError("Invalid teacher tokens")
            now = cosine(project_h(current), teacher)
            old = cosine(project_h(self.features.get("D3", current)), teacher)
            anchor = self.saved_teacher if self.saved_teacher is not None else teacher
            stable = cosine(anchor, teacher)
            if not torch.isfinite(torch.stack((now, old, stable))).all():
                raise ValueError("Invalid teacher similarity")
            choose("D3", old > now)
            choose("D4", stable >= self.stability)
            self.saved_teacher = torch.where(gates["D4"]["read"][:, None].bool(), anchor, teacher)
        self.timestamp = timestamp
        return outputs, gates


class MemoryBackend(SequenceRetentionBackend):
    """Use a fresh zero-state pass over the final LSTM as the shared h candidate."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        temporal = self.model.temporal_model
        if (self.condition != CONDITION or temporal.after_blocks != (12,)
                or len(temporal.stages) != 1 or temporal.skip_scale is None
                or int(self.model.event_encoder.patch_size) != 16):
            raise ValueError("Expected the verified T32 E1 final residual ViT-S/16")
        self.memory = None
        self.teacher = None

    def configure(self, *, teacher, controller, occupancy, stability, reseed_us=None, roi=None):
        self.teacher = teacher
        self.memory = PatchMemory(occupancy=occupancy, stability=stability, controller=controller)
        self.policies = policies(event_only=teacher is None, learned=controller is not None)
        self.diagnostic_fields = ("read", "write", "past_weight", "age_s")
        if teacher is not None:
            self.diagnostic_fields += ("teacher_cosine",)
        self.reseed_us, self.roi = reseed_us, roi
        self.roi_weights = None
        self.identity.update(
            policies=list(self.policies), occupancy=occupancy, stability=stability,
            reseed_us=reseed_us, candidate="reset h, shared frozen h_projector and h head",
            oracle_inputs=[k for k in self.policies if k in ORACLES],
            memory_policy="independent per-patch histories, initialized on first input",
        )
        self.reset()

    def reset(self):
        super().reset()
        if getattr(self, "memory", None) is not None:
            self.memory.reset()

    def fork_without_history(self):
        branch = super().fork_without_history()
        branch.memory = PatchMemory(occupancy=self.memory.occupancy, stability=self.memory.stability,
                                    controller=self.memory.controller)
        return branch

    def extract(self, frame, *, continuous=False, bare_z=False):
        """Frozen backbone pass; outside inference_mode for downstream gate training."""
        from torch.nn import functional as F

        with self._torch.no_grad():
            value, position = self._frame_input(frame)
            native = self.model(value[:, None], state=self.state if continuous else None)
            self._sequence, self._timestamp, self._frame_index = position
            self.state = native["state"] if continuous else None
            if continuous:
                # The only recurrence is *after* block 12. Reuse its input z exactly.
                stage = self.model.temporal_model
                delta, _ = stage.stages[0](native["z"], None)
                current = (native["z"] + stage.skip_scale.reshape(()) * delta)[0, 0]
                if bare_z:
                    native["bare_z"] = self.model.encode_event(value)[0]
            else:
                current = native["h"][0, 0]
            patch = int(self.model.event_encoder.patch_size)
            active = (frame["events"][1, 4:356] < 1).float().to(self.device)
            activity = F.avg_pool2d(active[None, None], patch)
            return current, activity.flatten(), native if continuous else None, tuple(activity.shape[-2:])

    def _diagnostics(self, outputs, gates, teacher):
        from event_state.models.selective_memory import cosine

        values = {}
        for key, features in outputs.items():
            fields = dict(gates.get(key, {}))
            if teacher is not None:
                fields["teacher_cosine"] = cosine(self.model.project_h(features), teacher)
            for name, array in fields.items():
                values[key, name] = array
        data = self._torch.stack(list(values.values()))
        means = {"diagnostics": data.mean(dim=1)}
        if self.roi_weights is not None:
            means["roi_diagnostics"] = (data * self.roi_weights).sum(dim=1) / self.roi_weights.sum()
        result = {}
        for scope, averages in means.items():
            result[scope] = {key: dict.fromkeys(self.diagnostic_fields) for key in self.policies}
            for (key, field), average in zip(values, averages.tolist()):
                result[scope][key][field] = average
        return result

    def step(self, frame, predict=True, *, d5_maps=False):
        if d5_maps and "D5" not in self.policies:
            raise ValueError("D5 maps require a trained controller")
        with self._torch.inference_mode():
            current, activity, native, grid = self.extract(frame, continuous=True, bare_z=predict)
            if self._timestamp == self.reseed_us:
                self.memory.reset()
            teacher = None if self.teacher is None else self.teacher.get(frame)
            selected, gates = self.memory.advance(
                current, activity, self._timestamp, project_h=self.model.project_h, teacher=teacher)
            if not predict:
                return None
            outputs = dict(D0h=current, D1=native["h"][0, 0], **selected)
            # D0 is the original encoder-only path. Its z projector was not trained.
            masks = {"D0": self._prediction(native["bare_z"], "z", grid)}
            for key, tokens in outputs.items():
                masks[key] = self._prediction(tokens, "h", grid)
            if self.roi is not None and self.roi_weights is None:
                self.roi_weights = patch_weights(self.roi, grid,
                    int(self.model.event_encoder.patch_size), self.device)
            result = dict(predictions=masks, **self._diagnostics(outputs, gates, teacher))
            if d5_maps:
                result["d5_maps"] = {
                    field: gates["D5"][field].reshape(grid).float().cpu().numpy()
                    for field in ("past_weight", "write")
                }
            return result

    def close(self):
        self.memory = None
        self.teacher = None
        super().close()
