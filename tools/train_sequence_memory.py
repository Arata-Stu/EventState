"""Train the D5 event-only read/write controller on the three common M3ED train sequences."""
from __future__ import annotations

import argparse
from itertools import islice
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from event_state.dense.common_protocol import load_common
from event_state.dense.protocol import sha256_file
from event_state.evaluation.sequence_memory import LABELS
from event_state.evaluation.sequence_memory_teacher import TEACHER_SOURCES
from tools.b3_skip_progress import launch_and_follow
from tools.common_depth_parallel import parse_gpus, run_parallel
from tools.eval_sequence_activity_gate import CONDITION, CONDITION_LABEL, source_plan
from tools.placement_gpu import idle_placement_gpus
from tools.render_sequence_retention_episode import InputProgress, read, save, source_assets
from tools.render_sequence_retention_review import validate_sources
from tools.run_memory_ablation import _run
from tools.run_temporal_downstream import idle_gpus


STUDY = "sequence_memory_train"
LABEL = f"{CONDITION} {CONDITION_LABEL} | D5 {LABELS['D5']}"
DIM = 384
WEIGHT_DECAY = .01
MAX_GRAD_NORM = 1.
TRAIN = load_common("m3ed")["splits"]["train"]


def training_inputs(prepared_root, limit):
    """Count prepared windows. The first M3ED timestamp has no preceding event window."""
    inputs = {}
    for sequence in TRAIN:
        path = prepared_root / sequence / "metadata.json"
        meta = read(path)
        stamps = meta["timestamps"]
        count = len(stamps) - 1
        if (meta["sequence_name"] != sequence or meta["dataset"].lower() != "m3ed"
                or meta["frame_count"] != len(stamps) or count < 2
                or any(a >= b for a, b in zip(stamps, stamps[1:]))):
            raise ValueError(f"Invalid prepared training timeline for {sequence}")
        inputs[sequence] = dict(frames=min(count, limit) if limit else count,
                                metadata_sha256=sha256_file(path))
    return inputs


def _update(controller, optimizer, losses, metrics):
    import torch

    loss = torch.stack(losses).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(controller.parameters(), MAX_GRAD_NORM, error_if_nonfinite=True)
    values = {key: torch.stack([row[key] for row in metrics]).mean() for key in metrics[0]}
    values.update(loss=loss.detach(), grad_norm=norm)
    means = dict(zip(values, torch.stack(list(values.values())).tolist()))
    if not all(math.isfinite(value) for value in means.values()):
        raise ValueError("Non-finite D5 training statistics")
    optimizer.step()
    return means


def train(backend, teacher, controller, inputs, args, progress, log):
    """Carry memory and previous teacher across updates, reset both at every sequence boundary."""
    import torch
    from event_state.dense.source import prepared_frames

    if (list(backend.cfg.dataset.train_sequences) != TRAIN or list(inputs) != TRAIN
            or backend.model.training or any(p.requires_grad for p in backend.model.parameters())):
        raise ValueError("D5 requires the frozen common M3ED train3 backbone and projector")
    controller.train()
    optimizer = torch.optim.AdamW(controller.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    steps = 0
    progress.report(progress.episode_phase, force=True)
    for epoch in range(1, args.epochs + 1):
        for sequence in TRAIN:
            backend.reset()
            state = previous_teacher = None
            losses, metrics = [], []
            frames = prepared_frames(backend.prepared_root, sequence, backend.cfg, "m3ed")
            count = inputs[sequence]["frames"]
            index = 0
            for index, frame in enumerate(islice(frames, count), start=1):
                with torch.no_grad():
                    current, activity, _, _ = backend.extract(frame, continuous=False)
                    tokens = teacher.get(frame)
                loss, state, stats = controller.training_step(
                    current, activity, state, tokens, backend.model.project_h,
                    previous_teacher=previous_teacher)
                previous_teacher = tokens
                if index > 1:  # The first observation initializes memory without a gate decision.
                    losses.append(loss)
                    metrics.append(stats)
                    if len(losses) == args.tbptt or index == count:
                        means = _update(controller, optimizer, losses, metrics)
                        state = state.detach()
                        steps += 1
                        row = dict(epoch=epoch, sequence=sequence, step=steps, windows=len(losses),
                                   frame_index=index, timestamp=frame["timestamp"], **means)
                        print(json.dumps(row, allow_nan=False), file=log, flush=True)
                        losses.clear()
                        metrics.clear()
                progress.completed += 1
                progress.report(progress.episode_phase, epoch=epoch, sequence=sequence, steps=steps)
            if index != count:
                raise ValueError(f"Incomplete D5 training sequence: {sequence}")
    return steps


def run_worker(args):
    digest = sha256_file(args.source_plan)
    if digest != args.source_plan_sha256:
        raise ValueError("Source plan changed before D5 worker launch")
    plan = source_plan(args.source_plan)
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu.isdecimal() or idle_gpus((gpu,)) != (gpu,):
        raise RuntimeError(f"Assigned physical GPU is busy or unavailable: {gpu}")

    import torch
    from event_state.evaluation.sequence_memory import MemoryBackend
    from event_state.evaluation.sequence_memory_teacher import MemoryTeacher
    from event_state.models.selective_memory import MemoryController, SUPERVISION
    from event_state.training.checkpoint import atomic_torch_save

    print(f"{LABEL} | loading frozen T32 and RGB teacher", flush=True)
    backend = MemoryBackend(plan["models"][CONDITION], plan["project_root"],
                            data_root=plan["data_root"], device="cuda")
    try:
        inputs = training_inputs(backend.prepared_root, args.max_frames_per_sequence)
        frames = args.epochs * sum(row["frames"] for row in inputs.values())
        progress = InputProgress(dict(id=LABEL, warmup_frames_before_start=0, frames=frames),
                                 args.worker_status, episode_phase="train3 controller")
        teacher = MemoryTeacher(backend, source=args.teacher_source)
        torch.manual_seed(args.seed)
        controller = MemoryController(dim=DIM).to(backend.device)
        log = args.output / "train.jsonl"
        with log.open("x", encoding="utf-8") as stream:
            steps = train(backend, teacher, controller, inputs, args, progress, stream)
        progress.report("verifying sources and saving controller", force=True)
        teacher.verify()
        if (progress.completed != frames or sha256_file(args.source_plan) != digest
                or training_inputs(backend.prepared_root, args.max_frames_per_sequence) != inputs):
            raise ValueError("Incomplete D5 run or changed training sources")
        weights = {key: value.cpu() for key, value in controller.state_dict().items()}
        if not all(torch.isfinite(value).all() for value in weights.values()):
            raise ValueError("Non-finite controller weights")
        metadata = dict(format_version=1, dim=DIM, backbone_sha256=backend.identity["backbone_sha256"],
                        source_plan_sha256=digest, training_sequences=TRAIN, teacher_source=args.teacher_source,
                        seed=args.seed, steps=steps, max_frames_per_sequence=args.max_frames_per_sequence,
                        supervision=SUPERVISION)
        checkpoint = atomic_torch_save(dict(metadata, controller=weights), args.output / "controller.pt")
        save(args.worker_result, dict(metadata, inputs=inputs, frames=frames, teacher=teacher.identity,
             controller_sha256=sha256_file(checkpoint), train_log_sha256=sha256_file(log)))
        progress.report("completed", force=True)
    finally:
        backend.close()


def options(args):
    command = ["--source-plan", str(args.source_plan), "--output", str(args.output),
               "--gpus", ",".join(args.gpus), "--teacher-source", args.teacher_source,
               "--seed", str(args.seed), "--epochs", str(args.epochs), "--lr", str(args.lr),
               "--tbptt", str(args.tbptt)]
    if args.max_frames_per_sequence is not None:
        command.extend(["--max-frames-per-sequence", str(args.max_frames_per_sequence)])
    return command


def execute(args):
    digest = sha256_file(args.source_plan)
    plan = source_plan(args.source_plan)
    validate_sources(plan)
    assets = source_assets(plan, (CONDITION,))
    for source in (args.source_plan.parent, Path(plan["source_summary"]).resolve().parent,
                   Path(plan["data_root"]).resolve()):
        if args.output.is_relative_to(source) or source.is_relative_to(args.output):
            raise ValueError("Use a separate output directory from the review, Semantic study and data")
    args.output.mkdir(parents=True, exist_ok=False)
    identity = dict(study=STUDY, condition=CONDITION, condition_label=CONDITION_LABEL, source_plan=str(args.source_plan),
                    source_plan_sha256=digest, backbone_sha256=plan["models"][CONDITION]["h"]["backbone_sha256"],
                    training_sequences=TRAIN, teacher_source=args.teacher_source,
                    max_frames_per_sequence=args.max_frames_per_sequence, seed=args.seed,
                    epochs=args.epochs, tbptt=args.tbptt, optimizer="AdamW", lr=args.lr,
                    weight_decay=WEIGHT_DECAY, max_grad_norm=MAX_GRAD_NORM)
    save(args.output / "plan.json", dict(identity, source_assets=assets))

    def command(job, status, result):
        return [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", *options(args),
                "--source-plan-sha256", digest, "--worker-status", str(status), "--worker-result", str(result)]

    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "1"
    print(f"{LABEL} | train3 | 1 GPU | seed={args.seed}", flush=True)
    jobs = [dict(name="D5", label=LABEL, kind=STUDY, remaining_cache_bytes=0)]
    result = run_parallel(jobs, args.gpus, scratch=args.output, state_dir=args.output / "logs",
                          worker_command=command, idle_devices=idle_placement_gpus)["D5"]
    validate_sources(plan)
    lengths = [result["inputs"][seq]["frames"] for seq in TRAIN]
    teacher = result["teacher"]["sequences"]
    shared_keys = ("backbone_sha256", "source_plan_sha256", "seed", "training_sequences",
                   "teacher_source", "max_frames_per_sequence")
    if (any(result[key] != identity[key] for key in shared_keys)
            or result["format_version"] != 1 or result["dim"] != DIM
            or list(result["inputs"]) != TRAIN or set(teacher) != set(TRAIN)
            or any(teacher[seq]["split"] != "train"
                   or teacher[seq]["reads"] != args.epochs * result["inputs"][seq]["frames"]
                   or teacher[seq]["prepared_metadata_sha256"] != result["inputs"][seq]["metadata_sha256"]
                   for seq in TRAIN)
            or min(lengths) < 2 or result["frames"] != args.epochs * sum(lengths)
            or (args.max_frames_per_sequence and max(lengths) > args.max_frames_per_sequence)
            or result["steps"] != args.epochs * sum(math.ceil((n - 1) / args.tbptt) for n in lengths)
            or sha256_file(args.output / "controller.pt") != result["controller_sha256"]
            or sha256_file(args.output / "train.jsonl") != result["train_log_sha256"]
            or sha256_file(args.source_plan) != digest or source_assets(plan, (CONDITION,)) != assets):
        raise ValueError("Inconsistent D5 training result or changed source assets")
    save(args.output / "summary.json", {**identity, **result})
    (args.output / "_SUCCESS").write_text("D5 controller and training inputs verified.\n")
    print(f"Completed: {args.output / 'controller.pt'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true", help="Show defaults without opening checkpoints or data")
    modes.add_argument("--follow", action="store_true", help="Launch and follow a persistent log")
    modes.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--source-plan", type=Path, default=ROOT / "outputs/sequence_retention_review_20261209/plan.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpus", type=parse_gpus, default=parse_gpus("0,1,2"))
    parser.add_argument("--teacher-source", choices=TEACHER_SOURCES, default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--tbptt", type=int, default=16, help="Supervised windows per backward pass")
    parser.add_argument("--max-frames-per-sequence", type=int, help="Smoke test using each train sequence prefix")
    parser.add_argument("--source-plan-sha256", help=argparse.SUPPRESS)
    parser.add_argument("--worker-status", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not (0 <= args.seed < 2**32 and args.epochs >= 1 and args.tbptt >= 1 and 0 < args.lr < math.inf):
        parser.error("Require an unsigned 32-bit seed, positive epochs, TBPTT length and finite learning rate")
    if args.max_frames_per_sequence is not None and args.max_frames_per_sequence < 2:
        parser.error("Need at least two frames per sequence for a supervised gate decision")
    suffix = "_smoke" if args.max_frames_per_sequence else ""
    args.output = (args.output or ROOT / f"outputs/sequence_memory_train_20261213{suffix}").expanduser().resolve()
    args.source_plan = args.source_plan.expanduser().resolve()
    if args.plan:
        print(f"{LABEL} | train3 | 1 GPU | seed={args.seed}\n{', '.join(TRAIN)}")
        print(f"epochs={args.epochs} tbptt={args.tbptt} lr={args.lr} teacher={args.teacher_source} "
              f"max_frames_per_sequence={args.max_frames_per_sequence}")
        print(f"Source plan: {args.source_plan}\nOutput: {args.output}")
    elif args.follow:
        return launch_and_follow([sys.executable, "-u", "-m", "tools.train_sequence_memory", *options(args)],
                                 args.output.with_name(args.output.name + ".log"))
    elif args.worker:
        run_worker(args)
    else:
        _run([sys.executable, "-m", "pytest", "-q", "tests/test_selective_memory_server.py",
              "tests/test_sequence_memory_teacher_server.py", "tests/test_train_sequence_memory_server.py"],
             env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        execute(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
