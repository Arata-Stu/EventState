#!/usr/bin/env python3
"""Measure real Stage 1 forward/backward/AdamW memory; never save model weights."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import sys
import time
import traceback
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--plan", required=True, type=Path)
    value.add_argument("--profile", required=True,
                       choices=("joined", "separate", "checkpoint_separate"))
    value.add_argument("--sequence-length", required=True, type=int)
    value.add_argument("--output", required=True, type=Path)
    value.add_argument("--worker-status", type=Path)
    value.add_argument("--worker-result", type=Path)
    value.add_argument("--device", default="cuda:0")
    return value


class ProbeLogger:
    def text(self, name, value, step=0):
        print(f"[{name}] {value}", flush=True)


def main():
    args = parser().parse_args()
    import torch
    from omegaconf import OmegaConf
    from event_state.dense.protocol import sha256_file
    from event_state.training import EventStateTrainer, build_runtime, load_checkpoint
    from event_state.training.data import CyclingDataIterator
    from event_state.training.sequence_memory import vit_activation_checkpoint
    from event_state.training.sequence_memory_probe import (
        ObservedIterator, TemporalObserver, assert_actual_update, assert_finite_forward_metrics, finite_metrics,
        full_gradient_config, is_cuda_oom, optimizer_state_evidence, runtime_config,
    )
    from tools.sequence_memory_protocol import read, save, stream_layout, validate_plan, verify_plan_files

    started = time.monotonic()
    output = args.output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Preserve existing probe attempt: {output}")
    output.mkdir(parents=True, exist_ok=True)
    plan = read(args.plan)
    validate_plan(plan)
    verify_plan_files(plan)
    plan_hash = sha256_file(args.plan)
    measurement = plan["measurement"]
    if args.profile not in plan["profiles"] or args.sequence_length < 1:
        raise ValueError("Unknown profile or invalid sequence length")
    device = torch.device(args.device)
    runtime = trainer = observer = None
    random_iterator = stream_iterator = None
    allocated_peak = reserved_peak = started_attempts = 0
    measurement_started = None
    result = dict(study="sequence_memory_probe", version=1, status="error",
                  profile=args.profile, label=plan["profiles"][args.profile]["label"],
                  sequence_length=args.sequence_length, frames_per_update=2 * args.sequence_length,
                  plan_sha256=plan_hash, source_checkpoint_sha256=plan["source"]["checkpoint_sha256"],
                  source_condition=plan["source"]["condition"], source_global_step=plan["source"]["global_step"],
                  successful_updates=0, optimizer_attempts=0, optimizer_skips=0,
                  input_frames_seen=0, peak_allocated_bytes=0, peak_reserved_bytes=0,
                  device_total_bytes=None, device_free_before_bytes=None,
                  gpu_name=None, physical_gpu_env=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  precision="fp16", online_teacher=False, teacher_source="native cached RGB DINO features",
                  model_weights_saved=False, seed=measurement["seed"], steps=[])
    raw_exception = None

    def status(message):
        if args.worker_status:
            elapsed = time.monotonic() - measurement_started if measurement_started is not None else None
            successful = result["successful_updates"]
            remaining = (elapsed / successful * max(0, measurement["successful_steps"] - successful)
                         if elapsed is not None and successful else None)
            eta = ((datetime.now(ZoneInfo("Asia/Tokyo")) + timedelta(seconds=remaining))
                   .strftime("%m/%d %H:%M JST")) if remaining is not None else None
            save(args.worker_status, dict(state=message, phase=message, remaining_cache_bytes=0,
                 profile=args.profile, sequence_length=args.sequence_length,
                 successful_updates=result["successful_updates"],
                 total_updates=measurement["successful_steps"],
                 optimizer_attempts=result["optimizer_attempts"],
                 elapsed_seconds=time.monotonic() - started,
                 remaining_seconds=remaining, estimated_finish_jst=eta,
                 eta_scope="current T/profile only; average per successful update including AMP skips; initial validation excluded"))

    def refresh_memory():
        nonlocal allocated_peak, reserved_peak
        if device.type == "cuda" and torch.cuda.is_initialized():
            allocated_peak = max(allocated_peak, torch.cuda.max_memory_allocated(device))
            reserved_peak = max(reserved_peak, torch.cuda.max_memory_reserved(device))
        result["peak_allocated_bytes"], result["peak_reserved_bytes"] = allocated_peak, reserved_peak

    try:
        status("validating real training inputs")
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Real sequence memory measurement requires a CUDA GPU")
        torch.cuda.set_device(device)
        free, total = torch.cuda.mem_get_info(device)
        properties = torch.cuda.get_device_properties(device)
        result.update(device_total_bytes=int(total), device_free_before_bytes=int(free),
                      gpu_name=properties.name, gpu_uuid=str(getattr(properties, "uuid", "unavailable")),
                      torch_version=torch.__version__, cuda_version=torch.version.cuda,
                      cudnn_version=torch.backends.cudnn.version())
        torch.cuda.reset_peak_memory_stats(device)
        counts = {}
        for sequence in plan["split"]["train"]:
            metadata = read(Path(plan["paths"]["prepared_root"]) / sequence / "metadata.json")
            counts[sequence] = int(metadata["frame_count"]) - 1
        result["training_input_windows_by_sequence"] = counts
        layout = stream_layout(plan, args.sequence_length, counts)
        result["stream_layout"] = layout
        if not layout["supported"]:
            result["status"] = "unsupported_length"
            result["reason"] = layout["reason"]
        else:
            print(f"[stream-layout] T{args.sequence_length}: "
                  f"{layout['segments_per_sequence']} segments/sequence "
                  f"(source {layout['configured_segments_per_sequence']}); "
                  f"full clips: {layout['full_clips_by_sequence']}", flush=True)
            cfg = runtime_config(plan, args.profile, args.sequence_length, output, device, stream_layout=layout)
            result["runtime_config"] = OmegaConf.to_container(cfg, resolve=True)
            # Build native data/loss/fresh AdamW/scaler. Generic warm-start
            # validation has been disabled explicitly in this probe config.
            runtime = build_runtime(cfg)
            if runtime.teacher is not None:
                raise RuntimeError("Online teacher construction is forbidden in this cached-target probe")
            load_checkpoint(plan["source"]["checkpoint"], model=runtime.model,
                            device=device, restore_rng=False)
            cfg.training.sampling.batching = plan["profiles"][args.profile]["batching"]
            result["runtime_config"] = OmegaConf.to_container(cfg, resolve=True)
            result["input_loader_batching"] = "joined for every profile; identical native R/S schedule"
            result["execution_batching"] = cfg.training.sampling.batching
            if runtime.optimizer.state:
                raise RuntimeError("Probe optimizer must start without restored AdamW state")
            torch.cuda.synchronize(device)
            result["baseline_allocated_bytes"] = int(torch.cuda.memory_allocated(device))
            result["baseline_reserved_bytes"] = int(torch.cuda.memory_reserved(device))
            result["baseline_scope"] = "source restored; fresh optimizer with empty state; no training inputs on GPU"
            dtype_counts = {}
            for parameter in runtime.model.parameters():
                key = str(parameter.dtype)
                dtype_counts[key] = dtype_counts.get(key, 0) + parameter.numel()
            result["parameter_dtype_numel"] = dtype_counts
            result["gradient_horizon"] = full_gradient_config(runtime.model, cfg)
            trainer = EventStateTrainer(model=runtime.model, teacher=runtime.teacher,
                train_loader=runtime.dataloaders.train, stream_loader=runtime.dataloaders.stream,
                validation_loader=None, optimizer=runtime.optimizer, scheduler=runtime.scheduler,
                h_distillation_loss=runtime.h_distillation_loss,
                z_distillation_loss=runtime.z_distillation_loss, config=cfg,
                checkpoint_config=cfg, device=device, logger=ProbeLogger())
            if trainer.actual_precision != "fp16" or trainer.scaler is None:
                raise RuntimeError("Probe requires native CUDA FP16 AMP with a fresh GradScaler")
            random_iterator = ObservedIterator(CyclingDataIterator(runtime.dataloaders.train,
                                               seed=measurement["seed"]), "random")
            stream_iterator = ObservedIterator(CyclingDataIterator(runtime.dataloaders.stream,
                                               seed=measurement["seed"] + 10_000), "stream")
            observer = TemporalObserver(runtime.model)
            measurement_started = time.monotonic()
            with vit_activation_checkpoint(runtime.model,
                    enabled=plan["profiles"][args.profile]["checkpoint"]) as checkpoint_metadata:
                result["activation_checkpointing"] = checkpoint_metadata
                while (trainer.global_step < measurement["successful_steps"]
                       and trainer.optimizer_attempts < measurement["max_attempts"]):
                    status("forward/backward/AdamW memory measurement")
                    torch.cuda.synchronize(device)
                    step_start = time.monotonic()
                    old_global_step = trainer.global_step
                    old_observer = len(observer.records)
                    old_random, old_stream = len(random_iterator.records), len(stream_iterator.records)
                    started_attempts += 1
                    # Native trainer resets allocated/reserved peaks before
                    # every complete joined or sequential optimizer attempt.
                    metrics = trainer.train_optimizer_step(random_iterator, stream_iterator)
                    torch.cuda.synchronize(device)
                    refresh_memory()
                    assert_finite_forward_metrics(metrics)
                    elapsed = time.monotonic() - step_start
                    updated = trainer.global_step > old_global_step
                    result.update(successful_updates=trainer.global_step,
                        optimizer_attempts=started_attempts,
                        optimizer_skips=trainer.optimizer_attempts - trainer.global_step,
                        input_frames_seen=trainer.input_frames_seen)
                    step = dict(attempt=trainer.optimizer_attempts, successful_update=updated,
                        successful_updates=trainer.global_step, wall_seconds=elapsed,
                        frames_per_update=int(metrics["frames_per_update"]),
                        windows_per_second=float(metrics["frames_per_update"]) / elapsed,
                        peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
                        peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)),
                        metrics=finite_metrics(metrics),
                        temporal_calls=observer.records[old_observer:],
                        inputs=random_iterator.records[old_random:] + stream_iterator.records[old_stream:])
                    result["steps"].append(step)
                    status("completed optimizer attempt")
                    if updated and any(not math_is_positive(metrics.get("grad_norm/" + name))
                                       for name in ("event_encoder", "temporal")):
                        raise RuntimeError("A successful probe step must have finite nonzero encoder and LSTM gradients")
                    print(f"[{args.profile}] {result['label']} | T{args.sequence_length} "
                          f"updates {trainer.global_step}/{measurement['successful_steps']} "
                          f"attempt {trainer.optimizer_attempts}/{measurement['max_attempts']} "
                          f"peak allocated={allocated_peak/2**30:.2f} GiB "
                          f"reserved={reserved_peak/2**30:.2f} GiB "
                          f"{elapsed:.2f} s/attempt", flush=True)
            evidence = optimizer_state_evidence(runtime.optimizer, runtime.model)
            result["optimizer_state_evidence"] = evidence
            assert_actual_update(evidence, trainer.global_step)
            if trainer.global_step != measurement["successful_steps"]:
                raise RuntimeError("AMP skip budget exhausted before the requested successful optimizer updates")
            carry = [call for call in observer.records if call["supplied_state"]]
            result["state_carry_evidence"] = dict(
                calls_with_supplied_state=len(carry),
                supplied_state_all_detached=all(call["state_all_detached"] for call in carry),
                calls_with_nonzero_supplied_hidden=sum(any(x > 0 for x in call["hidden_lane_norms"])
                                                      for call in carry),
                temporal_calls=observer.records)
            if (measurement["successful_steps"] >= 2
                    and (not carry or not result["state_carry_evidence"]["calls_with_nonzero_supplied_hidden"])):
                raise RuntimeError("No nonzero native recurrent state carry was observed across probe clips")
            if not result["state_carry_evidence"]["supplied_state_all_detached"]:
                raise RuntimeError("Native recurrent state was not detached at the clip boundary")
            result["status"] = "ok"
    except BaseException as error:
        raw_exception = error
        result["status"] = "oom" if is_cuda_oom(error) else "error"
        result["exception"] = dict(type=type(error).__name__, message=str(error))
        (output / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        refresh_memory()
        if observer is not None:
            observer.close()
        if trainer is not None:
            result.update(successful_updates=trainer.global_step,
                          optimizer_attempts=started_attempts,
                          optimizer_skips=trainer.optimizer_attempts - trainer.global_step,
                          input_frames_seen=trainer.input_frames_seen)
            result["completed_optimizer_attempts"] = trainer.optimizer_attempts
            result["incomplete_optimizer_attempts"] = started_attempts - trainer.optimizer_attempts
        if random_iterator is not None and stream_iterator is not None:
            inputs = random_iterator.records + stream_iterator.records
            result["observed_inputs"] = inputs
            result["observed_input_frames_loaded"] = sum(record["events_shape"][0] * record["events_shape"][1]
                                                        for record in inputs)
        # An OOM is a valid measurement only while its source identities still
        # match. Do not publish stale data/implementation trials as successes.
        if result["status"] != "error":
            try:
                verify_plan_files(plan)
                if sha256_file(args.plan) != plan_hash:
                    raise ValueError("Memory-probe plan changed during measurement")
            except BaseException as source_error:
                raw_exception = source_error
                result["status"] = "error"
                result["source_verification_error"] = str(source_error)
                with (output / "traceback.txt").open("a", encoding="utf-8") as trace:
                    trace.write("\nPost-measurement source verification:\n" + traceback.format_exc())
        result["wall_seconds"] = time.monotonic() - started
        save(output / "result.json", result)
        files = {"result.json": sha256_file(output / "result.json")}
        if (output / "traceback.txt").is_file():
            files["traceback.txt"] = sha256_file(output / "traceback.txt")
        save(output / "manifest.json", dict(study="sequence_memory_probe", version=1,
             plan_sha256=plan_hash, profile=args.profile, sequence_length=args.sequence_length, files=files))
        if result["status"] != "error":
            (output / "_SUCCESS").write_text("measurement recorded\n")
        status(result["status"])
        if args.worker_result:
            save(args.worker_result, dict(output=str(output), result=str(output / "result.json"),
                 manifest=str(output / "manifest.json"), status=result["status"]))
    if result["status"] == "error":
        raise RuntimeError(f"Sequence-memory probe failed; see {output / 'traceback.txt'}") from raw_exception


def math_is_positive(value):
    import math
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0


if __name__ == "__main__":
    main()
