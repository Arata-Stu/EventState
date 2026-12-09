#!/usr/bin/env python3
"""Matched Stage 1 long-sequence training worker; server CUDA execution only."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--condition", required=True)
    p.add_argument("--phase", required=True, choices=("smoke", "full"))
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--worker-status", type=Path)
    p.add_argument("--worker-result", type=Path)
    p.add_argument("--device", default="cuda:0")
    return p


class Logger:
    def text(self, name, value, step=0):
        print(f"[{name}] {value}", flush=True)


def main():
    a = parser().parse_args()
    import torch
    from omegaconf import OmegaConf
    from event_state.training import build_runtime, load_checkpoint
    from event_state.training.data import CyclingDataIterator
    from event_state.training.long_sequence import (
        InputRecorder, LongSequenceTrainer, RecordingIterator, assert_exact_step,
        assert_updated_components, configure_temporal_detach, fixed_scaler, model_state_hashes, runtime_config,
    )
    from event_state.training.sequence_memory import vit_activation_checkpoint
    from event_state.training.sequence_memory_probe import (
        TemporalObserver, assert_actual_update, finite_metrics, optimizer_state_evidence,
    )
    from tools.long_sequence_protocol import STUDY, label, read, save, sha256_file, validate_plan, verify_plan_files

    started = time.monotonic()
    output = a.output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Existing long-training attempt is preserved: {output}")
    output.mkdir(parents=True, exist_ok=True)
    plan = read(a.plan)
    validate_plan(plan)
    verify_plan_files(plan)
    if a.condition not in plan["arms"]:
        raise ValueError("Unknown long-sequence condition")
    arm, training = plan["arms"][a.condition], plan["training"]
    total = training["smoke_steps" if a.phase == "smoke" else "steps"]
    plan_hash = sha256_file(a.plan)
    device = torch.device(a.device)
    trainer = observer = recorder = None
    runtime = None
    trace = metrics_stream = None
    measurement_started = None
    peak_allocated = peak_reserved = 0
    state_calls = state_nonzero_calls = 0
    state_all_detached = True
    summary = dict(study=STUDY, version=1, status="failed", condition=a.condition, label=label(a.condition),
        phase=a.phase, plan_sha256=plan_hash, source_checkpoint_sha256=plan["source"]["checkpoint_sha256"],
        source_global_step=plan["source"]["global_step"], sequence_length=arm["sequence_length"],
        gradient_accumulation=arm["gradient_accumulation"], detach_state_every=arm["detach_state_every"],
        frames_per_update=training["frames_per_update"], planned_updates=total,
        planned_frames=total * training["frames_per_update"], successful_updates=0, optimizer_attempts=0,
        optimizer_skips=0, input_frames_seen=0, seed=training["seed"], precision="fp16",
        encoder_execution="whole clip; detach only in temporal module", batching="separate",
        activation_checkpointing=True, physical_gpu_env=os.environ.get("CUDA_VISIBLE_DEVICES"))

    def refresh():
        nonlocal peak_allocated, peak_reserved
        if device.type == "cuda" and torch.cuda.is_initialized():
            peak_allocated = max(peak_allocated, torch.cuda.max_memory_allocated(device))
            peak_reserved = max(peak_reserved, torch.cuda.max_memory_reserved(device))
        if trainer is not None:
            summary.update(successful_updates=trainer.global_step, optimizer_attempts=trainer.optimizer_attempts,
                optimizer_skips=trainer.optimizer_attempts-trainer.global_step, input_frames_seen=trainer.input_frames_seen)
        summary.update(peak_allocated_bytes=int(peak_allocated), peak_reserved_bytes=int(peak_reserved),
                       wall_seconds=time.monotonic()-started)

    def status(phase):
        refresh()
        updates = summary["successful_updates"]
        elapsed = time.monotonic()-measurement_started if measurement_started is not None else None
        remaining = elapsed/updates*max(0,total-updates) if elapsed is not None and updates else None
        eta = ((datetime.now(timezone(timedelta(hours=9)))+timedelta(seconds=remaining)).strftime("%m/%d %H:%M JST")
               if remaining is not None else None)
        if a.worker_status:
            save(a.worker_status, dict(phase=phase, remaining_cache_bytes=0, condition=a.condition,
                label=summary["label"], training_phase=a.phase, step=updates, total_steps=total,
                remaining_seconds=remaining, estimated_finish_jst=eta, elapsed_seconds=summary["wall_seconds"],
                eta_scope="current training arm/phase only; measured updates; initial data/model validation excluded"))
        return remaining, eta

    try:
        status("validating real training inputs")
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Run long Stage 1 training on the learning server CUDA GPUs")
        torch.cuda.set_device(device)
        free, capacity = torch.cuda.mem_get_info(device)
        properties = torch.cuda.get_device_properties(device)
        summary.update(gpu_name=properties.name, gpu_uuid=str(getattr(properties,"uuid","unavailable")),
            device_total_bytes=int(capacity), device_free_before_bytes=int(free),
            torch_version=torch.__version__, cuda_version=torch.version.cuda, cudnn_version=torch.backends.cudnn.version())
        cfg, layout, _plain = runtime_config(plan, a.condition, a.phase, output, device)
        summary["stream_layout"] = layout
        runtime = build_runtime(cfg)
        if runtime.teacher is not None:
            raise RuntimeError("Long study requires cached frozen RGB teacher features")
        load_checkpoint(plan["source"]["checkpoint"], model=runtime.model, device=device, restore_rng=False)
        if runtime.optimizer.state:
            raise RuntimeError("Long study must initialize a fresh optimizer")
        summary["temporal_execution"] = configure_temporal_detach(runtime.model, arm["detach_state_every"])
        cfg.training.sampling.batching = "separate"
        plain = OmegaConf.to_container(cfg, resolve=True)
        save(output/"config.json", plain)
        summary["runtime_config"] = plain
        summary["initial_model_state"] = model_state_hashes(runtime.model)
        summary["initial_model_sha256"] = summary["initial_model_state"]["model"]
        trainer = LongSequenceTrainer(model=runtime.model, teacher=None, train_loader=runtime.dataloaders.train,
            stream_loader=runtime.dataloaders.stream, validation_loader=None, optimizer=runtime.optimizer,
            scheduler=runtime.scheduler, h_distillation_loss=runtime.h_distillation_loss,
            z_distillation_loss=runtime.z_distillation_loss, config=cfg, checkpoint_config=plain,
            device=device, logger=Logger())
        if trainer.actual_precision != "fp16":
            raise RuntimeError("Long study requires actual FP16 AMP")
        trainer.scaler = fixed_scaler(device, training)
        summary["scaler_configuration"] = dict(init_scale=training["scaler_init_scale"],
            growth_interval=training["scaler_growth_interval"], skip_policy="fail instead of changing inputs/update budget")
        trace = (output/"inputs.jsonl").open("w", encoding="utf-8")
        metrics_stream = (output/"train.jsonl").open("w", encoding="utf-8")
        recorder = InputRecorder(trace)
        random_iter = RecordingIterator(CyclingDataIterator(runtime.dataloaders.train, seed=training["seed"]), "random", recorder)
        stream_iter = RecordingIterator(CyclingDataIterator(runtime.dataloaders.stream, seed=training["seed"]+10000), "stream", recorder)
        observer = TemporalObserver(runtime.model)
        measurement_started = time.monotonic()
        with vit_activation_checkpoint(runtime.model, enabled=True) as checkpoint_metadata:
            summary["activation_checkpointing_metadata"] = checkpoint_metadata
            for update in range(1,total+1):
                recorder.attempt = update
                observer.records.clear()
                status("forward/backward/AdamW training")
                torch.cuda.synchronize(device)
                step_start = time.monotonic()
                metrics = trainer.train_optimizer_step(random_iter, stream_iter)
                torch.cuda.synchronize(device)
                refresh()
                # This validates the actual successful step and no-skip budget,
                # not merely a forward pass or allocated optimizer tensors.
                assert_exact_step(metrics, trainer, update, training["frames_per_update"])
                calls = observer.records
                carried = [call for call in calls if call["supplied_state"]]
                state_calls += len(carried)
                state_nonzero_calls += sum(any(x>0 for x in call["hidden_lane_norms"]) for call in carried)
                state_all_detached = state_all_detached and all(call["state_all_detached"] for call in carried)
                if not state_all_detached:
                    raise RuntimeError("State must detach between native training clips")
                remaining, eta = status("completed optimizer update")
                row = dict(update=update, wall_seconds=time.monotonic()-step_start,
                    metrics=finite_metrics(metrics), scaler_scale=float(trainer.scaler.get_scale()),
                    peak_allocated_bytes=int(peak_allocated), peak_reserved_bytes=int(peak_reserved),
                    observed_input_frames=recorder.frames, temporal_calls=len(calls), carried_calls=len(carried),
                    input_tensors_sha256=recorder.input_digest.hexdigest(), schedule_sha256=recorder.schedule_digest.hexdigest())
                metrics_stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
                metrics_stream.flush(); trace.flush()
                print(f"[{a.condition}] {summary['label']} | {a.phase} {update}/{total} "
                      f"loss={metrics['loss']:.6f} teacher cosine={metrics['h_projected_cosine']:.6f} "
                      f"peak={peak_allocated/2**30:.2f}/{peak_reserved/2**30:.2f} GiB "
                      f"残り約{remaining/3600:.2f}時間、終了見込み{eta}（今回の実測）", flush=True)
        if not state_nonzero_calls:
            raise RuntimeError("No nonzero detached recurrent carry was observed")
        summary["state_carry_evidence"] = dict(calls=state_calls, nonzero_calls=state_nonzero_calls, all_detached=state_all_detached)
        summary["optimizer_state_evidence"] = optimizer_state_evidence(runtime.optimizer, runtime.model)
        assert_actual_update(summary["optimizer_state_evidence"], trainer.global_step)
        summary["final_model_state"] = model_state_hashes(runtime.model)
        assert_updated_components(summary["initial_model_state"], summary["final_model_state"])
        if recorder.frames != trainer.input_frames_seen:
            raise RuntimeError("Recorded input frames differ from the native trainer budget")
        summary.update(recorder.summary())
        verify_plan_files(plan)
        if sha256_file(a.plan) != plan_hash:
            raise ValueError("Training plan changed during the worker")
        trainer._save(output/"checkpoint.pt", trainer._training_data_state(random_iter,stream_iter))
        summary.update(status="complete", checkpoint=str(output/"checkpoint.pt"), checkpoint_sha256=sha256_file(output/"checkpoint.pt"))
        refresh()
        save(output/"training_summary.json", summary)
        metrics_stream.close(); metrics_stream = None
        trace.close(); trace = None
        files = {name:sha256_file(output/name) for name in ("checkpoint.pt","training_summary.json","train.jsonl","inputs.jsonl","config.json")}
        save(output/"manifest.json", dict(study=STUDY,version=1,plan_sha256=plan_hash,phase=a.phase,condition=a.condition,files=files))
        (output/"_SUCCESS").write_text("Matched long-sequence Stage 1 training verified.\n")
        status("complete")
        if a.worker_result:
            save(a.worker_result,dict(artifact=str(output),phase=a.phase,condition=a.condition,status="complete"))
        print(f"Completed {a.phase} long-sequence training: {output}/checkpoint.pt",flush=True)
    except BaseException as error:
        summary["status"] = "failed"
        (output/"_SUCCESS").unlink(missing_ok=True)
        refresh()
        if recorder is not None:
            summary.update(recorder.summary())
        summary["exception"] = dict(type=type(error).__name__,message=str(error))
        save(output/"training_summary.json",summary)
        (output/"traceback.txt").write_text(traceback.format_exc(),encoding="utf-8")
        status("failed")
        raise RuntimeError(f"Long-sequence {a.phase} failed; see {output/'traceback.txt'}") from error
    finally:
        if observer is not None:
            observer.close()
        for stream in (metrics_stream,trace):
            if stream is not None:
                stream.close()


if __name__ == "__main__":
    main()
