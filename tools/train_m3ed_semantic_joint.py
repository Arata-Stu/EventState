#!/usr/bin/env python3
"""Matched M3ED Semantic task adaptation; run on the learning server."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import hashlib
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
    from tools.semantic_joint_protocol import WORKER_CONDITIONS

    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--plan", type=Path, required=True)
    value.add_argument("--condition", choices=WORKER_CONDITIONS, required=True)
    value.add_argument("--stage", choices=("smoke", "full"), required=True)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--worker-status", type=Path)
    value.add_argument("--worker-result", type=Path)
    value.add_argument("--device", default="cuda:0")
    return value


def main():
    args = parser().parse_args()
    # Set before CUDA's first GEMM; do not silently change input consumption on
    # numerical failure or replace the requested precision with another one.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from event_state.dense.protocol import sha256_file
    from event_state.segmentation.joint_training import (
        JointSchedule, assert_finite_gradients, branch_backward, build_training_data,
        canonical_hash, configure_joint_training_mode, detach_state, gradient_norms, load_initialization,
        sample_identity, supervision, trainable_groups, weighted_label_support,
    )
    from event_state.training.checkpoint import atomic_torch_save
    from event_state.training.factory import seed_everything
    from tools.semantic_joint_protocol import (
        CLASS_NAMES, arm_class_weights, arm_policy, read, save, validate_plan, verify_plan_files,
    )

    plan = read(args.plan)
    validate_plan(plan)
    verify_plan_files(plan)
    plan_hash = sha256_file(args.plan)
    settings = plan["training"]
    steps = settings["smoke_steps"] if args.stage == "smoke" else settings["steps"]
    output = args.output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Preserve existing attempt; use a fresh output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if settings["precision"] == "bf16":
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("bf16 plan requires CUDA; create an explicit fp32 plan for CPU")
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("Requested bf16 is unsupported; no automatic precision fallback")
    seed_everything(settings["seed"])
    # CUDA bilinear interpolation backward is not bitwise deterministic.
    # Preserve exact input/label schedules and the same kernel policy in both
    # arms, while allowing this required head operation to execute on CUDA.
    torch.use_deterministic_algorithms(True, warn_only=True)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    started = time.monotonic()
    training_started = None
    arm = plan["arms"][args.condition]
    policy = arm_policy(plan, args.condition)
    weights = arm_class_weights(plan, args.condition)
    class_weights = None if weights is None else list(weights)
    loss_name = arm.get("loss_name", "ce")
    loss_normalization = arm.get("normalization", "valid_pixels_R1S1")
    schedule_digest = hashlib.sha256()
    label_digest = hashlib.sha256()
    input_digest = hashlib.sha256()
    successful = attempts = frames_seen = 0
    state = None
    stream_sequence, stream_next_index = None, None
    model = head = optimizer = None
    records = []
    data_identity = {}
    source_config = head_config = None
    mode_identity = None
    failure = None

    def status(message, **extra):
        elapsed = time.monotonic() - started
        training_elapsed = (time.monotonic() - training_started
                            if training_started is not None else None)
        remaining = (training_elapsed / successful * (steps - successful)
                     if successful and training_elapsed is not None else None)
        eta = ((datetime.now(ZoneInfo("Asia/Tokyo")) + timedelta(seconds=remaining))
               .strftime("%m/%d %H:%M JST")) if remaining is not None else None
        payload = dict(condition=args.condition, condition_id=arm["condition_id"],
                       label=arm["label"], phase=args.stage, state=message,
                       successful_updates=successful, total_updates=steps,
                       optimizer_attempts=attempts, input_frames_seen=frames_seen,
                       remaining_cache_bytes=0,
                       elapsed_seconds=elapsed, remaining_seconds=remaining,
                       training_elapsed_seconds=training_elapsed,
                       eta_scope="optimizer training loop only; initial verification excluded",
                       estimated_finish_jst=eta, **extra)
        if args.worker_status:
            save(args.worker_status, payload)
        return payload

    def summary():
        return dict(study=plan["study"], version=1, phase=args.stage,
                    condition=args.condition, condition_id=arm["condition_id"], label=arm["label"],
                    policy=policy, class_weights=class_weights, loss_name=loss_name,
                    loss_normalization=loss_normalization, semantic_classes=list(CLASS_NAMES),
                    source_condition=plan["source"]["condition"], plan_sha256=plan_hash,
                    initial_checkpoint_sha256=plan["source"]["backbone_sha256"],
                    initial_head_sha256=plan["source"]["head_sha256"],
                    successful_updates=successful, optimizer_attempts=attempts,
                    input_frames_seen=frames_seen, expected_input_frames=steps * 64,
                    schedule_sha256=schedule_digest.hexdigest(),
                    label_support_sha256=label_digest.hexdigest(),
                    input_tensors_sha256=input_digest.hexdigest(),
                    optimizer_skips=0, dropped_updates=0, retry_updates=0,
                    seed=settings["seed"], sequence_length=32,
                    random_batch_size=1, stream_batch_size=1, frames_per_update=64,
                    training_settings=settings,
                    train_sequences=plan["split"]["train"],
                    held_out_sequences=plan["split"]["validation"],
                    validation_used_for_training=False, checkpoint_selection="fixed_final_update",
                    objective="Semantic weighted CE sum / total target class-weight in R1+S1 update",
                    rgb_distillation_weight=0, masks=False, augmentations=False,
                    normalization="source Stage1 GEP statistics; explicit native rows 4:356 crop",
                    feature_rounding="none in joint training", head_training_precision=settings["precision"],
                    module_mode="eval_except_zero_dropout_lstm_train_with_gradients",
                    module_mode_identity=mode_identity,
                    updated_parameter_groups=["encoder", "temporal", "head"],
                    frozen_parameter_groups=["h_projector", "z_projector"],
                    gradient_scaler=False, nonfinite_policy="abort_before_next_schedule_item",
                    deterministic_algorithms=True, deterministic_warn_only=True,
                    cuda_bitwise_determinism_guaranteed=False,
                    nondeterminism_note="CUDA bilinear head backward can be nondeterministic; input/label schedules are exact",
                    stream_state_policy=("carry within sequence, detach at clip boundary"
                                         if policy == "keep" else "None at every input window"),
                    random_state_policy=("None at clip start, BPTT within clip"
                                         if policy == "keep" else "None at every input window"),
                    train_data_identity=data_identity,
                    first_update_gradient_norms=records[0]["gradient_norms"] if records else None,
                    first_update_parameter_delta_norms=records[0].get("parameter_delta_norms") if records else None,
                    elapsed_seconds=time.monotonic() - started,
                    last_ce_loss=records[-1]["ce_loss"] if records else None,
                    success=successful == steps and failure is None, failure=failure)

    def checkpoint(path, *, summary_payload=None):
        if model is None or optimizer is None:
            return
        atomic_torch_save(dict(
            model=detach_state(model.state_dict(), cpu=True),
            head=detach_state(head.state_dict(), cpu=True),
            config=source_config, head_config=head_config,
            condition={"policy": policy, "arm": args.condition,
                       "id": arm["condition_id"], "label": arm["label"]},
            stage=args.stage, plan_sha256=plan_hash,
            source_checkpoint_sha256=plan["source"]["backbone_sha256"],
            source_head_sha256=plan["source"]["head_sha256"],
            training=summary() if summary_payload is None else summary_payload,
            optimizer=detach_state(optimizer.state_dict(), cpu=True),
            state_bank=detach_state(state, cpu=True),
            stream_sequence=stream_sequence, stream_next_frame_index=stream_next_index,
            resumable=False, resume_note="Failed and completed attempts are preserved; rerun from shared initialization",
        ), path)

    try:
        status("validating training inputs and loading common initialization")
        model, head, source_config, head_config = load_initialization(plan, device=device)
        data, candidates, stream_groups, data_identity = build_training_data(plan, source_config)
        schedule = JointSchedule(candidates, stream_groups, seed=settings["seed"])
        # Actual cuDNN LSTM leaves require train mode for backward reserve;
        # zero dropout is checked and every other module remains in eval.
        mode_identity = configure_joint_training_mode(model, head)
        groups = trainable_groups(model, head, settings)
        optimizer = torch.optim.AdamW(groups, weight_decay=settings["weight_decay"])
        parameters = [p for group in groups for p in group["params"]]
        with (output / "train.jsonl").open("x", encoding="utf-8", buffering=1) as log:
            training_started = time.monotonic()
            for update in range(1, steps + 1):
                item = schedule.next()
                random_sample, stream_sample = data[item["random_index"]], data[item["stream_index"]]
                random_labels, n_random = supervision(random_sample)
                stream_labels, n_stream = supervision(stream_sample)
                valid_pixels = n_random + n_stream
                denominator = (weighted_label_support(random_labels, class_weights)
                               + weighted_label_support(stream_labels, class_weights))
                if n_random <= 0 or denominator <= 0:
                    raise ValueError("Selected Random clip has no valid pixels; abort without an input skip")
                identities = {"random": sample_identity(random_sample, random_labels),
                              "stream": sample_identity(stream_sample, stream_labels)}
                clock = {key: {k: v for k, v in value.items() if k not in ("events_sha256", "targets_sha256")}
                         for key, value in identities.items()}
                descriptor = {"update": update, "schedule": item, "clips": clock}
                stream_name = stream_sample["sequence_name"]
                first_index = int(stream_sample["frame_indices"][0])
                if item["stream_reset"]:
                    state = None
                elif stream_name != stream_sequence or first_index != stream_next_index:
                    raise ValueError("Stream inputs are not chronological and consecutive")
                # Hash before running an attempted optimizer update. On failure these
                # hashes explicitly include the failed attempt, never a success mark.
                schedule_digest.update((canonical_hash(descriptor) + "\n").encode())
                label_digest.update((canonical_hash({k: {"targets": v["targets_sha256"],
                                                            "pixels": v["valid_pixels"]}
                                                     for k, v in identities.items()}) + "\n").encode())
                input_digest.update((canonical_hash({k: v["events_sha256"] for k, v in identities.items()}) + "\n").encode())
                attempts += 1
                frames_seen += sum(len(s["timestamps"]) for s in (random_sample, stream_sample))
                optimizer.zero_grad(set_to_none=True)
                before = ({group["name"]: [p.detach().clone() for p in group["params"]]
                           for group in groups} if update == 1 else None)
                random_diagnostics, stream_diagnostics = {}, {}
                random_loss, _ = branch_backward(model, head, random_sample, random_labels,
                    policy=policy, state=None, denominator=denominator,
                    device=device, precision=settings["precision"],
                    class_weights=class_weights, diagnostics=random_diagnostics)
                stream_loss, next_state = branch_backward(model, head, stream_sample, stream_labels,
                    policy=policy, state=state, denominator=denominator,
                    device=device, precision=settings["precision"],
                    class_weights=class_weights, diagnostics=stream_diagnostics)
                if random_diagnostics["weight_sum"] + stream_diagnostics["weight_sum"] != denominator:
                    raise RuntimeError("Both CE branches must use the same complete R1+S1 weight denominator")
                assert_finite_gradients(groups)
                norms = gradient_norms(groups)
                if not all(value > 0 for value in norms.values()):
                    raise RuntimeError("CE must produce a nonzero encoder, temporal and head gradient")
                total_norm = torch.nn.utils.clip_grad_norm_(parameters, settings["gradient_clip"],
                                                           error_if_nonfinite=True)
                optimizer.step()
                if not all(bool(torch.isfinite(p).all()) for p in parameters):
                    raise FloatingPointError("Non-finite parameters after optimizer step")
                state = detach_state(next_state) if policy == "keep" else None
                stream_sequence = stream_name
                stream_next_index = int(stream_sample["frame_indices"][-1]) + 1
                successful += 1
                record = dict(update=successful, optimizer_attempt=attempts,
                    ce_loss=random_loss + stream_loss, random_ce=random_loss, stream_ce=stream_loss,
                    valid_pixels=valid_pixels, random_valid_pixels=n_random, stream_valid_pixels=n_stream,
                    loss_denominator=denominator, loss_normalization=loss_normalization,
                    loss_name=loss_name, class_weights=class_weights,
                    random_weight_sum=random_diagnostics["weight_sum"],
                    stream_weight_sum=stream_diagnostics["weight_sum"],
                    class_diagnostics={key: [a + b for a, b in zip(random_diagnostics[key], stream_diagnostics[key])]
                        for key in ("class_valid_pixels", "class_ce_sum_unweighted", "class_ce_sum_weighted")},
                    input_frames_seen=frames_seen, gradient_norms=norms,
                    total_gradient_norm_before_clip=float(total_norm),
                    schedule=descriptor, schedule_sha256=schedule_digest.hexdigest(),
                    label_support_sha256=label_digest.hexdigest(),
                    input_tensors_sha256=input_digest.hexdigest())
                if before is not None:
                    deltas = {}
                    for group in groups:
                        values = [(p.detach() - old).float().norm().square()
                                  for p, old in zip(group["params"], before[group["name"]])]
                        deltas[group["name"]] = float(torch.stack(values).sum().sqrt())
                    if not all(value > 0 for value in deltas.values()):
                        raise RuntimeError("Encoder, temporal and head must all actually update")
                    record["parameter_delta_norms"] = deltas
                    del before
                records.append(record)
                progress = status("training", ce_loss=record["ce_loss"])
                record["elapsed_seconds"] = progress["elapsed_seconds"]
                log.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                if successful == 1 or successful % 10 == 0 or successful == steps:
                    eta_text = (f"remaining {progress['remaining_seconds']/3600:.2f} h; "
                                f"ETA {progress['estimated_finish_jst']}")
                    print(f"[{arm['condition_id']}] {arm['label']} | {args.stage} "
                          f"update {successful}/{steps} CE={record['ce_loss']:.6f} "
                          f"| {eta_text} (one GPU; training only)", flush=True)
                if successful % 100 == 0:
                    checkpoint(output / "latest.pt")
        if attempts != steps or frames_seen != steps * 64:
            raise RuntimeError("Successful-update/input budget did not match the shared plan")
        if sha256_file(args.plan) != plan_hash:
            raise ValueError("Shared plan changed during training; refusing success publication")
        verify_plan_files(plan)
        # Freeze once: the checkpoint receipt and standalone receipt must agree
        # byte-for-value, including the otherwise changing elapsed time.
        final_summary = summary()
        checkpoint(output / "checkpoint.pt", summary_payload=final_summary)
        save(output / "training_summary.json", final_summary)
        files = {name: sha256_file(output / name)
                 for name in ("checkpoint.pt", "training_summary.json", "train.jsonl")}
        save(output / "manifest.json", dict(study=plan["study"], version=1,
             phase=args.stage, condition=args.condition, plan_sha256=plan_hash, files=files))
        (output / "_SUCCESS").write_text("\n")
        status("completed")
        if args.worker_result:
            save(args.worker_result, dict(output=str(output), checkpoint=str(output / "checkpoint.pt"),
                 manifest=str(output / "manifest.json"), summary=str(output / "training_summary.json")))
    except BaseException as error:
        failure = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
        save(output / "_FAILED.json", summary())
        try:
            checkpoint(output / "failed_attempt.pt")
        except BaseException as save_error:
            save(output / "checkpoint_save_failure.json", {"message": str(save_error)})
        status("failed", error=str(error))
        raise


if __name__ == "__main__":
    main()
