#!/usr/bin/env python3
"""Fresh common-backbone E0/E1/E2 runs and an E1 single-GPU vs 3-GPU comparison.

Standard-library planner. No training without --execute. Existing output is never
overwritten. Baselines occupy one GPU each; DDP jobs use all three exclusively.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from event_state.dense.common_protocol import load_common
from event_state.dense.protocol import digest
from tools.placement_conditions import (
    PLACEMENTS, PLACEMENT_BLOCKS, SKIP_CONDITION, SKIP_CONTROLS, SKIP_PLACEMENT_SUITE, FINAL_SKIP_SUITE,
    RELATION_LOSS_SUITE, placement_label, relation_weights,
)
from tools.run_dense_pretrain import _hydra_object
from tools.stage1_progress import Stage1JobProgress


DEFAULT_PREFLIGHT_TESTS = (
    'tests/test_ddp_training.py', 'tests/test_stage1_common_stdlib.py',
    'tests/test_stream_sampling.py', 'tests/test_training_runtime.py',
    'tests/test_stage1_common_configs.py',
)


def plan(a, *, datasets=('dsec', 'm3ed'), check_inputs=True, allow_existing=False):
    """Build common jobs. Study wrappers can preview a subset before server preflight."""
    skip = getattr(a, 'b3_skip', False)
    skip_suite = getattr(a, 'skip_placement_suite', False)
    relation_suite = getattr(a, 'relation_loss_suite', False)
    suite = getattr(a, 'placement_suite', False)
    first_stage = getattr(a, 'lstm_from_stage', None)
    four_stage = getattr(a, 'four_stage_lstm', False) or first_stage is not None
    if relation_suite and (suite or skip or skip_suite or getattr(a, 'final_skip_suite', False)
                           or four_stage or a.phase == 'ddp'):
        raise ValueError('--relation-loss-suite requires single-GPU jobs and no other placement flags')
    if skip_suite and (suite or skip or four_stage or a.phase == 'ddp'):
        raise ValueError('--skip-placement-suite requires single-GPU jobs and no other placement flags')
    if skip and (suite or four_stage or a.phase == 'ddp'):
        raise ValueError('--b3-skip runs only the single-GPU block-3 skip condition; use it without other placement flags or --phase ddp')
    if suite and (four_stage or a.phase == 'ddp'):
        raise ValueError('--placement-suite runs six single-GPU placements; use it without other placement flags or --phase ddp')
    placements = tuple(PLACEMENTS) if suite else ()
    if skip:
        placements = (SKIP_CONDITION,)
    elif skip_suite:
        placements = FINAL_SKIP_SUITE if getattr(a, 'final_skip_suite', False) else SKIP_PLACEMENT_SUITE
    elif relation_suite:
        placements = RELATION_LOSS_SUITE
    gpus = a.gpus.split(',')
    valid_ids = all(x.isdigit() for x in gpus)
    distinct_ids = valid_ids and len({int(x) for x in gpus}) == len(gpus)
    if a.phase == 'baseline' or placements:
        if not 1 <= len(gpus) <= 3 or not distinct_ids:
            raise ValueError('Specify one to three distinct GPU IDs for baseline')
    elif len(gpus) != 3 or not distinct_ids:
        raise ValueError('Specify three distinct GPU IDs')
    if a.seed < 0 or a.num_workers < 0:
        raise ValueError('seed/workers must be nonnegative')
    if not allow_existing and a.output_root.exists():
        raise FileExistsError('Use a fresh output root; do not overwrite prior runs')
    if check_inputs and not a.teacher_checkpoint.is_file():
        raise FileNotFoundError(a.teacher_checkpoint)
    if placements:
        specs = [(condition, 1) for condition in placements]
    elif four_stage:
        specs = [('E1', world) for world in (1, 3)]
    else:
        specs = [(e, 1) for e in ('E0', 'E1', 'E2')] + [('E1', 3)]
    jobs = []
    for ds in datasets:
        protocol = load_common(ds)
        stats_file = a.statistics_dir / f'{ds}_common.json'
        stats = json.loads(stats_file.read_text()) if check_inputs else dict(
            protocol_sha256=digest(protocol), sequences=protocol['splits']['train'],
            normalize_mean=[0., 0., 0.], normalize_std=[1., 1., 1.])
        if stats.get('protocol_sha256') != digest(protocol) or stats.get('sequences') != protocol['splits']['train']:
            raise ValueError(f'{ds}: recompute normalization for the common train pool')
        if stats.get('event_window_us') is not None:
            raise ValueError('This baseline uses RGB-interval GEP, not a fixed event window')
        mean, std = stats['normalize_mean'], stats['normalize_std']
        if len(mean) != 3 or len(std) != 3 or not all(math.isfinite(x) for x in mean + std) or min(std) <= 0:
            raise ValueError('Invalid normalization coefficients')
        events = a.data_root / ('DSEC_cache/events/gep_rgb' if ds == 'dsec' else 'm3ed_cache/half_dagr')
        teacher_cache = a.data_root / ('DSEC_cache/dinov3_vits16' if ds == 'dsec' else 'm3ed_cache/dinov3_vits16_640x352')
        root = a.data_root / 'DSEC' if ds == 'dsec' else events
        for directory in (root, events, teacher_cache):
            if check_inputs and not directory.is_dir():
                raise FileNotFoundError(directory)
        accumulation = 1
        branch_batch = 4 if ds == 'dsec' else 2
        clip = 8 if ds == 'dsec' else 16
        for condition_id, world in specs:
            if a.phase == 'baseline' and world != 1 or a.phase == 'ddp' and world != 3:
                continue
            base_steps = 99 if a.stage == 'smoke' else 99999
            steps = base_steps // world
            warmup = (9 if a.stage == 'smoke' else 999) // world
            condition = 'E1' if placements else condition_id
            variant = 'four_stage_lstm' if four_stage else condition_id
            if first_stage and first_stage > 1:
                variant = f'lstm_from_s{first_stage}'
            name = f'{ds}_{variant}_w{world}'
            model_kind = 'four_stage_lstm' if four_stage or placements else ('no_memory' if condition == 'E0' else 'lstm')
            experiment = {'E0': 'gep_baseline', 'E1': 'h_distill_lstm', 'E2': 'h_distill_lstm_zloss'}[condition]
            cmd = [sys.executable]
            if world > 1:
                cmd += ['-m', 'torch.distributed.run', '--standalone', '--nnodes=1', f'--nproc-per-node={world}']
            cmd += ['train.py', f'dataset={"dsec_det_train41" if ds == "dsec" else "m3ed_half_dagr"}',
                    f'model={model_kind}', f'experiment={experiment}',
                    f'seed={a.seed}', 'device=auto', f'dataset.root={root.resolve()}',
                    '++dataset.common_stage1=true',
                    'dataset.train_sequences=' + json.dumps(protocol['splits']['train'], separators=(',', ':')),
                    'dataset.val_sequences=null', 'dataset.val_split=null',
                    '++dataset.normalization_provenance=' + _hydra_object(stats),
                    'dataset.representation.normalize_mean=' + json.dumps(mean, separators=(',', ':')),
                    'dataset.representation.normalize_std=' + json.dumps(std, separators=(',', ':')),
                    f'dataset.event_cache_dir={events.resolve()}',
                    f'teacher.cache_dir={teacher_cache.resolve()}', 'teacher.cache_features=true',
                    f'teacher.checkpoint={a.teacher_checkpoint.resolve()}',
                    f'++model.event_encoder.checkpoint={a.teacher_checkpoint.resolve()}',
                    '++dataset.activity_mask=false', 'dataset.augmentation.enabled=false',
                    'training.event_dropout.enabled=false', 'training.validation_enabled=false',
                    'training.sampling.mode=mixed', '++training.sampling.batching=joined',
                    f'++training.sampling.stream_segments_per_sequence={1 if ds == "dsec" else 2}',
                    f'training.sampling.random_batch_size={branch_batch}',
                    f'training.sampling.stream_batch_size={branch_batch}', 'training.sampling.random_weight=1.0',
                    'training.sampling.stream_weight=1.0', 'training.sampling.shuffle_sequences=true',
                    f'training.batch_size={2*branch_batch}', f'training.gradient_accumulation={accumulation}',
                    f'++training.distributed_world_size={world}', f'dataset.sequence_length={clip}',
                    f'training.max_steps={steps}', f'scheduler.warmup_steps={warmup}',
                    'optimizer.lr=0.0001', 'training.precision=fp16',
                    f'training.num_workers={a.num_workers}', 'training.resume=null',
                    f'training.checkpoint_every={steps if a.stage == "smoke" else 9999 // world}',
                    f'training.log_every={1 if a.stage == "smoke" else 20}',
                    f'hydra.run.dir={(a.output_root / name).resolve()}',
                    'hydra.output_subdir=null', 'hydra/job_logging=disabled', 'hydra/hydra_logging=disabled']
            if ds == 'm3ed':
                cmd += [f'dataset.prepared_root={events.resolve()}']
            label = {'E0': 'Encoder（z蒸留）', 'E1': 'Encoder＋LSTM（h蒸留）',
                     'E2': 'Encoder＋LSTM（z+h蒸留）'}[condition]
            if four_stage:
                label = "Encoder＋4段LSTM（最終h蒸留）"
                if first_stage is not None:
                    cmd.append(f"model.temporal.first_stage={first_stage}")
                    label = f"Encoder＋S{first_stage}以降LSTM（最終h蒸留）"
            if placements:
                blocks = PLACEMENT_BLOCKS[condition_id]
                label = placement_label(condition_id)
                cmd.append('++model.temporal.after_blocks=' + json.dumps(blocks, separators=(',', ':')))
                if condition_id in SKIP_CONTROLS:
                    cmd.append('++model.temporal.residual_skip=true')
            if four_stage or placements:
                cmd.append(f"experiment.name={variant}_h_distill")
            recipe = None
            if relation_suite:
                recipe = relation_recipe(condition_id, getattr(a, 'intra_weight', 10.0),
                                         getattr(a, 'cross_weight', 4.0), a.stage)
                cmd += ['++loss.kind=cosine_relation',
                        f'++loss.intra_weight={recipe["intra_weight"]}',
                        f'++loss.cross_weight={recipe["cross_weight"]}',
                        '++loss.gram_row_chunk_size=128',
                        '++loss.relation_gradient_diagnostics=' + str(recipe['relation_gradient_diagnostics']).lower()]
            job = dict(name=name, label=label, world=world, command=cmd, steps=steps,
                effective_clips=2 * branch_batch * accumulation * world,
                planned_frames=steps * 2 * branch_batch * accumulation * world * clip,
                statistics=str(stats_file.resolve()),
                statistics_sha256=hashlib.sha256(stats_file.read_bytes()).hexdigest() if check_inputs else None,
                protocol=protocol)
            if placements:
                job.update(condition=condition_id, after_blocks=list(blocks))
                if condition_id in SKIP_CONTROLS:
                    job['residual_skip'] = True
            if recipe is not None:
                job['loss_recipe'] = recipe
            jobs.append(job)
    return sorted(jobs, key=lambda j: j['world'])


def relation_recipe(condition, intra_weight, cross_weight, stage):
    if stage not in ('smoke', 'full'):
        raise ValueError('Expected smoke or full stage')
    intra, cross = relation_weights(condition, intra_weight, cross_weight)
    return dict(kind='cosine_relation', cosine_weight=1.0, mse_weight=1.0,
                intra_weight=intra, cross_weight=cross, gram_row_chunk_size=128,
                relation_gradient_diagnostics=stage == 'smoke', activity_mask=False)


def validate_relation_run(root, intra_weight, cross_weight, stage):
    """Check a completed Stage 1 before a wrapper reuses it with requested coefficients."""
    root = Path(root)
    if not (root / '_SUCCESS').is_file():
        raise ValueError(f'Missing completed Stage 1 marker: {root}')
    jobs = json.loads((root / 'plan.json').read_text())
    expected = {f'{ds}_{cond}_w1': cond for ds in ('dsec', 'm3ed') for cond in RELATION_LOSS_SUITE}
    if len(jobs) != len(expected) or {j['name'] for j in jobs} != expected.keys():
        raise ValueError(f'Completed relation run has different jobs: {root}')
    steps = 99 if stage == 'smoke' else 99999
    for job in jobs:
        condition = expected[job['name']]
        checkpoint = root / job['name'] / 'checkpoints' / f'step_{steps:08d}.pt'
        recipe = relation_recipe(condition, intra_weight, cross_weight, stage)
        if (job.get('condition') != condition or job.get('loss_recipe') != recipe
                or job.get('after_blocks') != [12] or job.get('residual_skip') is not True
                or job.get('world') != 1 or job.get('steps') != steps
                or not checkpoint.is_file() or checkpoint.stat().st_size == 0):
            raise ValueError(f'Completed relation run recipe/checkpoint differs: {root}, {condition}')
    return jobs


def execute(a, jobs):
    if any(not job['statistics_sha256'] for job in jobs):
        raise ValueError('Preview jobs require a fresh plan with server inputs before execution')
    a.output_root.mkdir(parents=True)
    logs = a.output_root / 'logs'
    logs.mkdir()
    (a.output_root / 'plan.json').write_text(json.dumps(jobs, indent=2) + '\n')
    (a.output_root / 'source.patch').write_text(subprocess.check_output(['git','diff','HEAD'], cwd=PROJECT, text=True))
    # Include new, untracked implementation files too, not just git diff.
    snapshot = a.output_root / 'source'
    import shutil
    for folder in ('event_state', 'tools', 'configs', 'tests'):
        shutil.copytree(PROJECT / folder, snapshot / folder,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copy2(PROJECT / 'train.py', snapshot / 'train.py')
    (a.output_root / 'revision.txt').write_text(subprocess.check_output(['git','rev-parse','HEAD'], cwd=PROJECT, text=True))
    for ds in ('dsec','m3ed'):
        shutil.copy2(a.statistics_dir / f'{ds}_common.json', a.output_root / f'{ds}_common.json')
    # Synthetic distributed correctness checks must pass before expensive data loading.
    if not a.skip_preflight:
        with (logs / 'preflight.log').open('w') as log:
            print(f'[stage1 {a.stage}] 学習前のテストを実行中 | log: {log.name}', flush=True)
            subprocess.run([sys.executable, '-m', 'pytest', '-q',
                            *getattr(a, 'preflight_tests', DEFAULT_PREFLIGHT_TESTS)],
                           cwd=PROJECT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''),
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    pending, running = list(jobs), []
    progress = {}
    gpu_ids = a.gpus.split(',')
    skip_suite = getattr(a, 'skip_placement_suite', False) or getattr(a, 'relation_loss_suite', False)
    check_idle = getattr(a, 'b3_skip', False) or skip_suite
    if skip_suite:
        from tools.placement_gpu import idle_placement_gpus as idle_gpus
    elif check_idle:
        from tools.run_temporal_downstream import idle_gpus
    waiting = False
    def stop(signum, frame):
        raise KeyboardInterrupt
    old = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        while pending or running:
            used = {g for _, _, _, assigned in running for g in assigned}
            free = [g for g in gpu_ids if g not in used]
            if pending and free and check_idle:
                free = list(idle_gpus(free))
            for job in pending[:]:
                if len(free) < job['world']:
                    if check_idle and not waiting:
                        print(f'[stage1] Waiting for an idle GPU among {a.gpus}', flush=True)
                        waiting = True
                    break
                waiting = False
                assigned = free[:job['world']]
                log = (logs / f'{job["name"]}.log').open('w')
                proc = subprocess.Popen(job['command'], cwd=PROJECT,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(assigned), OMP_NUM_THREADS='1',
                             PYTHONUNBUFFERED='1'),
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                running.append((proc, log, job, assigned))
                progress[job['name']] = Stage1JobProgress()
                pending.remove(job)
                del free[:job['world']]
                print(f'[stage1 {a.stage}] GPUs {assigned}: {job["name"]} {job["label"]} | '
                      f'最初の更新を待機中 | log: {log.name}', flush=True)
            for item in running[:]:
                proc, log, job, assigned = item
                if proc.poll() is None:
                    status = progress[job['name']].status(Path(log.name), job['steps'], time.monotonic())
                    if status:
                        print(f'[stage1 {a.stage}] GPU {",".join(assigned)} | {job["name"]} '
                              f'{job["label"]} | {status}', flush=True)
                    continue
                log.close()
                running.remove(item)
                ckpt = a.output_root / job['name'] / 'checkpoints' / f'step_{job["steps"]:08d}.pt'
                if proc.returncode or not ckpt.is_file() or not ckpt.stat().st_size:
                    raise RuntimeError(f'{job["name"]} failed or missing final checkpoint; see {log.name}')
                print(f'[stage1] complete: {job["name"]} {job["label"]}', flush=True)
            time.sleep(2 if check_idle and waiting else .5)
    finally:
        for proc, _, _, _ in running:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
        for proc, log, _, _ in running:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            log.close()
        for s, handler in old.items():
            signal.signal(s, handler)
    (a.output_root / '_SUCCESS').write_text('All jobs exited successfully and final checkpoints exist.\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('smoke','full'), default='smoke')
    p.add_argument('--phase', choices=('all','baseline','ddp'), default='all')
    p.add_argument('--data-root', type=Path, default=Path('/home/iASL/Arata_repo/dataset'))
    p.add_argument('--teacher-checkpoint', type=Path, default=Path('/home/iASL/Arata_repo/models/dinov3/dinov3_vits16_pretrain_lvd1689m-08c60483.pth'))
    p.add_argument('--statistics-dir', type=Path, required=True)
    p.add_argument('--output-root', type=Path, help='Fresh output directory (optional for skip runs)')
    p.add_argument('--gpus', default='0,1,2')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--num-workers', type=int, default=2)
    p.add_argument('--lstm-from-stage', type=int, choices=(1, 2, 3, 4), help='Insert LSTMs from this stage through S4')
    p.add_argument('--four-stage-lstm', action='store_true', help='Run final-h distillation with LSTMs after blocks 3/6/9/12')
    p.add_argument('--placement-suite', action='store_true',
                   help='Train single-GPU E1 with Patchwise LSTMs at [3], [6], [9], [9,12], [6,9,12], [3,6,9,12]')
    p.add_argument('--b3-skip', action='store_true',
                   help='Train only E1_b3_skip on DSEC and M3ED, on idle GPUs')
    p.add_argument('--skip-placement-suite', action='store_true',
                   help='Train block-6, block-9 and blocks-3/6/9 skip models and their missing 3/6/9 replacement control')
    p.add_argument('--final-skip-suite', action='store_true', help='Train final-only and all-four residual placements')
    p.add_argument('--relation-loss-suite', action='store_true',
                   help='Compare baseline, Intra, Cross and both on the final-only skip model')
    p.add_argument('--intra-weight', type=float, default=10.0)
    p.add_argument('--cross-weight', type=float, default=4.0)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--skip-preflight', action='store_true', help='Only after same-code server preflight passes')
    a = p.parse_args()
    if a.relation_loss_suite and a.output_root is None:
        a.output_root = PROJECT / 'outputs' / f'stage1_relation_loss_{a.stage}_20261202'
    if a.final_skip_suite:
        if a.skip_placement_suite:
            p.error('Choose one skip suite')
        a.skip_placement_suite = True
        if a.output_root is None:
            a.output_root = PROJECT / 'outputs' / f'stage1_final_skip_{a.stage}_20261128'
    if a.output_root is None:
        if a.skip_placement_suite:
            a.output_root = PROJECT / 'outputs' / f'stage1_skip_placement_{a.stage}_20261128'
        elif a.b3_skip:
            a.output_root = PROJECT / 'outputs' / f'stage1_b3_skip_{a.stage}_20261126'
        else:
            p.error('--output-root is required for this run')
    if a.placement_suite or a.b3_skip or a.skip_placement_suite or a.relation_loss_suite:
        a.preflight_tests = DEFAULT_PREFLIGHT_TESTS + ('tests/test_four_stage_depth.py',)
    if a.relation_loss_suite:
        a.preflight_tests += ('tests/test_relation_loss.py',)
    jobs = plan(a)
    for job in jobs:
        print(f'{job["name"]} {job["label"]}: clips/update={job["effective_clips"]}, steps={job["steps"]}, frames={job["planned_frames"]}')
        print(shlex.join(job['command']))
    if a.execute:
        execute(a, jobs)


if __name__ == '__main__':
    main()
