"""Idle GPU admission shared by Stage 1 and the extended placement Semantic suite."""
import os
from pathlib import Path

from tools.run_temporal_downstream import idle_gpus


PROJECT = Path(__file__).resolve().parents[1]


def semantic_worker_gpus(proc_root=Path('/proc')):
    """Keep the physical GPU assigned to a live Semantic worker during its CPU-only phases."""
    reserved = set()
    if proc_root.is_dir():
        launchers = {os.fsencode(PROJECT / 'tools' / name) for name in (
            'run_placement_semantic.py', 'run_encoder_only_semantic.py',
            'run_memory_ablation_stage1.py', 'run_memory_ablation_semantic.py',
            'run_sequence_length_stage1.py', 'run_sequence_length_semantic.py',
            'render_sequence_retention_episode.py', 'render_sequence_branch_episode.py', 'render_m3ed_readout_review.py',
            'eval_sequence_activity_gate.py',
            'eval_ucity_mask_tracking.py', 'run_common_depth.py',
            'eval_sequence_memory.py', 'train_sequence_memory.py', 'run_selective_memory_stage1.py',
            'render_selective_memory_review.py',
            'train_m3ed_semantic_joint.py', 'eval_m3ed_semantic_joint.py',
            'probe_sequence_memory_worker.py', 'train_long_sequence.py',
            'run_long_sequence_semantic.py')}
        for process in proc_root.iterdir():
            if not process.name.isdecimal():
                continue
            try:
                argv = (process / 'cmdline').read_bytes().split(b'\0')
                if not launchers.intersection(argv) or b'--worker-result' not in argv:
                    continue
                env = (process / 'environ').read_bytes().split(b'\0')
            except OSError:
                continue
            for value in env:
                if value.startswith(b'CUDA_VISIBLE_DEVICES='):
                    reserved.update(os.fsdecode(value.split(b'=', 1)[1]).split(','))
    return reserved


def idle_placement_gpus(requested):
    free = idle_gpus(requested)
    if not free:
        return free
    reserved = semantic_worker_gpus()
    return tuple(gpu for gpu in free if gpu not in reserved)
