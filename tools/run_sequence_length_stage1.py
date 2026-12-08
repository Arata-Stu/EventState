#!/usr/bin/env python3
"""Matched T16/T32 Stage 1 continuation; alias a verified existing T16 baseline."""
import argparse
from copy import copy, deepcopy
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from event_state.dense.protocol import sha256_file
from tools import run_memory_ablation_stage1 as memory
from tools import sequence_length_conditions as conditions
from tools.common_depth_parallel import parse_gpus, run_parallel
from tools.placement_gpu import idle_placement_gpus
from tools.stage1_progress import Stage1JobProgress

read, save = memory.read, memory.save
compose_job = memory.compose_job
source_metadata = memory.source_metadata
CONDITIONS, DATASETS = conditions.CONDITIONS, conditions.DATASETS


def _override(command, key, value):
    text = "null" if value is None else str(value).lower() if type(value) is bool else str(value)
    indices = [i for i,v in enumerate(command) if v.split("=",1)[0].lstrip("+") == key]
    if len(indices) > 1:
        raise ValueError(f"Duplicate training override: {key}")
    if indices:
        i=indices[0]
        command[i]=command[i].split("=",1)[0]+"="+text
    else:
        command.append("++"+key+"="+text)


def _memory_args(a):
    result=copy(a)
    defaults=conditions.mask_recipe(CONDITIONS[0])
    result.mask_probability=defaults['probability']
    result.cross_weight=4.
    for name in ('patch_fraction','suffix_windows','recovery_windows','min_prefix_windows','min_active_pixels','min_active_frames'):
        setattr(result,name,defaults[name])
    return result


def _comparable_baseline(job, oldjob):
    """Compare scientific settings, permitting only the explicit study marker."""
    from event_state.training import load_checkpoint_config_metadata
    from event_state.training.checkpoint import critical_config
    _, expected=compose_job(job)
    expected['training'].pop('sequence_length_study',None)
    actual=load_checkpoint_config_metadata(oldjob['checkpoint']).config
    actual=deepcopy(actual)
    for cfg in (expected,actual):
        cfg['model']['temporal'].setdefault('detach_state_every',None)
    if critical_config(actual,mode='resume') != critical_config(expected,mode='resume'):
        raise ValueError('Existing T16 baseline used a different training/teacher/input recipe')


def baseline_reuse(job, a):
    root=a.baseline_smoke_root if a.stage=='smoke' else a.baseline_stage1_root
    name='m3ed_E1_b12_skip_mem_base_w1'
    directory=root/name
    if not directory.exists():
        return None
    plan_path,receipt_path=root/'plan.json',directory/'verified.json'
    if not (root/'_SUCCESS').is_file() or not plan_path.is_file() or not receipt_path.is_file():
        raise FileExistsError(f'Incomplete baseline is preserved at {directory}; do not silently replace it')
    plan=read(plan_path)
    matches=[v for v in plan if v.get('name')==name]
    if len(matches)!=1:
        raise ValueError('Existing T16 baseline plan is missing or ambiguous')
    old=matches[0]
    expected_path=directory/'checkpoints'/f"step_{job['steps']:08d}.pt"
    if (old.get('checkpoint')!=str(expected_path) or old.get('stage')!=a.stage
            or old.get('condition')!='E1_b12_skip_mem_base' or old.get('dataset')!='m3ed'
            or old.get('steps')!=job['steps'] or old.get('planned_frames')!=job['planned_frames']
            or old.get('initial_checkpoint_sha256')!=job['initial_checkpoint_sha256']
            or old.get('mask_recipe')!=job['mask_recipe'] or old.get('loss_recipe')!=job['loss_recipe']):
        raise ValueError('Existing T16 baseline has a different budget, initialization, or loss recipe')
    actual=memory.verified_job(old)
    saved=read(receipt_path)
    if any(saved.get(k)!=v for k,v in actual.items()):
        raise ValueError('Existing T16 baseline artifacts or verified receipt changed')
    _comparable_baseline(job,old)
    return dict(path=old['checkpoint'],receipt=str(receipt_path),receipt_sha256=sha256_file(receipt_path),
        plan=str(plan_path),plan_sha256=sha256_file(plan_path),source_condition=old['condition'],job_name=name)


def plan(a, *, check_inputs=False, metadata_loader=source_metadata):
    if a.datasets!=['m3ed']:
        raise ValueError('The sequence-length study supports M3ED only')
    template=memory.plan(_memory_args(a),check_inputs=check_inputs,metadata_loader=metadata_loader)[0]
    jobs=[]
    for condition in CONDITIONS:
        job=deepcopy(template)
        arm=conditions.sequence_recipe(condition)
        name=f'm3ed_{condition}_w1'
        output=a.output_root/name
        command=job['command']
        for key,value in {
            'experiment.name':condition,'hydra.run.dir':str(output),
            'dataset.sequence_length':arm['sequence_length'],
            'training.sampling.random_batch_size':arm['branch_batch_size'],
            'training.sampling.stream_batch_size':arm['branch_batch_size'],
            'training.batch_size':2*arm['branch_batch_size'],
            'model.temporal.detach_state_every':arm['detach_state_every'],
            'training.sequence_length_study':condition,
        }.items():
            _override(command,key,value)
        job.update(name=name,condition=condition,label=conditions.label(condition),
            checkpoint=str(output/'checkpoints'/f"step_{job['steps']:08d}.pt"),
            output_directory=str(output),effective_clips=2*arm['branch_batch_size'],
            planned_frames=job['steps']*64,reused_from=None,**arm)
        if check_inputs and condition==CONDITIONS[0]:
            proof=baseline_reuse(job,a)
            if proof:
                job['checkpoint']=proof['path']
                job['reused_from']=proof
        jobs.append(job)
    return jobs


def preflight_job(job):
    from event_state.training import load_checkpoint_config_metadata
    from event_state.training.factory import validate_config
    from event_state.training.warm_start import validate_initialization_config,initialization_signatures_match
    from event_state.training.checkpoint import critical_config
    source=load_checkpoint_config_metadata(job['initial_checkpoint'])
    if (sha256_file(job['initial_checkpoint'])!=job['initial_checkpoint_sha256']
            or source.config!=job['source_config']):
        raise ValueError('Initial checkpoint or resolved source config changed')
    cfg,current=compose_job(job)
    validate_config(cfg)
    validate_initialization_config(current,source.config,source.global_step)
    canonical=critical_config(current,mode='evaluation')
    if (source.signatures.get('format_version')!=1 or not initialization_signatures_match(
            source.signatures.get('evaluation',{}),canonical,current)):
        raise ValueError('Source model/teacher signature differs from the sequence study')
    if job.get('reused_from'):
        verified_job(job)
    return current


def verify_training_budget(job,summary):
    attempts,frames=summary.get('optimizer_attempts'),summary.get('input_frames_seen')
    if (summary.get('successful_updates')!=job['steps'] or summary.get('world_size')!=1
            or type(attempts) is not int or attempts<job['steps']
            or summary.get('optimizer_skips')!=attempts-job['steps']
            or type(frames) is not int or frames!=attempts*64
            or frames<job['planned_frames']):
        raise ValueError('Training summary does not confirm 64 input frames per optimizer attempt')


def verified_job(job, *, smoke_log=None):
    from event_state.training import load_checkpoint_config_metadata
    from event_state.training.warm_start import plain
    metadata=load_checkpoint_config_metadata(job['checkpoint'])
    conditions.validate_checkpoint(metadata.config,job['dataset'],job['condition'],metadata.global_step,
        steps=job['steps'],stage=job['stage'],initial_checkpoint_sha256=job['initial_checkpoint_sha256'],source_plan=job)
    if job.get('reused_from'):
        proof=job['reused_from']
        old=next(v for v in read(Path(proof['plan'])) if v['name']==proof['job_name'])
        actual=memory.verified_job(old)
        saved=read(Path(proof['receipt']))
        if any(saved.get(k)!=v for k,v in actual.items()):
            raise ValueError('Reused T16 baseline artifacts changed')
        _comparable_baseline(job,old)
        summary=actual['training_summary']
    else:
        _,expected=compose_job(job)
        if plain(metadata.config)!=expected:
            raise ValueError('Completed sequence checkpoint differs from its exact planned command')
        summary=read(Path(job['checkpoint']).parent.parent/'training_summary.json')
    verify_training_budget(job,summary)
    result=dict(name=job['name'],dataset=job['dataset'],condition=job['condition'],label=job['label'],
        checkpoint=job['checkpoint'],checkpoint_sha256=sha256_file(job['checkpoint']),global_step=metadata.global_step,
        initial_checkpoint=job['initial_checkpoint'],initial_checkpoint_sha256=job['initial_checkpoint_sha256'],
        mask_recipe=job['mask_recipe'],loss_recipe=job['loss_recipe'],training_summary=summary,
        sequence_recipe=conditions.sequence_recipe(job['condition']),reused_from=job.get('reused_from'))
    if job['stage']=='smoke':
        if job.get('reused_from'):
            result['smoke_health']=actual['smoke_health']
        else:
            if smoke_log is None:
                smoke_log=read(Path(job['output_directory'])/'verified.json')['smoke_health']['log']
            result['smoke_health']=memory.smoke_health(job,smoke_log)
    return result


def reuse_completed(job):
    directory=Path(job['output_directory'])
    receipt=directory/'verified.json'
    if not directory.exists():
        return verified_job(job) if job.get('reused_from') else None
    if not receipt.is_file():
        raise FileExistsError(f'Preserving incomplete sequence training at {directory}; choose a new --output-root')
    saved=read(receipt)
    actual=verified_job(job)
    if any(saved.get(k)!=v for k,v in actual.items()):
        raise ValueError('Completed sequence training or baseline proof changed')
    return saved


def worker(a):
    if a.parent_lock_fd is None or a.worker_status is None or a.worker_result is None:
        raise ValueError('Worker must be assigned by this locked sequence launcher')
    if not os.path.samestat(os.fstat(a.parent_lock_fd),(a.output_root/'.lock').stat()):
        raise ValueError('Worker received another output lock')
    from tools.run_temporal_downstream import idle_gpus
    gpu=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not gpu.isdecimal() or idle_gpus((gpu,))!=(gpu,):
        raise RuntimeError(f'Assigned GPU is busy or unavailable: {gpu}')
    job=next(j for j in read(a.output_root/'plan.json') if j['name']==a.worker)
    if job.get('reused_from'):
        raise ValueError('A reused baseline cannot be submitted as a training worker')
    directory=Path(job['output_directory'])
    if directory.exists():
        raise FileExistsError(f'Preserving existing training directory: {directory}')
    started=time.time()
    base=dict(started_at=started,pid=os.getpid(),gpu=gpu,remaining_cache_bytes=0)
    def status(phase): save(a.worker_status,dict(base,phase=phase))
    status('validating sequence length and model-only initialization')
    preflight_job(job)
    if sha256_file(job['statistics'])!=job['statistics_sha256']:
        raise ValueError('Training statistics changed after preflight')
    status('Stage 1 additional sequence-length training')
    proc=subprocess.Popen(job['command'],cwd=ROOT,pass_fds=(a.parent_lock_fd,))
    progress=Stage1JobProgress()
    while proc.poll() is None:
        update=progress.status(a.worker_status.with_name(job['name']+'.log'),job['steps'],time.monotonic())
        if update: print(f"[{job['name']}] {job['label']} | {update}",flush=True)
        time.sleep(2)
    if proc.returncode:
        raise RuntimeError(f"{job['name']}: training exited with status {proc.returncode}")
    status('verifying completed sequence checkpoint')
    result=verified_job(job,smoke_log=a.worker_status.with_name(job['name']+'.log'))
    result.update(started_at=started,finished_at=time.time())
    result['wall_seconds']=result['finished_at']-started
    save(directory/'verified.json',result)
    save(a.worker_result,result)
    status('completed')


def execute(a,jobs,gpus):
    a.output_root.mkdir(parents=True,exist_ok=True)
    with (a.output_root/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=a.output_root/'plan.json'
        if path.is_file():
            if read(path)!=jobs:
                raise ValueError('Different sequence-study plan; choose a new --output-root')
        elif any(p.name!='.lock' for p in a.output_root.iterdir()):
            raise FileExistsError('Unidentified output is preserved; choose a new --output-root')
        else:
            save(path,jobs)
            (a.output_root/'source.patch').write_text(subprocess.check_output(['git','diff','HEAD'],cwd=ROOT,text=True))
            (a.output_root/'revision.txt').write_text(subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True))
            snapshot=a.output_root/'source'
            for folder in ('event_state','tools','configs','tests'):
                shutil.copytree(ROOT/folder,snapshot/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
            shutil.copy2(ROOT/'train.py',snapshot/'train.py')
            shutil.copy2(a.statistics_dir/'m3ed_common.json',a.output_root/'m3ed_common.json')
        (a.output_root/'_SUCCESS').unlink(missing_ok=True)
        fitted,pending={},[]
        for job in jobs:
            result=reuse_completed(job)
            if result is None:
                pending.append(dict(job,kind='stage1',remaining_cache_bytes=0))
            else:
                fitted[job['name']]=result
                receipt=Path(job['output_directory'])/'verified.json'
                if not receipt.is_file():
                    receipt.parent.mkdir()
                    save(receipt,result)
                print(f"[{job['name']}] {job['label']} | verified "
                      +('reused T16 baseline' if job.get('reused_from') else 'existing training'),flush=True)
        def completed(name,value):
            job=next(j for j in jobs if j['name']==name)
            if value.get('name')!=name:
                raise ValueError('Training worker returned another sequence condition')
            fitted[name]=reuse_completed(job)
            save(a.output_root/'summary.json',dict(results=fitted,requested_jobs=[j['name'] for j in jobs]))
        def command(job,status,result):
            return [sys.executable,'-u',str(Path(__file__).resolve()),'--worker',job['name'],
                '--output-root',str(a.output_root),'--worker-status',str(status),'--worker-result',str(result),
                '--parent-lock-fd',str(lock.fileno())]
        if pending:
            run_parallel(pending,gpus,scratch=a.output_root,state_dir=a.output_root/'logs'/('dispatch-'+uuid4().hex),
                lock_fd=lock.fileno(),idle_devices=idle_placement_gpus,worker_command=command,on_complete=completed)
        for job in jobs:
            if sha256_file(job['initial_checkpoint'])!=job['initial_checkpoint_sha256']:
                raise ValueError('Initialization checkpoint changed before final verification')
            fitted[job['name']]=reuse_completed(job)
        save(a.output_root/'summary.json',dict(results=fitted,requested_jobs=[j['name'] for j in jobs]))
        (a.output_root/'_SUCCESS').write_text('All sequence-length checkpoints and any external baseline reuse verified.\n')
        print(f'Completed sequence-length Stage 1 {a.stage}: {len(jobs)} jobs | {a.output_root}',flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('smoke','full'),default='smoke')
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=['m3ed'])
    p.add_argument('--gpus',default='0,1,2')
    p.add_argument('--steps',type=int,default=conditions.DEFAULT_STEPS)
    p.add_argument('--smoke-steps',type=int,default=conditions.DEFAULT_SMOKE_STEPS)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--num-workers',type=int,default=2)
    p.add_argument('--data-root',type=Path,default=Path('/home/iASL/Arata_repo/dataset'))
    p.add_argument('--statistics-dir',type=Path,default=ROOT/'outputs/stage1_joined_baseline_full_20261107')
    p.add_argument('--teacher-checkpoint',type=Path,default=Path('/home/iASL/Arata_repo/models/dinov3/dinov3_vits16_pretrain_lvd1689m-08c60483.pth'))
    p.add_argument('--source-root',type=Path,default=ROOT/conditions.DEFAULT_SOURCE_ROOT)
    p.add_argument('--baseline-smoke-root',type=Path,default=ROOT/conditions.DEFAULT_BASELINE_SMOKE_ROOT)
    p.add_argument('--baseline-stage1-root',type=Path,default=ROOT/conditions.DEFAULT_BASELINE_STAGE1_ROOT)
    p.add_argument('--output-root',type=Path)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--execute',action='store_true')
    mode.add_argument('--preflight',action='store_true')
    p.add_argument('--worker',help=argparse.SUPPRESS)
    p.add_argument('--worker-status',type=Path,help=argparse.SUPPRESS)
    p.add_argument('--worker-result',type=Path,help=argparse.SUPPRESS)
    p.add_argument('--parent-lock-fd',type=int,help=argparse.SUPPRESS)
    return p


def main(argv=None):
    p=parser();a=p.parse_args(argv)
    a.output_root=a.output_root or ROOT/(conditions.DEFAULT_SMOKE_ROOT if a.stage=='smoke' else conditions.DEFAULT_STAGE1_ROOT)
    for key in ('output_root','source_root','data_root','statistics_dir','teacher_checkpoint','baseline_smoke_root','baseline_stage1_root'):
        setattr(a,key,getattr(a,key).expanduser().resolve())
    if a.worker:
        worker(a);return
    try:
        gpus=parse_gpus(a.gpus)
        jobs=plan(a,check_inputs=a.preflight or a.execute)
    except (ValueError,FileNotFoundError) as error:
        p.error(str(error))
    for job in jobs:
        print(f"[{job['name']}] {job['label']} | +{job['steps']} updates | 64 frames/update | "
              +('verified external baseline' if job.get('reused_from') else 'new training'),flush=True)
    if not (a.execute or a.preflight):
        print('UNVERIFIED plan only; T16 reuse is decided by server preflight, never by file presence alone.')
        return
    for job in jobs: preflight_job(job)
    if a.preflight:
        print('Read-only preflight verified all sequence arms, warm starts and any reused T16 baseline.')
        return
    os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    execute(a,jobs,gpus)


if __name__=='__main__':
    main()
