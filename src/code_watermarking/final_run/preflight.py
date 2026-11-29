"""Preflight checks that fail before expensive training."""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile

from .io import verify_feasibility,verify_original,atomic_json


REQUIRED_IMPORTS=('torch','transformers','datasets','huggingface_hub','numpy','yaml',
                  'wasmtime','ruff','black','matplotlib','pandas')


def validate_config(cfg):
    required=('seed','max_new_tokens','temperature','context_width','green_fraction',
              'entropy_threshold','strength_bounds','pilot','main','ablations',
              'selection','calibration','benchmark','stage_minutes','reward')
    missing=[key for key in required if key not in cfg]
    if missing:raise ValueError(f'Missing final config fields: {missing}')
    if cfg['context_width']!=2 or cfg['green_fraction']!=.5:
        raise ValueError('Keyed green-set protocol changed')
    if not 0<cfg['temperature']<=2 or cfg['max_new_tokens']<32:
        raise ValueError('Invalid decoding settings')
    if any(cfg[name]['group_size']!=8 for name in ('pilot','main','ablations')):
        raise ValueError('Expected eight-rollout GRPO groups')
    stage_keys={'preflight','pilot','main','ablations','calibration','benchmark','report'}
    if set(cfg['stage_minutes'])!=stage_keys or any(value<=0 for value in cfg['stage_minutes'].values()):
        raise ValueError('Invalid stage budget schema')
    for name in ('pilot','main','ablations'):
        needed={'tasks','rounds','group_size','batch_tasks','seed_offset','updates','lr','clip',
                'kl','grad_clip','strength_bounds','selection_every_batches'}
        if not needed.issubset(cfg[name]):raise ValueError(f'Incomplete {name} training schema')
        if any(cfg[name][field]<=0 for field in ('tasks','rounds','group_size','batch_tasks',
                                                'updates','lr','grad_clip','selection_every_batches')):
            raise ValueError(f'Invalid {name} training values')
        if not 0<cfg[name]['clip']<1 or cfg[name]['kl']<0 or cfg[name]['strength_bounds']!=cfg['strength_bounds']:
            raise ValueError(f'Invalid {name} policy settings')
    if not {'tasks','seed_offset'}.issubset(cfg['selection']):raise ValueError('Invalid selection schema')
    if not {'target_fpr','minimum_provisional','seed_offset'}.issubset(cfg['calibration']):
        raise ValueError('Invalid calibration schema')
    if not 0<cfg['calibration']['target_fpr']<1:raise ValueError('Invalid calibration target FPR')
    if not {'min_tasks','max_tasks','seeds_per_task','seed_offset'}.issubset(cfg['benchmark']):
        raise ValueError('Invalid benchmark schema')
    if not {'mode','evidence_mode','alpha','beta','worst_weight'}.issubset(cfg['reward']):
        raise ValueError('Invalid reward schema')
    if cfg['benchmark']['min_tasks']<1 or cfg['benchmark']['max_tasks']<cfg['benchmark']['min_tasks']:
        raise ValueError('Invalid benchmark task limits')
    if cfg.get('worker_mode'):
        workers=cfg.get('dual_gpu',{})
        if (not isinstance(workers.get('enabled'),bool) or
            not workers.get('gpu_ids') or
            len(set(workers['gpu_ids']))!=len(workers['gpu_ids']) or
            any(not isinstance(i,int) or i<0 for i in workers['gpu_ids']) or
            workers.get('minimum_speedup',0)<1 or
            any(workers.get(key,0)<=0 for key in ('startup_timeout_seconds','job_timeout_seconds'))):
            raise ValueError('Invalid inference worker configuration')
        if cfg.get('policy_hidden_size')!=2240:
            raise ValueError('OpenCoder policy hidden size must be 2240')
    if sum(cfg['stage_minutes'].values())>570:
        raise ValueError('Stage allocations exceed the runtime safety envelope')


def synthetic_optimizer_check(directory):
    import torch
    from code_watermarking.phase3.policy import SweetStrengthPolicy,sample_action,update
    from code_watermarking.overnight.core import save_state,load_state
    import numpy as np
    policy=SweetStrengthPolicy(4)
    optimizer=torch.optim.Adam(policy.parameters(),lr=1e-3)
    features=np.ones((1,7),dtype=np.float16)
    generator=torch.Generator().manual_seed(1)
    group=[]
    for value in (0.,1.):
        action=sample_action(policy,torch.from_numpy(features[0]).float(),generator,(0.,4.))
        group.append(({'reward':value,'decisions':[action],'generated_token_count':10},features))
    metrics=update(policy,optimizer,[group],{'updates':1,'clip':.2,'kl':.05,
                    'grad_clip':1.,'strength_bounds':[0.,4.]})
    if metrics['steps']!=1 or metrics['gradient_norm']<=0 or metrics['parameter_change']<=0:
        raise RuntimeError('Synthetic GRPO optimizer failed to update')
    path=Path(directory)/'synthetic/state.pt'
    save_state(path,{'fingerprint':'synthetic','model':policy.state_dict(),'optimizer':optimizer.state_dict()})
    loaded=load_state(path,'synthetic')
    if any(not torch.equal(value,loaded['model'][key]) for key,value in policy.state_dict().items()):
        raise RuntimeError('Synthetic checkpoint reload mismatch')
    return metrics


def run(cfg,archive,feasibility,out,*,dry=False):
    validate_config(cfg)
    if sys.version_info<(3,11):
        raise RuntimeError('Python 3.11 or newer is required for safe checkpoint hashing')
    source=verify_original(archive,extract_to=None if dry else out/'baseline_checkpoints')
    feasible=verify_feasibility(feasibility)
    result={'original_archive':str(archive),'feasibility_archive':str(feasibility),
            'original_model':source['model'],'feasibility_summary_sha256':feasible['summary_sha256'],
            'feasibility_records':feasible['status']['records'],'dry_run':dry}
    if dry:return result
    import torch
    for name in REQUIRED_IMPORTS:importlib.import_module(name)
    if not torch.cuda.is_available():raise RuntimeError('Kaggle GPU is required')
    gpu_memory=[torch.cuda.mem_get_info(index) for index in range(torch.cuda.device_count())]
    selected_gpu=max(range(len(gpu_memory)),key=lambda index:gpu_memory[index][0])
    free,total=gpu_memory[selected_gpu]
    if free<cfg['minimum_gpu_free_gb']*1024**3:
        raise RuntimeError('Insufficient free GPU memory')
    if shutil.disk_usage(out).free<cfg['minimum_disk_free_gb']*1024**3:
        raise RuntimeError('Insufficient free output disk space')
    for tool in ('ruff','black'):
        subprocess.run([sys.executable,'-m',tool,'--version'],check=True,
                       stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=20)
    try:
        socket.create_connection(('huggingface.co',443),timeout=5).close()
        result['internet_reachable']=True
    except OSError:result['internet_reachable']=False
    if not result['internet_reachable']:
        raise RuntimeError('Internet unavailable for pinned CodeTracer source verification')
    from code_watermarking.overnight import wasi_backend
    from code_watermarking.overnight.grading import Grader
    if wasi_backend.FUEL!=5_000_000_000:raise ValueError('WASI fuel patch is missing')
    grader=Grader(backend='wasi')
    if not grader.probe():raise RuntimeError(f'WASI grader failed: {grader.reason}')
    if not os.access(out,os.W_OK):raise PermissionError(out)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        result['synthetic_optimizer']=synthetic_optimizer_check(temp)
    result.update(python=sys.version,torch=torch.__version__,gpu=torch.cuda.get_device_name(selected_gpu),
                  selected_gpu_index=selected_gpu,gpu_count=torch.cuda.device_count(),
                  gpu_free_bytes=free,gpu_total_bytes=total,grader_backend=grader.backend,
                  grader_probe=grader.reason,wasi_fuel=wasi_backend.FUEL,
                  output_free_bytes=shutil.disk_usage(out).free)
    atomic_json(out/'environment.json',result)
    return result,grader,source,feasible
