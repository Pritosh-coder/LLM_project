"""Manual Kaggle check: three real eight-candidate GRPO batches across updates."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    import torch,yaml
    from code_watermarking.overnight.core import prepare
    from code_watermarking.final_run import export,preflight,training
    from code_watermarking.final_run.pipeline import fingerprint
    from code_watermarking.final_run.scheduler import Budget
    from code_watermarking.final_run.workers import InferencePool
    from code_watermarking.final_run.io import atomic_json
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=ROOT/'configs/final_8h.yaml')
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--feasibility-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('/kaggle/working/training_gpu_preflight'))
    parser.add_argument('--gpus',choices=('dual','single'),default='dual')
    parser.add_argument('--hours',type=float,default=1.)
    args=parser.parse_args()
    cfg=yaml.safe_load(args.config.read_text(encoding='utf-8'))
    cfg['trajectory_precision']='fp32_v2'
    args.output.mkdir(parents=True,exist_ok=True)
    checked,grader,source,feasible=preflight.run(cfg,args.archive,args.feasibility_dir,args.output)
    old_cfg=copy.deepcopy(source['config']['config'])
    old_cfg['grpo'].update(max_tokens=cfg['max_new_tokens'],entropy_threshold=cfg['entropy_threshold'])
    rows=prepare(old_cfg,args.output,include_test=False)['train']
    target=next((row for row in rows if row['task_id']==698),None)
    if target is None:raise ValueError('Task 698 is absent from the training split')
    others=[row for row in rows if row['task_id']!=698 and row.get('entry') and
            row.get('host_tests') and grader.canonical_ok(row)][:2]
    if len(others)!=2:raise ValueError('Need two additional canonical training tasks')
    cfg['model_revision']=source['model']['revision']
    cfg['tokenizer_sha256']=source['model']['tokenizer_sha256']
    from code_watermarking.phase3.policy import SweetStrengthPolicy
    policy=SweetStrengthPolicy(cfg['policy_hidden_size'],device='cpu')
    optimizer=torch.optim.Adam(policy.parameters(),lr=cfg['pilot']['lr'])
    gpu_ids=(0,1) if args.gpus=='dual' else (0,)
    if torch.cuda.device_count()<len(gpu_ids):raise RuntimeError('Insufficient visible GPUs')
    spec={'output':str(args.output),'old_cfg':old_cfg,'cfg':cfg,
          'original_fingerprint':source['config']['fingerprint'],
          'model_provenance':source['model']}
    pool=InferencePool(spec,gpu_ids=gpu_ids,
        startup_timeout=cfg['dual_gpu']['startup_timeout_seconds'],
        job_timeout=cfg['dual_gpu']['job_timeout_seconds'])
    try:
        if pool.worker_count!=len(gpu_ids):raise RuntimeError('Requested GPU workers did not initialize')
        settings={**cfg['pilot'],'tasks':3,'rounds':1,'batch_tasks':1,
                  'selection_every_batches':3}
        minutes={name:0. for name in cfg['stage_minutes']}
        minutes['pilot']=args.hours*60
        budget=Budget(args.hours*60,minutes)
        budget.begin('pilot')
        context=(None,None,'cpu',grader,cfg,{},args.output)
        result=training.train('pilot',[target,*others],[others[0]],policy,optimizer,
            context,budget,fingerprint(cfg,source,feasible),settings,resume=False,
            calibration_available=False,executor=pool)
        if result['completed_batches']!=3 or result['optimizer_updates']<3:
            raise RuntimeError('Three-batch preflight did not complete multiple updates')
        if any(not torch.isfinite(value).all() for value in policy.parameters()):
            raise RuntimeError('Nonfinite trained policy parameter')
        reloaded=SweetStrengthPolicy(cfg['policy_hidden_size'],device='cpu')
        reoptimizer=torch.optim.Adam(reloaded.parameters(),lr=cfg['pilot']['lr'])
        state=training.load_policy(args.output/'checkpoints/pilot/latest/state.pt',
            reloaded,reoptimizer,fingerprint(cfg,source,feasible))
        if state['optimizer_updates']!=result['optimizer_updates']:
            raise RuntimeError('Reloaded optimizer update count mismatch')
        sha=training.policy_hash(reloaded)
        followup={'kind':'train','job_id':'preflight:reloaded:698:0','row':target,
                  'seed':cfg['pilot']['seed_offset']+69800+99,
                  'round_index':0,'rollout_index':0,'reward_cfg':cfg['reward']}
        record,features=pool.run_jobs([followup],policy=reloaded,policy_sha256=sha)[followup['job_id']]
        if record['behavior_policy_sha256']!=sha or str(features.dtype)!='float32':
            raise RuntimeError('Reloaded worker policy or context precision mismatch')
        atomic_json(args.output/'training_preflight.json',{'status':'passed','batches':3,
            'optimizer_updates':result['optimizer_updates'],'rollouts':result['rollouts'],
            'task_ids':[698,*[row['task_id'] for row in others]],
            'reloaded_policy_sha256':sha,'worker_performance':pool.report(),
            'wasi_fuel':checked['wasi_fuel']})
    finally:
        pool.close()
        export.export_all(args.output)
    print(json.dumps(json.loads((args.output/'training_preflight.json').read_text()),indent=2))


if __name__=='__main__':main()
