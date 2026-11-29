"""Resumable pilot, main and matched-budget SWEET GRPO training."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from code_watermarking.overnight.core import load_state,save_state,rng_state,restore_rng
from code_watermarking.phase3.generation import generate_sweet
from code_watermarking.phase3.policy import SweetStrengthPolicy,update
from code_watermarking.phase3.reward import reward
from code_watermarking.phase3.runtime import assess_record
from code_watermarking.training.selection import should_select
from grpo_mbpp_rollouts import save_record,read_record
from .io import atomic_json,atomic_bytes


def policy_hash(policy):
    return hashlib.sha256(b''.join(t.detach().cpu().numpy().tobytes()
        for t in policy.state_dict().values())).hexdigest()


def save_policy(path,policy,optimizer,fingerprint,**extra):
    save_state(Path(path),{'fingerprint':fingerprint,'model':policy.state_dict(),
        'optimizer':optimizer.state_dict() if optimizer else {},'policy_sha256':policy_hash(policy),
        **extra,**rng_state()})


def load_policy(path,policy,optimizer,fingerprint):
    state=load_state(Path(path),fingerprint)
    policy.load_state_dict(state['model'])
    if policy_hash(policy)!=state['policy_sha256']:
        raise ValueError('Policy parameter hash mismatch')
    if optimizer is not None and state['optimizer']:
        optimizer.load_state_dict(state['optimizer'])
    restore_rng(state)
    return state


def reward_record(record,cfg):
    evaluation=record['evaluations']['sweet']
    original={**evaluation['original']['score'],'passed':evaluation['original']['passed'],
              'generated_token_count':record['generated_token_count']}
    attacks={name:{**row['score'],'passed':row['passed']}
             for name,row in evaluation['attacks'].items()}
    return reward(original,attacks,cfg)


def stage_batches(rows,settings):
    batch_size=settings['batch_tasks']
    return [(round_index,rows[start:start+batch_size])
            for round_index in range(settings.get('rounds',1))
            for start in range(0,len(rows),batch_size)]


def selection_metrics(policy,rows,context,stage,cursor,*,mode='mean',executor=None):
    lm,tok,device,grader,cfg,cache,out=context
    values=[];correct=[];coverage=[];detect=[];robust=[]
    current_hash=policy_hash(policy)
    missing=[]
    if executor is not None:
        for row in rows:
            path=out/'training'/'selection_records'/stage/f'{cursor}_{row["task_id"]}.npz'
            if not path.exists():
                missing.append({'kind':'selection','job_id':f'{stage}:selection:{cursor}:{row["task_id"]}',
                    'row':row,'seed':cfg['selection']['seed_offset']+row['task_id']*100,
                    'reward_cfg':cfg['reward']})
        generated=executor.run_jobs(missing,policy=policy,policy_sha256=current_hash)
    else:generated={}
    for row in rows:
        seed=cfg['selection']['seed_offset']+row['task_id']*100
        path=out/'training'/'selection_records'/stage/f'{cursor}_{row["task_id"]}.npz'
        if path.exists():
            record,_=read_record(path)
            if record['selection_policy_sha256']!=current_hash:
                raise ValueError('Cached selection generation used a different policy')
        else:
            if executor is None:
                record,features=generate_sweet(row,lm,tok,device,seed,cfg,policy=policy,action_mode=mode)
                assess_record(record,row,lm,tok,None,device,grader,cfg,cache)
                record.update(reward_record(record,cfg['reward']))
            else:
                record,features=generated[f'{stage}:selection:{cursor}:{row["task_id"]}']
                if record.get('behavior_policy_sha256')!=current_hash or record['seed']!=seed:
                    raise ValueError('Selection worker used stale policy or seed')
            record['selection_policy_sha256']=current_hash
            path.parent.mkdir(parents=True,exist_ok=True);save_record(path,record,features)
        values.append(record['reward']);correct.append(float(record['correctness']))
        detect.append(record['detectability']);robust.append(record['robustness'])
        coverage.append(record['evaluations']['sweet']['original']['score']['adjusted_evidence'] is not None)
    return {'cursor':cursor,'mean_reward':statistics.mean(values),'correctness':statistics.mean(correct),
            'detectability':statistics.mean(detect),'robustness':statistics.mean(robust),
            'coverage':statistics.mean(coverage),'policy_sha256':current_hash,
            'validation_task_ids':[row['task_id'] for row in rows],'n':len(rows),'action_mode':mode}


def train(stage,rows,selection,policy,optimizer,context,budget,fingerprint,settings,
          *,resume=True,reward_cfg=None,calibration_available=True,initial_label='zero_init',
          budget_stage=None,initial_optimizer_updates=0,progress=None,executor=None):
    lm,tok,device,grader,cfg,cache,out=context
    reward_cfg=reward_cfg or cfg['reward']
    budget_stage=budget_stage or stage
    stage_dir=out/'checkpoints'/stage
    latest=stage_dir/'latest/state.pt';best=stage_dir/'best/state.pt'
    batches=stage_batches(rows,settings)
    state=None;cursor=0;metrics=[];selection_history=[]
    if resume and latest.exists():
        state=load_policy(latest,policy,optimizer,fingerprint)
        cursor=state['cursor'];metrics=state['metrics'];selection_history=state['selection_history']
    elif latest.exists():
        raise FileExistsError(f'Existing {stage} checkpoint; use resume')
    if (cursor and state and
        (cursor%settings['selection_every_batches']==0 or cursor==len(batches)) and
        not any(item['cursor']==cursor for item in selection_history)):
        estimate_selection=budget.estimate('selection_rollout',len(selection),cfg['default_rollout_seconds'])
        if budget.allow(budget_stage,estimate_selection,calibration_available=calibration_available,
                        margin=cfg['batch_margin_seconds']):
            selected=selection_metrics(policy,selection,context,stage,cursor,executor=executor)
            incumbent=load_state(best,fingerprint)['selection_metrics'] if best.exists() else None
            selected['selected']=should_select(selected,incumbent)
            selection_history.append(selected)
            recovered={k:v for k,v in state.items() if k not in
                ('fingerprint','model','optimizer','policy_sha256','cpu_rng','cuda_rng')}
            if selected['selected']:
                save_policy(best,policy,optimizer,fingerprint,**{**recovered,
                    'selection_history':selection_history,'selection_metrics':selected})
            save_policy(latest,policy,optimizer,fingerprint,**{**recovered,
                'selection_history':selection_history})
            atomic_json(out/'training'/f'{stage}_selection.json',selection_history)
    for batch_index,(round_index,batch_rows) in enumerate(batches):
        if batch_index<cursor:continue
        units=len(batch_rows)*settings['group_size']
        estimated=budget.estimate('train_rollout',units,cfg['default_rollout_seconds'])
        if not budget.allow(budget_stage,estimated,calibration_available=calibration_available,
                            margin=cfg['batch_margin_seconds']):break
        started=time.monotonic();behavior=policy_hash(policy);groups=[];infra_failures=0
        missing=[]
        if executor is not None:
            for row in batch_rows:
                for rollout in range(settings['group_size']):
                    path=out/'training'/'rollouts'/stage/f'batch{batch_index:03d}'/f'{row["task_id"]}_{rollout}.npz'
                    if not path.exists():
                        seed=settings['seed_offset']+round_index*10_000_000+row['task_id']*100+rollout
                        missing.append({'kind':'train','job_id':f'{stage}:{batch_index}:{row["task_id"]}:{rollout}',
                            'row':row,'seed':seed,'round_index':round_index,
                            'rollout_index':rollout,'reward_cfg':reward_cfg})
            generated=executor.run_jobs(missing,policy=policy,policy_sha256=behavior)
        else:generated={}
        for row in batch_rows:
            group=[]
            for rollout in range(settings['group_size']):
                seed=settings['seed_offset']+round_index*10_000_000+row['task_id']*100+rollout
                path=out/'training'/'rollouts'/stage/f'batch{batch_index:03d}'/f'{row["task_id"]}_{rollout}.npz'
                if path.exists():
                    record,features=read_record(path)
                    if (record['seed'],record['behavior_policy_sha256'],record['reward_mode'])!=(seed,behavior,reward_cfg['mode']):
                        raise ValueError(f'Stale training rollout: {path}')
                else:
                    if executor is None:
                        record,features=generate_sweet(row,lm,tok,device,seed,cfg,policy=policy)
                        record['behavior_policy_sha256']=behavior
                        assess_record(record,row,lm,tok,None,device,grader,cfg,cache)
                        try:record.update(reward_record(record,reward_cfg))
                        except RuntimeError:
                            record['infrastructure_failure']=True;infra_failures+=1
                            path.parent.mkdir(parents=True,exist_ok=True);save_record(path,record,features)
                            raise RuntimeError('Trusted grading or transform verdict unavailable; batch not optimized')
                    else:
                        record,features=generated[f'{stage}:{batch_index}:{row["task_id"]}:{rollout}']
                        if (record['seed'],record['behavior_policy_sha256'],record['reward_mode'])!=(
                            seed,behavior,reward_cfg['mode']):
                            raise ValueError('Worker returned a stale-policy training trajectory')
                    path.parent.mkdir(parents=True,exist_ok=True);save_record(path,record,features)
                group.append((record,features))
            groups.append(group)
        update_metrics=update(policy,optimizer,groups,settings)
        elapsed=time.monotonic()-started;budget.observe('train_rollout',elapsed,units)
        update_metrics.update(stage=stage,cursor=batch_index+1,round=round_index,
            optimizer_updates=initial_optimizer_updates+sum(x['steps'] for x in metrics)+update_metrics['steps'],
            elapsed_seconds=elapsed,rollouts=units,rollouts_per_second=units/max(elapsed,1e-6),
            policy_sha256=policy_hash(policy),infrastructure_failures=infra_failures,
            functional_correctness=statistics.mean(float(record['correctness'])
                for group in groups for record,_ in group),
            detection_reward=statistics.mean(record['detectability'] for group in groups for record,_ in group),
            robustness_reward=statistics.mean(record['robustness'] for group in groups for record,_ in group))
        if executor is not None:update_metrics['worker_performance']=executor.report()
        metrics.append(update_metrics)
        metadata={'cursor':batch_index+1,'optimizer_updates':update_metrics['optimizer_updates'],
            'metrics':metrics,'selection_history':selection_history,
            'train_task_ids':[r['task_id'] for r in rows],
            'validation_task_ids':[r['task_id'] for r in selection],
            'initialization':initial_label,'reward_config':reward_cfg,
            'model_revision':cfg['model_revision'],'tokenizer_sha256':cfg['tokenizer_sha256']}
        save_policy(latest,policy,optimizer,fingerprint,**metadata)
        # Development selection is limited to configured intervals to protect runtime.
        if (batch_index+1)%settings['selection_every_batches']==0 or batch_index==len(batches)-1:
            estimate_selection=budget.estimate('selection_rollout',len(selection),cfg['default_rollout_seconds'])
            if budget.allow(budget_stage,estimate_selection,calibration_available=calibration_available,
                            margin=cfg['batch_margin_seconds']):
                selected_start=time.monotonic()
                selected=selection_metrics(policy,selection,context,stage,batch_index+1,executor=executor)
                budget.observe('selection_rollout',time.monotonic()-selected_start,len(selection))
                incumbent=load_state(best,fingerprint)['selection_metrics'] if best.exists() else None
                selected['selected']=should_select(selected,incumbent)
                selection_history.append(selected)
                if selected['selected']:
                    save_policy(best,policy,optimizer,fingerprint,**metadata,selection_metrics=selected)
                # Persist selection history in latest as well, even if best did not change.
                metadata['selection_history']=selection_history
                save_policy(latest,policy,optimizer,fingerprint,**metadata)
        atomic_json(out/'training'/f'{stage}_metrics.json',metrics)
        atomic_json(out/'training'/f'{stage}_selection.json',selection_history)
        if progress:progress({'cursor':batch_index+1,'completed_batches':len(metrics),
                              'optimizer_updates':update_metrics['optimizer_updates']})
    return {'status':'complete' if len(metrics)==len(batches) else 'partial',
            'completed_batches':len(metrics),'target_batches':len(batches),
            'optimizer_updates':initial_optimizer_updates+sum(x['steps'] for x in metrics),
            'rollouts':sum(x['rollouts'] for x in metrics),
            'metrics':metrics,'best_checkpoint':str(best) if best.exists() else None,
            'latest_checkpoint':str(latest) if latest.exists() else None,
            'selection_history':selection_history,
            'completed_generation_identifiers':[p.relative_to(out/'training/rollouts'/stage).as_posix()
                for p in sorted((out/'training/rollouts'/stage).rglob('*.npz'))]}


def pilot_passed(result,cfg,baseline_correctness):
    metrics=result['metrics'];guard=cfg['pilot']['continuation']
    if result['status']!='complete' or not metrics:
        return False,{'complete':False,'status':result['status'],
            'completed_batches':result.get('completed_batches',len(metrics)),
            'target_batches':result.get('target_batches'),
            'rollouts':result.get('rollouts',sum(x.get('rollouts',0) for x in metrics)),
            'optimizer_updates':result.get('optimizer_updates',sum(x.get('steps',0) for x in metrics))}
    total_groups=sum(x['groups'] for x in metrics)
    informative=sum(x['informative_groups'] for x in metrics)/max(1,total_groups)
    correct=statistics.mean(x['functional_correctness'] for x in metrics)
    checks={'complete':True,'finite':all(math.isfinite(x.get('loss',0.)) and
        math.isfinite(x.get('gradient_norm',0.)) for x in metrics),
        'informative_fraction':informative>=guard['min_informative_fraction'],
        'parameter_changed':sum(x.get('parameter_change',0.) for x in metrics)>guard['min_parameter_change'],
        'action_changed':any(x.get('action_probe_change',0.)>guard['min_action_change'] for x in metrics),
        'gradient_nonzero':any(x.get('gradient_norm',0.)>0 for x in metrics),
        'kl_controlled':all(x.get('reference_kl',0.)<=guard['max_reference_kl'] for x in metrics),
        'correctness_retained':correct>=max(0.,baseline_correctness-guard['max_correctness_drop']),
        'throughput':sum(x['elapsed_seconds'] for x in metrics)/max(1,sum(x['rollouts'] for x in metrics))
                      <=guard['max_seconds_per_rollout'],
        'grader_reliable':sum(x['infrastructure_failures'] for x in metrics)/max(1,sum(x['rollouts'] for x in metrics))
                           <=guard['max_infrastructure_failure_fraction']}
    checks['measurements']={'informative_fraction':informative,
        'parameter_change':sum(x.get('parameter_change',0.) for x in metrics),
        'action_probe_change':max(x.get('action_probe_change',0.) for x in metrics),
        'max_reference_kl':max(x.get('reference_kl',0.) for x in metrics),
        'functional_correctness':correct,'baseline_correctness':baseline_correctness,
        'seconds_per_rollout':sum(x['elapsed_seconds'] for x in metrics)/max(1,sum(x['rollouts'] for x in metrics)),
        'infrastructure_failure_fraction':sum(x['infrastructure_failures'] for x in metrics)/max(1,sum(x['rollouts'] for x in metrics))}
    return all(value for key,value in checks.items() if key!='measurements'),checks
