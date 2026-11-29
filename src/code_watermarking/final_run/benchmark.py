"""Matched held-out generation, native detection and four-attack assessment."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

from code_watermarking.overnight.generate import phase2_generate
from code_watermarking.phase3.generation import generate_sweet
from code_watermarking.phase3.runtime import assess_record
from .io import atomic_json

ESSENTIAL=('unwatermarked','green_red','sweet_fixed:2','codetracer_latest',
           'sweet_initial','sweet_trained')
OPTIONAL=('sweet_fixed:1','sweet_fixed:3','codetracer_sft')


def arm_policy_hash(arm,policies):
    from .training import policy_hash
    return policy_hash(policies[arm]) if arm in policies else None


def generate_arm(arm,row,seed,context,old_cfg,old_policy,head,policies,*,
                 model_cache=None,variant_cache=None):
    lm,tok,device,grader,cfg,cache,out=context
    if arm.startswith('sweet_fixed:'):
        record,_=generate_sweet(row,lm,tok,device,seed,cfg,fixed_bias=float(arm.split(':')[1]))
    elif arm in ('sweet_initial','sweet_trained') or arm.startswith('ablation_'):
        record,_=generate_sweet(row,lm,tok,device,seed,cfg,policy=policies[arm],action_mode='sampled')
    else:
        method={'codetracer_latest':'latest','codetracer_sft':'sft'}.get(arm,arm)
        record,_=phase2_generate(row,lm,tok,head,old_policy,device,seed,method,
                                 old_cfg,protocol='chat')
    record['method']=arm
    assess_record(record,row,lm,tok,head,device,grader,cfg,cache,
                  model_cache=model_cache,variant_cache=variant_cache)
    return record


def run(rows,context,old_cfg,old_policy,head,policies,budget,cfg,fingerprint,*,arms,progress=None,
        executor=None):
    lm,tok,device,grader,settings,cache,out=context
    seeds=cfg['benchmark']['seeds_per_task'];cohort_path=out/'benchmark/cohort.json'
    if cohort_path.exists():
        prior=json.loads(cohort_path.read_text(encoding='utf-8'))
        if prior['fingerprint']!=fingerprint or prior['arms']!=list(arms):
            raise ValueError('Held-out cohort or methods changed during resume')
        by_id={row['task_id']:row for row in rows}
        chosen=[by_id[task] for task in prior['task_ids']]
        target=len(chosen)
    else:
        target=len(rows)
        expected_seconds=budget.estimate('benchmark_arm',len(arms)*seeds*target,
                                         cfg['default_benchmark_arm_seconds'])
        available=max(0.,budget.stage_remaining('benchmark')-cfg['batch_margin_seconds'])
        if expected_seconds>available:
            target=max(cfg['benchmark']['min_tasks'],int(available/max(1.,
                budget.estimate('benchmark_arm',len(arms)*seeds,cfg['default_benchmark_arm_seconds']))))
        target=min(target,len(rows));chosen=rows[:target]
    cohort={'task_ids':[r['task_id'] for r in chosen],'seed_offset':cfg['benchmark']['seed_offset'],
            'seeds_per_task':seeds,'arms':list(arms),'selection_rule':'seeded MBPP test permutation, first affordable prefix',
            'planned_tasks':target,'fingerprint':fingerprint}
    if cohort_path.exists() and json.loads(cohort_path.read_text(encoding='utf-8'))!=cohort:
        raise ValueError('Held-out cohort changed during resume')
    atomic_json(cohort_path,cohort)
    if executor is not None:
        return _run_parallel(chosen,context,policies,budget,cfg,fingerprint,arms,cohort,progress,executor)
    completed=0;partial=False
    for row in chosen:
        for rollout in range(seeds):
            seed=cfg['benchmark']['seed_offset']+row['task_id']*100+rollout
            for arm in arms:
                path=out/'benchmark/records'/f'{row["task_id"]}_{rollout}_{arm.replace(":","_")}.json'
                current_hash=arm_policy_hash(arm,policies)
                if path.exists():
                    record=json.loads(path.read_text(encoding='utf-8'))
                    if (record.get('task_id'),record.get('method'),record['seed'],
                        record['config_sha256'],record.get('evaluation_policy_sha256'))!=(
                            row['task_id'],arm,seed,fingerprint,current_hash):
                        raise ValueError(f'Stale benchmark record: {path}')
                    completed+=1;continue
                estimate=budget.estimate('benchmark_arm',1,cfg['default_benchmark_arm_seconds'])
                if not budget.allow('benchmark',estimate,margin=cfg['batch_margin_seconds']):
                    partial=True;break
                started=time.monotonic()
                record=generate_arm(arm,row,seed,context,old_cfg,old_policy,head,policies)
                record['config_sha256']=fingerprint;record['evaluation_policy_sha256']=current_hash
                atomic_json(path,record)
                budget.observe('benchmark_arm',time.monotonic()-started)
                completed+=1
                if progress:progress({'completed_records':completed,
                                      'current_task_id':row['task_id'],'current_arm':arm})
            if partial:break
        if partial:break
    return {'status':'partial' if partial or completed!=target*seeds*len(arms) else 'complete',
            'planned_tasks':target,'completed_records':completed,'expected_records':target*seeds*len(arms),
            'arms':list(arms),'cohort':cohort,
            'completed_generation_identifiers':[p.stem for p in sorted((out/'benchmark/records').glob('*.json'))],
            'completed_attack_evaluations':[f'{p.stem}:{attack}' for p in sorted((out/'benchmark/records').glob('*.json'))
                                            for attack in ('ruff','black','comment_removal','variable_renaming')]}


def _run_parallel(chosen,context,policies,budget,cfg,fingerprint,arms,cohort,progress,executor):
    out=context[-1];seeds=cfg['benchmark']['seeds_per_task'];completed=0;partial=False
    for start in range(0,len(chosen),2):
        chunk=chosen[start:start+2]
        tasks=[]
        for offset,row in enumerate(chunk):
            for rollout in range(seeds):
                seed=cfg['benchmark']['seed_offset']+row['task_id']*100+rollout
                for arm in arms:
                    path=out/'benchmark/records'/f'{row["task_id"]}_{rollout}_{arm.replace(":","_")}.json'
                    current_hash=arm_policy_hash(arm,policies)
                    if path.exists():
                        record=json.loads(path.read_text(encoding='utf-8'))
                        if (record.get('task_id'),record.get('method'),record['seed'],
                            record['config_sha256'],record.get('evaluation_policy_sha256'))!=(
                                row['task_id'],arm,seed,fingerprint,current_hash):
                            raise ValueError(f'Stale benchmark record: {path}')
                        completed+=1;continue
                    tasks.append((arm,path,current_hash,{'kind':'benchmark',
                        'job_id':f'benchmark:{row["task_id"]}:{rollout}:{arm}',
                        'task_slot':start+offset,'row':row,'seed':seed,'arm':arm}))
        if not tasks:continue
        estimate=budget.estimate('benchmark_arm',len(tasks),cfg['default_benchmark_arm_seconds'])
        if not budget.allow('benchmark',estimate,margin=cfg['batch_margin_seconds']):
            partial=True;break
        # Baselines share no adaptive policy; each adaptive arm uses one immutable snapshot.
        groups={}
        for arm,path,current_hash,job in tasks:
            key=current_hash or 'baseline'
            groups.setdefault(key,[]).append((arm,path,current_hash,job))
        started=time.monotonic()
        for key,items in groups.items():
            policy=policies[items[0][0]] if key!='baseline' else None
            generated=executor.run_jobs([job for _,_,_,job in items],policy=policy,
                                        policy_sha256=None if policy is None else key)
            for arm,path,current_hash,job in items:
                record,_=generated[job['job_id']]
                if (record['task_id'],record['seed'],record['method'])!=(
                    job['row']['task_id'],job['seed'],arm):
                    raise ValueError('Worker returned mismatched benchmark result')
                if current_hash is not None and record.get('worker_policy_sha256')!=current_hash:
                    raise ValueError('Worker benchmark used a stale adaptive policy')
                record['config_sha256']=fingerprint
                record['evaluation_policy_sha256']=current_hash
                atomic_json(path,record);completed+=1
                if progress:progress({'completed_records':completed,
                    'current_task_id':job['row']['task_id'],'current_arm':arm})
        budget.observe('benchmark_arm',time.monotonic()-started,len(tasks))
    paths=sorted((out/'benchmark/records').glob('*.json'))
    expected=len(chosen)*seeds*len(arms)
    return {'status':'partial' if partial or completed!=expected else 'complete',
        'planned_tasks':len(chosen),'completed_records':completed,'expected_records':expected,
        'arms':list(arms),'cohort':cohort,'worker_performance':executor.report(),
        'completed_generation_identifiers':[p.stem for p in paths],
        'completed_attack_evaluations':[f'{p.stem}:{attack}' for p in paths
            for attack in ('ruff','black','comment_removal','variable_renaming')]}
