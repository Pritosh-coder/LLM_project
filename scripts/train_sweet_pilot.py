"""Manual, gated, resumable 20-task adaptive SWEET GRPO pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from run_phase2 import write_json


def policy_sha(policy):
    return hashlib.sha256(b''.join(t.detach().cpu().numpy().tobytes()
        for t in policy.state_dict().values())).hexdigest()


def select_checkpoint(batch_index,selection,policy,lm,tok,device,grader,settings,
                      cache,out,latest,best,fingerprint):
    from code_watermarking.overnight.core import load_state,save_state
    from code_watermarking.training.selection import should_select
    from code_watermarking.phase3.generation import generate_sweet
    from code_watermarking.phase3.runtime import assess_record
    from code_watermarking.phase3.reward import reward
    from grpo_mbpp_rollouts import save_record,read_record
    values=[];components=[];coverage=[]
    for row in selection:
        seed=92000000+row['task_id']*100
        path=out/f'selection/batch{batch_index:02d}/{row["task_id"]}.npz'
        if path.exists():
            record,_=read_record(path)
            if record.get('selection_policy_sha256')!=policy_sha(policy):
                raise ValueError('Stale validation rollout')
        else:
            record,features=generate_sweet(row,lm,tok,device,seed,settings,
                                           policy=policy,action_mode='mean')
            record['selection_policy_sha256']=policy_sha(policy)
            assess_record(record,row,lm,tok,None,device,grader,settings,cache)
            ev=record['evaluations']['sweet']
            original_score={**ev['original']['score'],'passed':ev['original']['passed'],
                            'generated_token_count':record['generated_token_count']}
            attack_scores={name:{**x['score'],'passed':x['passed']}
                           for name,x in ev['attacks'].items()}
            record.update(reward(original_score,attack_scores,settings['reward']))
            path.parent.mkdir(parents=True,exist_ok=True)
            save_record(path,record,features)
        values.append(record['reward']);components.append(record)
        coverage.append(record['evaluations']['sweet']['original']['score']['adjusted_evidence'] is not None)
    selection_metrics={'cursor':batch_index+1,'mean_reward':sum(values)/len(values),
        'coverage':sum(coverage)/len(coverage),'correctness':sum(float(x['correctness']) for x in components)/len(components),
        'detectability':sum(x['detectability'] for x in components)/len(components),
        'robustness':sum(x['robustness'] for x in components)/len(components),
        'policy_sha256':policy_sha(policy),'n':len(selection)}
    incumbent=load_state(best,fingerprint).get('selection_metrics') if best.exists() else None
    if should_select(selection_metrics,incumbent):
        state=load_state(latest,fingerprint)
        state['selection_metrics']=selection_metrics
        save_state(best,state)
        selection_metrics['selected']=True
    else:selection_metrics['selected']=False
    history_path=out/'selection_history.jsonl'
    with history_path.open('a',encoding='utf-8') as f:
        f.write(json.dumps(selection_metrics)+'\n')
    return selection_metrics


def main():
    import torch
    import yaml
    from code_watermarking.overnight.core import prepare,save_state,load_state,rng_state,restore_rng,seed_all
    from code_watermarking.overnight.sft import load_models
    from code_watermarking.overnight.grading import Grader
    from code_watermarking.phase3.generation import generate_sweet
    from code_watermarking.phase3.runtime import assess_record
    from code_watermarking.phase3.reward import reward
    from code_watermarking.phase3.policy import SweetStrengthPolicy,update
    from grpo_mbpp_rollouts import save_record,read_record
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,default=ROOT/'configs/phase3_pilot.yaml')
    p.add_argument('--archive',type=Path)
    p.add_argument('--feasibility-dir',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    settings=yaml.safe_load(a.config.read_text(encoding='utf-8'))
    if settings['context_width']!=2 or settings['green_fraction']!=.5:
        raise ValueError('Pilot must retain the fixed keyed green-set protocol')
    feasibility_dir=a.feasibility_dir or Path(settings['feasibility_dir'])
    summary_path=feasibility_dir/'feasibility_summary.json'
    status_path=feasibility_dir/'status.json'
    feasibility=json.loads(summary_path.read_text(encoding='utf-8'))
    status=json.loads(status_path.read_text(encoding='utf-8'))
    if status['status']!='complete' or not feasibility['feasibility_gate']['pilot_allowed_by_predefined_screen']:
        raise RuntimeError('Feasibility screen did not establish a learnable SWEET signal; pilot blocked')
    feasibility_sha=hashlib.sha256(summary_path.read_bytes()).hexdigest()
    archive=a.archive or Path(settings['checkpoint_archive'])
    out=a.output or Path(settings['output'])
    if out.exists() and any(out.iterdir()) and not a.resume:
        raise FileExistsError('Independent pilot output exists; use --resume')
    out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        prior=json.loads(source.read('manifests/model.json'))
        original=json.loads(source.read('configs/run_config.json'))
    fingerprint=hashlib.sha256(json.dumps({'settings':settings,'feasibility_sha256':feasibility_sha,
        'model':prior,'dataset_revision':'4bb6404fdc6cacfda99d4ac4205087b89d32030c'},
        sort_keys=True).encode()).hexdigest()
    config_path=out/'config_fingerprint.json'
    if config_path.exists() and json.loads(config_path.read_text(encoding='utf-8'))['sha256']!=fingerprint:
        raise ValueError('Pilot configuration or feasibility evidence changed during resume')
    write_json(config_path,{'sha256':fingerprint,'settings':settings,
                            'feasibility_sha256':feasibility_sha})
    start=time.monotonic(); budget=settings['runtime_budget_minutes']*60
    seed_all(settings['seed'])
    splits=prepare(original['config'],out,include_test=False)
    grader=Grader(backend='wasi')
    if not grader.probe():raise RuntimeError(f'WASI grading unavailable: {grader.reason}')
    write_json(out/'grader_provenance.json',{'backend':grader.backend,'probe':grader.reason,
        'fuel':__import__('code_watermarking.overnight.wasi_backend',fromlist=['FUEL']).FUEL})
    lm,tok,head,device,_=load_models(original['config'],out)
    current=json.loads((out/'manifests/model.json').read_text(encoding='utf-8'))
    if (current['revision'],current['tokenizer_sha256'])!=(prior['revision'],prior['tokenizer_sha256']):
        raise ValueError('Pinned model/tokenizer provenance mismatch')
    del head
    torch.cuda.empty_cache()
    train_pool=list(splits['train']);random.Random(settings['seed']).shuffle(train_pool)
    def verified(rows,count):
        result=[]
        for row in rows:
            if row.get('entry') and row.get('host_tests') and grader.canonical_ok(row):
                result.append(row)
            if len(result)>=count:break
        if len(result)<count:raise RuntimeError('Insufficient canonical-compatible tasks')
        return result
    train=verified(train_pool,settings['train_tasks'])
    feasibility_ids=set(json.loads((feasibility_dir/'development_cohort.json').read_text(encoding='utf-8'))['task_ids'])
    selection=verified([r for r in splits['validation'][8:60] if r['task_id'] not in feasibility_ids],
                       settings['selection_tasks'])
    write_json(out/'cohort.json',{'train_task_ids':[r['task_id'] for r in train],
        'selection_task_ids':[r['task_id'] for r in selection],
        'train_split':'MBPP train','selection_split':'MBPP validation tail before calibration',
        'final_test_used':False})
    policy=SweetStrengthPolicy(lm.config.hidden_size,device=device)
    optimizer=torch.optim.Adam(policy.parameters(),lr=settings['lr'])
    latest=out/'checkpoints/sweet/latest/state.pt'
    best=out/'checkpoints/sweet/best/state.pt'
    cursor=0;history=[]
    if a.resume and latest.exists():
        state=load_state(latest,fingerprint)
        policy.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        restore_rng(state);cursor=state['cursor'];history=state['history']
    batches=[train[i:i+settings['batch_tasks']] for i in range(0,len(train),settings['batch_tasks'])]
    cache={};timed_out=False
    selection_history_path=out/'selection_history.jsonl'
    selected_cursors=({json.loads(line)['cursor'] for line in
                       selection_history_path.read_text(encoding='utf-8').splitlines()}
                      if selection_history_path.exists() else set())
    if cursor and cursor not in selected_cursors:
        select_checkpoint(cursor-1,selection,policy,lm,tok,device,grader,settings,
                          cache,out,latest,best,fingerprint)
    for batch_index,rows in enumerate(batches):
        if batch_index<cursor:continue
        if time.monotonic()-start>budget-300:
            timed_out=True;break
        behavior_sha=policy_sha(policy)
        groups=[]
        for row in rows:
            group=[]
            for rollout in range(settings['group_size']):
                if time.monotonic()-start>budget-300:
                    timed_out=True;break
                seed=settings['seed_offset']+batch_index*100000+row['task_id']*100+rollout
                path=out/f'rollouts/batch{batch_index:02d}/{row["task_id"]}_{rollout}.npz'
                if path.exists():
                    record,features=read_record(path)
                    if (record['seed'],record['behavior_policy_sha256'])!=(seed,behavior_sha):
                        raise ValueError(f'Stale pilot rollout: {path}')
                else:
                    record,features=generate_sweet(row,lm,tok,device,seed,settings,policy=policy)
                    record['behavior_policy_sha256']=behavior_sha
                    assess_record(record,row,lm,tok,None,device,grader,settings,cache)
                    ev=record['evaluations']['sweet']
                    original_score={**ev['original']['score'],'passed':ev['original']['passed'],
                                    'generated_token_count':record['generated_token_count']}
                    attack_scores={name:{**x['score'],'passed':x['passed']}
                                   for name,x in ev['attacks'].items()}
                    record.update(reward(original_score,attack_scores,settings['reward']))
                    path.parent.mkdir(parents=True,exist_ok=True)
                    save_record(path,record,features)
                group.append((record,features))
            if timed_out:break
            groups.append(group)
        if timed_out:break
        metrics=update(policy,optimizer,groups,settings)
        metrics.update(batch=batch_index,cursor=batch_index+1,
                       mean_strength=mean_strength(groups))
        history.append(metrics)
        save_state(latest,{'fingerprint':fingerprint,'model':policy.state_dict(),
            'optimizer':optimizer.state_dict(),'cursor':batch_index+1,'history':history,**rng_state()})
        write_json(out/'training_history.json',history)
        selection_metrics=select_checkpoint(batch_index,selection,policy,lm,tok,device,
            grader,settings,cache,out,latest,best,fingerprint)
        print('pilot batch',batch_index,metrics,selection_metrics,flush=True)
    write_json(out/'status.json',{'status':'partial' if timed_out else 'complete',
        'completed_batches':len(history),'expected_batches':len(batches),
        'seconds':time.monotonic()-start,'test_split_used':False})
    print('SWEET pilot artifacts:',out)


def mean_strength(groups):
    values=[x['delta'] for group in groups for record,_ in group for x in record['decisions']]
    return sum(values)/len(values) if values else None


if __name__=='__main__':main()
