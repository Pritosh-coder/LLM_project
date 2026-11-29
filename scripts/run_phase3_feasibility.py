"""Matched, resumable adaptive SWEET feasibility experiment; no training."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from run_phase2 import bootstrap,write_json

METHODS=('unwatermarked','green_red','sweet_fixed:1','sweet_fixed:2',
         'sweet_fixed:3','sweet_fixed:4','sweet_adaptive','codetracer_fixed:2',
         'codetracer_latest')


def config_hash(settings):
    return hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()


def main():
    import yaml
    from code_watermarking.overnight.core import prepare,load_state,seed_all
    from code_watermarking.overnight.sft import load_models
    from code_watermarking.overnight.grpo import new_policy
    from code_watermarking.overnight.grading import Grader
    from code_watermarking.overnight.generate import phase2_generate
    from code_watermarking.phase3.generation import generate_sweet
    from code_watermarking.phase3.policy import SweetStrengthPolicy
    from code_watermarking.phase3.runtime import assess_record
    from code_watermarking.phase3.evaluation import summarize
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,default=ROOT/'configs/phase3_feasibility.yaml')
    p.add_argument('--archive',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    settings=yaml.safe_load(args.config.read_text(encoding='utf-8'))
    archive=args.archive or Path(settings['checkpoint_archive'])
    out=Path(args.output or settings['output'])
    if settings['context_width']!=2 or settings['green_fraction']!=.5:
        raise ValueError('Phase 3 keeps the historical width-two, half-vocabulary key protocol fixed')
    if args.dry_run:
        from audit_checkpoints import audit
        checked=audit(archive,verify_large=False)
        print(json.dumps({'checkpoint_status':checked['status'],'arms':list(METHODS),
            'distinct_development_tasks':settings['development_tasks'],
            'seeds_per_task':settings['seeds_per_task'],'test_split_used':False},indent=2))
        return
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise FileExistsError('Use --resume or a new Phase 3 output directory')
    out.mkdir(parents=True,exist_ok=True)
    marker=out/'config_fingerprint.json';fingerprint=config_hash(settings)
    if marker.exists() and json.loads(marker.read_text(encoding='utf-8'))['sha256']!=fingerprint:
        raise ValueError('Phase 3 configuration changed during resume')
    write_json(marker,{'sha256':fingerprint,'config':settings})
    started=time.monotonic();budget=settings['runtime_budget_minutes']*60
    manifest=bootstrap(archive,out);old_cfg=manifest['config'];seed_all(old_cfg['seed'])
    splits=prepare(old_cfg,out,include_test=False)
    grader=Grader(backend='wasi')
    if not grader.probe():raise RuntimeError(f'WASI grading unavailable: {grader.reason}')
    write_json(out/'grader_provenance.json',{'backend':grader.backend,'probe':grader.reason,
        'fuel':__import__('code_watermarking.overnight.wasi_backend',fromlist=['FUEL']).FUEL})
    lm,tok,head,device,_=load_models(old_cfg,out)
    with zipfile.ZipFile(archive) as source:
        prior=json.loads(source.read('manifests/model.json'))
    current=json.loads((out/'manifests/model.json').read_text(encoding='utf-8'))
    if (prior['revision'],prior['tokenizer_sha256'])!=(current['revision'],current['tokenizer_sha256']):
        raise ValueError('Model/tokenizer provenance changed')
    head.load_state_dict(load_state(out/'checkpoints/sft/best/state.pt',manifest['fingerprint'])['model'])
    head.eval().requires_grad_(False)
    old_policy=new_policy(lm.config.hidden_size,device)
    old_policy.load_state_dict(load_state(out/'checkpoints/grpo/latest/state.pt',manifest['fingerprint'])['model'])
    adaptive=SweetStrengthPolicy(lm.config.hidden_size,device=device).eval()
    with (out/'checkpoints/grpo/latest/state.pt').open('rb') as f:
        latest_sha=hashlib.file_digest(f,'sha256').hexdigest()
    cohort=[]
    for row in splits['validation'][settings['development_offset']:]:
        if row.get('entry') and row.get('host_tests') and grader.canonical_ok(row):
            cohort.append(row)
        if len(cohort)>=settings['development_tasks']:break
    if len(cohort)<settings['development_tasks']:
        raise RuntimeError('Too few canonical-compatible non-test development tasks')
    ids=[row['task_id'] for row in cohort]
    write_json(out/'development_cohort.json',{'task_ids':ids,'dataset_revision':
        '4bb6404fdc6cacfda99d4ac4205087b89d32030c','split':'validation',
        'offset':settings['development_offset'],'final_test_used':False})
    old_cfg['grpo']['max_tokens']=settings['max_new_tokens']
    old_cfg['grpo']['entropy_threshold']=settings['entropy_threshold']
    cache={};timed_out=False
    for row in cohort:
        for rollout in range(settings['seeds_per_task']):
            seed=settings['seed_offset']+row['task_id']*100+rollout
            for method in METHODS:
                if time.monotonic()-started>budget-300:
                    timed_out=True;break
                name=f'{row["task_id"]}_{rollout}_{method.replace(":","_")}.json'
                path=out/'records'/name
                if path.exists():
                    if not args.resume:raise FileExistsError(path)
                    cached=json.loads(path.read_text(encoding='utf-8'))
                    if (cached['task_id'],cached['seed'],cached['method'],cached['config_sha256'])!=(
                        row['task_id'],seed,method,fingerprint):
                        raise ValueError(f'Stale feasibility record: {path}')
                    if method=='codetracer_latest' and cached.get('checkpoint_sha256')!=latest_sha:
                        raise ValueError(f'Cached record uses a different GRPO checkpoint: {path}')
                    continue
                if method.startswith('sweet_fixed:'):
                    record,_=generate_sweet(row,lm,tok,device,seed,settings,
                        fixed_bias=float(method.split(':')[1]))
                elif method=='sweet_adaptive':
                    record,_=generate_sweet(row,lm,tok,device,seed,settings,policy=adaptive)
                else:
                    sampled='fixed:2' if method=='codetracer_fixed:2' else 'latest' if method=='codetracer_latest' else method
                    record,_=phase2_generate(row,lm,tok,head,old_policy,device,seed,sampled,
                        old_cfg,protocol='chat')
                    record['method']=method
                record['config_sha256']=fingerprint
                record['checkpoint_sha256']=latest_sha if method=='codetracer_latest' else None
                assess_record(record,row,lm,tok,head,device,grader,settings,cache)
                write_json(path,record)
                print('feasibility',row['task_id'],rollout,method,record['stopping_reason'],flush=True)
            if timed_out:break
        if timed_out:break
    records=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((out/'records').glob('*.json'))]
    if records:
        write_json(out/'feasibility_summary.json',summarize(records,settings['reward']))
    expected=len(cohort)*settings['seeds_per_task']*len(METHODS)
    write_json(out/'status.json',{'status':'partial' if timed_out or len(records)!=expected else 'complete',
        'records':len(records),'expected_records':len(cohort)*settings['seeds_per_task']*len(METHODS),
        'seconds':time.monotonic()-started,'test_split_used':False})
    print('Phase 3 feasibility:',out)


if __name__=='__main__':main()
