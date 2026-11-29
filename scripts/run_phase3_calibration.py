"""Optional separate GPU calibration on two independent 300+ prompt cohorts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from run_phase2 import write_json


def main():
    import yaml
    import torch
    from code_watermarking.phase3.cohorts import load_manifest,verify_independent,prompt_digest
    from code_watermarking.phase3.calibration import fit_threshold,validate_threshold
    from code_watermarking.phase3.evidence import score_source
    from code_watermarking.phase3.generation import generate_sweet
    from code_watermarking.overnight.generate import KEY,phase2_generate
    from code_watermarking.overnight.sft import load_models
    from code_watermarking.overnight.grpo import new_policy
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,default=ROOT/'configs/phase3_calibration.yaml')
    p.add_argument('--archive',type=Path)
    p.add_argument('--calibration',type=Path,required=True)
    p.add_argument('--fpr-validation',type=Path,required=True)
    p.add_argument('--exclude-dataset-manifest',type=Path,required=True)
    p.add_argument('--output',type=Path)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    cfg=yaml.safe_load(a.config.read_text(encoding='utf-8'))
    excluded=json.loads(a.exclude_dataset_manifest.read_text(encoding='utf-8'))
    excluded_ids={('google-research-datasets/mbpp',excluded['revision'],str(r['task_id']))
                  for r in excluded['tasks']}
    excluded_hashes={prompt_digest({'text':r['text'],'entry':r['entry']})
                     for r in excluded['tasks'] if r['entry']}
    calibration=load_manifest(a.calibration)
    validation=load_manifest(a.fpr_validation)
    provenance=verify_independent(calibration,validation,excluded_ids=excluded_ids,
                                  excluded_digests=excluded_hashes)
    archive=a.archive or Path(cfg['checkpoint_archive'])
    out=a.output or Path(cfg['output'])
    if out.exists() and any(out.iterdir()) and not a.resume:
        raise FileExistsError('Calibration output exists; use --resume')
    out.mkdir(parents=True,exist_ok=True)
    provenance.update(calibration_source=str(a.calibration),fpr_validation_source=str(a.fpr_validation),
        calibration_file_sha256=hashlib.sha256(a.calibration.read_bytes()).hexdigest(),
        fpr_validation_file_sha256=hashlib.sha256(a.fpr_validation.read_bytes()).hexdigest())
    marker=out/'cohort_provenance.json'
    if marker.exists() and json.loads(marker.read_text(encoding='utf-8'))!=provenance:
        raise ValueError('Calibration manifest changed during resume')
    write_json(marker,provenance)
    config_marker=out/'config_fingerprint.json'
    config_sha=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    if config_marker.exists() and json.loads(config_marker.read_text(encoding='utf-8'))['sha256']!=config_sha:
        raise ValueError('Calibration settings changed during resume')
    write_json(config_marker,{'sha256':config_sha,'config':cfg})
    with zipfile.ZipFile(archive) as source:
        original=json.loads(source.read('configs/run_config.json'))
        prior=json.loads(source.read('manifests/model.json'))
    lm,tok,head,device,_=load_models(original['config'],out)
    current=json.loads((out/'manifests/model.json').read_text(encoding='utf-8'))
    if (current['revision'],current['tokenizer_sha256'])!=(prior['revision'],prior['tokenizer_sha256']):
        raise ValueError('Model/tokenizer provenance mismatch')
    del head
    torch.cuda.empty_cache()
    old_policy=new_policy(lm.config.hidden_size,device)
    old_cfg=original['config']
    old_cfg['grpo']['max_tokens']=cfg['max_new_tokens']
    old_cfg['grpo']['entropy_threshold']=cfg['entropy_threshold']
    started=time.monotonic();budget=cfg['runtime_budget_minutes']*60;timed_out=False
    for split,rows in (('calibration',calibration[0]),('fpr_validation',validation[0])):
        for index,spec in enumerate(rows):
            task_id=(1000000 if split=='calibration' else 2000000)+index
            row={'task_id':task_id,'text':spec['text'],'entry':spec['entry']}
            methods=['unwatermarked'] if split=='calibration' else ['unwatermarked',*[f'sweet_fixed:{bias:g}' for bias in cfg['fixed_biases']]]
            for method in methods:
                if time.monotonic()-started>budget-300:
                    timed_out=True;break
                seed=cfg['seed_offset']+task_id*100
                path=out/'records'/f'{split}_{index}_{method.replace(":","_")}.json'
                if path.exists() and a.resume:
                    cached=json.loads(path.read_text(encoding='utf-8'))
                    if (cached.get('split'),cached.get('source_id'),cached.get('source_dataset'),
                        cached.get('method'),cached.get('prompt_sha256')) != (
                        split,spec['source_id'],spec['source_dataset'],method,prompt_digest(spec)):
                        raise ValueError(f'Stale calibration record: {path}')
                    continue
                if method=='unwatermarked':
                    record,_=phase2_generate(row,lm,tok,None,old_policy,device,seed,
                        'unwatermarked',old_cfg,protocol='chat')
                else:
                    record,_=generate_sweet(row,lm,tok,device,seed,cfg,
                        fixed_bias=float(method.split(':')[1]))
                record['split']=split;record['source_id']=spec['source_id']
                record['source_dataset']=spec['source_dataset']
                record['prompt_sha256']=prompt_digest(spec)
                record['cohort_index']=index
                score=score_source(record['source'],tok,lm,device,mode='sweet',key=KEY,
                    entropy_threshold=cfg['entropy_threshold'],fraction=cfg['green_fraction'])
                record['score']=score
                write_json(path,record)
                print('calibration',split,index,method,flush=True)
            if timed_out:break
        if timed_out:break
    if not timed_out:
        saved=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((out/'records').glob('*.json'))]
        lookup={(r['split'],r['cohort_index'],r['method']):r for r in saved}
        cal=[lookup[('calibration',i,'unwatermarked')]['score']['adjusted_evidence']
             for i in range(len(calibration[0]))]
        fitted=fit_threshold(cal,cfg['target_fpr'])
        ctl=[lookup[('fpr_validation',i,'unwatermarked')]['score']['adjusted_evidence']
             for i in range(len(validation[0]))]
        validated={}
        for bias in cfg['fixed_biases']:
            positive=[lookup[('fpr_validation',i,f'sweet_fixed:{bias:g}')]['score']['adjusted_evidence']
                      for i in range(len(validation[0]))]
            validated[f'sweet_fixed:{bias:g}']=validate_threshold(ctl,positive,fitted['threshold'])
        write_json(out/'calibration_results.json',{'provenance':provenance,
            'adjusted_evidence_threshold':fitted,'held_out_validation':validated,
            'interpretation':'Empirical source-only score; not guaranteed normal under the null.'})
    write_json(out/'status.json',{'status':'partial' if timed_out else 'complete',
        'seconds':time.monotonic()-started,'final_test_used':False})


if __name__=='__main__':main()
