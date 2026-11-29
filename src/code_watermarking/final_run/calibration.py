"""Disjoint empirical calibration using one unwatermarked generation per prompt."""
from __future__ import annotations

import json
from pathlib import Path
import time

from code_watermarking.overnight.generate import KEY,phase2_generate
from code_watermarking.phase3.cohorts import load_manifest,verify_independent,prompt_digest
from code_watermarking.phase3.evidence import score_source
from code_watermarking.phase3.calibration import fit_threshold,validate_threshold
from code_watermarking.phase3.evaluation import wilson
from .io import atomic_json,file_hash

DETECTORS=('sweet','green_red','codetracer')
FIELDS=('raw_z','adjusted_evidence')


def validate_cohorts(calibration_path,validation_path,mbpp_manifest):
    cal=load_manifest(Path(calibration_path));val=load_manifest(Path(validation_path))
    manifest=json.loads(Path(mbpp_manifest).read_text(encoding='utf-8'))
    excluded={prompt_digest(row) for row in manifest['tasks'] if row.get('entry')}
    provenance=verify_independent(cal,val,excluded_digests=excluded)
    # Reject duplicates across cohorts and every MBPP split before fitting thresholds.
    from difflib import SequenceMatcher
    from datasets import load_dataset
    from code_watermarking.overnight.core import DATA_REV
    test_prompts=list(load_dataset('google-research-datasets/mbpp','full',split='test',revision=DATA_REV))
    known=[' '.join(row['text'].lower().split()) for row in [*manifest['tasks'],*test_prompts]]
    external=[('calibration',row) for row in cal[0]]+[('validation',row) for row in val[0]]
    for i,(group,row) in enumerate(external):
        text=' '.join(row['text'].lower().split())
        candidates=known+[ ' '.join(other['text'].lower().split()) for other_group,other in external[i+1:]
                           if other_group!=group]
        for candidate in candidates:
            if len(text)<30 or len(candidate)<30:continue
            if min(len(text),len(candidate))/max(len(text),len(candidate))<.96:continue
            if SequenceMatcher(None,text,candidate,autojunk=False).ratio()>=.96:
                raise ValueError('Near-duplicate calibration/development prompt')
    provenance.update(calibration_path=str(calibration_path),validation_path=str(validation_path),
                      calibration_file_sha256=file_hash(calibration_path),
                      validation_file_sha256=file_hash(validation_path),
                      mbpp_manifest_sha256=file_hash(mbpp_manifest))
    return cal[0],val[0],provenance


def threshold_from_controls(values,target_fpr):
    if len(values)>=300:return {**fit_threshold(values,target_fpr),'verified_control_count':True}
    scored=sorted((x for x in values if x is not None),reverse=True)
    if not scored:return {'threshold':None,'verified_control_count':False,'n_prompts':len(values)}
    rank=min(int(target_fpr*len(values)),len(scored)-1)
    threshold=scored[rank]
    return {'threshold':threshold,'target_fpr':target_fpr,'n_prompts':len(values),
            'verified_control_count':False,'decision':'strict_gt',
            'calibration_fpr':sum(x>threshold for x in scored)/len(values),
            'note':'Provisional threshold; fewer than 300 independent prompts'}


def run(cal_rows,val_rows,provenance,context,old_cfg,old_policy,head,budget,cfg,fingerprint,
        *,calibration_available=True,progress=None,executor=None):
    lm,tok,device,grader,settings,cache,out=context
    directory=out/'calibration';directory.mkdir(parents=True,exist_ok=True)
    provenance_path=directory/'cohort_provenance.json'
    if provenance_path.exists() and json.loads(provenance_path.read_text(encoding='utf-8'))!=provenance:
        raise ValueError('Calibration cohort provenance changed during resume')
    atomic_json(provenance_path,provenance)
    limits={'calibration':len(cal_rows),'fpr_validation':len(val_rows)}
    records={}
    for split,rows in (('calibration',cal_rows),('fpr_validation',val_rows)):
        for index,spec in enumerate(rows):
            remaining=len(rows)-index
            estimate=budget.estimate('calibration_control',1,cfg['default_control_seconds'])
            # Give each cohort half of its stage budget until the first cohort is complete.
            if split=='calibration' and index==0:
                half=budget.stage_remaining('calibration')/2
            path=directory/'records'/f'{split}_{index}.json'
            if path.exists():
                record=json.loads(path.read_text(encoding='utf-8'))
                if record['prompt_sha256']!=prompt_digest(spec) or record['config_sha256']!=fingerprint:
                    raise ValueError('Stale calibration record')
            else:
                if split=='calibration' and estimate*(index+1)>half and index>=cfg['calibration']['minimum_provisional']:
                    break
                if not budget.allow('calibration',estimate,margin=cfg['batch_margin_seconds']):break
                started=time.monotonic()
                row={'task_id':1_000_000+index+(0 if split=='calibration' else 1_000_000),
                     'text':spec['text'],'entry':spec['entry']}
                seed=cfg['calibration']['seed_offset']+row['task_id']*100
                if executor is None:
                    record,_=phase2_generate(row,lm,tok,None,old_policy,device,seed,
                                              'unwatermarked',old_cfg,protocol='chat')
                else:
                    job={'kind':'calibration','job_id':f'calibration:{split}:{index}',
                         'task_slot':index,'row':row,'seed':seed}
                    record,_=executor.run_jobs([job])[job['job_id']]
                record['prompt_sha256']=prompt_digest(spec)
                record['config_sha256']=fingerprint
                record['source_id']=spec['source_id'];record['source_dataset']=spec['source_dataset']
                if executor is None:
                    record['scores']={}
                    for detector in DETECTORS:
                        kwargs={'mode':detector,'entropy_threshold':settings['entropy_threshold'],
                                'fraction':settings['green_fraction']}
                        if detector=='codetracer':kwargs.update(head=head,switch_threshold=settings['codetracer_switch_threshold'])
                        else:kwargs['key']=KEY
                        record['scores'][detector]=score_source(record['source'],tok,lm,device,**kwargs)
                atomic_json(path,record)
                budget.observe('calibration_control',time.monotonic()-started)
            records[(split,index)]=record
            if progress:progress({'split':split,'completed_control_records':len(records)})
    thresholds={};validation={}
    for detector in DETECTORS:
        thresholds[detector]={};validation[detector]={}
        for field in FIELDS:
            controls=[records[('calibration',i)]['scores'][detector][field]
                      for i in range(len(cal_rows)) if ('calibration',i) in records]
            heldout=[records[('fpr_validation',i)]['scores'][detector][field]
                     for i in range(len(val_rows)) if ('fpr_validation',i) in records]
            info=threshold_from_controls(controls,cfg['calibration']['target_fpr'])
            thresholds[detector][field]=info
            threshold=info['threshold']
            fp=sum(x is not None and threshold is not None and x>threshold for x in heldout)
            validation[detector][field]={'n_distinct_prompts':len(heldout),'false_positives':fp,
                'empirical_fpr':fp/len(heldout) if heldout else None,
                'fpr_ci95':wilson(fp,len(heldout)),
                'coverage':sum(x is not None for x in heldout)/len(heldout) if heldout else None,
                'verified_1pct_claim_eligible':len(controls)>=300 and len(heldout)>=300}
    result={'thresholds':thresholds,'false_positive_validation':validation,
            'provenance':provenance,'calibration_count':sum(('calibration',i) in records for i in range(len(cal_rows))),
            'validation_count':sum(('fpr_validation',i) in records for i in range(len(val_rows))),
            'complete':len(records)==len(cal_rows)+len(val_rows),
            'sample_dependence':'one unwatermarked generation per distinct prompt; cohorts disjoint by ID and near-duplicate screen',
            'detector_config':{'entropy_threshold':settings['entropy_threshold'],
                               'codetracer_switch_threshold':settings['codetracer_switch_threshold'],
                               'green_fraction':settings['green_fraction'],
                               'score_protocol':'retokenized extracted source only'}}
    atomic_json(directory/'detector_thresholds.json',result)
    return result
