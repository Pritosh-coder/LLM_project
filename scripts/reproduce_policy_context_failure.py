"""Manual Kaggle GPU reproduction of pilot task 698, candidate 5."""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import traceback
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def checkpoint(archive,name):
    import torch
    with zipfile.ZipFile(archive) as packed:
        manifest=json.loads(packed.read('export_manifest.json'))
        path=f'checkpoints/{name}/state.pt'
        raw=packed.read(path)
        if len(raw)!=manifest[path]['bytes'] or hashlib.sha256(raw).hexdigest()!=manifest[path]['sha256']:
            raise ValueError('Checkpoint archive hash mismatch')
    return torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False)


def main():
    import torch,yaml
    from code_watermarking.overnight.core import prepare
    from code_watermarking.overnight.sft import load_models
    from code_watermarking.final_run import preflight,training
    from code_watermarking.final_run.workers import _json_safe
    from code_watermarking.phase3.generation import generate_sweet
    from code_watermarking.phase3.policy import SweetStrengthPolicy,PolicyContextError
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=ROOT/'configs/final_8h.yaml')
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--feasibility-dir',type=Path,required=True)
    parser.add_argument('--checkpoint-zip',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('/kaggle/working/context_reproduction'))
    parser.add_argument('--task-id',type=int,default=698)
    parser.add_argument('--candidate',type=int,default=5)
    parser.add_argument('--policy',choices=('initial','pilot/latest'),default='pilot/latest')
    parser.add_argument('--numerics',choices=('legacy','corrected','both'),default='both')
    args=parser.parse_args()
    cfg=yaml.safe_load(args.config.read_text(encoding='utf-8'))
    args.output.mkdir(parents=True,exist_ok=True)
    _,_,source,_=preflight.run(cfg,args.archive,args.feasibility_dir,args.output)
    old_cfg=copy.deepcopy(source['config']['config'])
    old_cfg['grpo'].update(max_tokens=cfg['max_new_tokens'],entropy_threshold=cfg['entropy_threshold'])
    rows=prepare(old_cfg,args.output,include_test=False)['train']
    dataset=json.loads((args.output/'manifests/dataset.json').read_text(encoding='utf-8'))
    if dataset['revision']!='4bb6404fdc6cacfda99d4ac4205087b89d32030c':
        raise ValueError('Pinned MBPP dataset revision mismatch')
    row=next((item for item in rows if item['task_id']==args.task_id),None)
    if row is None:raise ValueError('Target task is absent from the training split')
    lm,tok,_,device,_=load_models(old_cfg,args.output)
    if source['model']['revision']!='6d857a7e2ea67aa49af9deb80bad1eb460246b9d':
        raise ValueError('Pinned OpenCoder revision mismatch')
    policy=SweetStrengthPolicy(lm.config.hidden_size,device=device).eval()
    state=checkpoint(args.checkpoint_zip,args.policy)
    policy.load_state_dict(state['model'])
    policy_hash=training.policy_hash(policy)
    if policy_hash!=state['policy_sha256']:raise ValueError('Checkpoint policy hash mismatch')
    seed=cfg['pilot']['seed_offset']+args.task_id*100+args.candidate
    modes=('legacy','corrected') if args.numerics=='both' else (args.numerics,)
    for mode in modes:
        trace=[]
        result={'task_id':args.task_id,'candidate':args.candidate,'seed':seed,
                'policy':args.policy,'policy_sha256':policy_hash,'numerics':mode,
                'model_revision':source['model']['revision'],
                'dataset_revision':'4bb6404fdc6cacfda99d4ac4205087b89d32030c'}
        try:
            record,features=generate_sweet(row,lm,tok,device,seed,cfg,policy=policy,
                numerics=mode,diagnostics_sink=trace,
                diagnostics_context={'stage':'pilot','batch':1,'candidate_index':args.candidate,
                    'behavior_policy_sha256':policy_hash})
            result.update(status='passed',generated_tokens=record['generated_token_count'],
                          decisions=len(record['decisions']),feature_dtype=str(features.dtype))
        except PolicyContextError as error:
            result.update(status='context_failure',diagnostics=error.diagnostics,
                          traceback=traceback.format_exc())
        except Exception:
            result.update(status='other_failure',traceback=traceback.format_exc())
        result['token_diagnostics']=trace
        target=args.output/f'reproduction_{args.policy.replace("/","_")}_{mode}.json'
        result=_json_safe(result)
        target.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
        print(json.dumps({key:value for key,value in result.items() if key!='token_diagnostics'}),
              flush=True)
    if args.numerics=='both':
        print('A different result does not by itself prove identical GPU/RNG replay.',flush=True)


if __name__=='__main__':main()
