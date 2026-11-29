"""Optional cross-dataset detector-only evaluation on generated continuations.
Separate protocol: never mixes these scores into MBPP calibration or selection.
"""
import torch
from .core import write_json, Deadline
from .generate import baseline_sample, green_detect
from grpo_mbpp_rollouts import sample, detect_text, save_record, read_record
from .metrics import summarize,auroc

@torch.inference_mode()
def transfer(run,kind,language,limit):
    from datasets import load_dataset
    if kind=='humaneval':
        dataset=load_dataset('openai/openai_humaneval','openai_humaneval',split='test',revision='7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544')
        if len(dataset)!=164: raise ValueError('HumanEval size mismatch')
    else:
        dataset=load_dataset('bigcode/humanevalpack',language,split='test',revision='9a41762f73a8cb23bb5811b73d5aab164efcf378')
    out=run.out/f'transfer/{kind}_{language}'; methods=['unwatermarked','sft']
    if any((run.out/f'checkpoints/grpo/{name}/state.pt').exists() for name in ('best','latest')): methods.append('trained')
    records=[]; interrupted=False
    for index,row in enumerate(dataset):
        if index>=limit: break
        prompt=row.get('prompt')
        if not isinstance(prompt,str) or not prompt.strip(): raise ValueError('Expected pinned benchmark prompt field')
        pair=[]
        for method in methods:
            try: run.budget.check(90)
            except Deadline: interrupted=True; break
            seed=900000+index*100; path=out/f'{index}_{method}{run.policy_tag() if method=="trained" else ""}.npz'
            if path.exists(): rec,_=read_record(path)
            else:
                import grpo_mbpp_rollouts as old
                old.TOKEN_CAP=run.cfg['grpo']['max_tokens']; old.ENTROPY_THRESHOLD=run.cfg['grpo']['entropy_threshold']
                if method=='unwatermarked': pids,ids,acts,h=baseline_sample(prompt,run.lm,run.tok,run.device,seed,method,run.cfg)
                else: pids,ids,acts,h=sample(prompt,run.lm,run.tok,run.head,run.policy,run.device,seed,fixed_delta=2. if method=='sft' else None)
                text=run.tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                # Score generated text only. This deliberately differs from MBPP extracted-source protocol.
                det=detect_text(text,run.tok,run.head,run.device) if text else {'status':'empty','z_score':None,'scored_tokens':0}
                rec={'task_id':str(row.get('task_id',index)),'method':method,'seed':seed,'completion':text,'token_ids':ids,'prompt_token_ids':pids,'decisions':acts,**det,'passed':None}
                out.mkdir(parents=True,exist_ok=True); save_record(path,rec,h)
            pair.append(rec)
        if interrupted: break
        records.extend(pair)
    controls=[x['z_score'] for x in records if x['method']=='unwatermarked']; summaries=[]
    for method in methods:
        subset=[x for x in records if x['method']==method]
        summaries.append({'method':method,**summarize(subset,None),'auroc_scorable':auroc(controls,[x['z_score'] for x in subset]) if method!='unwatermarked' else None})
    write_json(out/'metrics.json',{'protocol':'generated continuation only; detector-only, no functional grading or transferred threshold','language':language,'requested':min(limit,len(dataset)),'matched':len(records)//len(methods),'full_split':len(dataset),'metrics':summaries})
    if interrupted: raise Deadline('Transfer benchmark time budget reached')
    return len(records)//len(methods)
