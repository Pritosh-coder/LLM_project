"""Pinned CodeModel, upstream CE + weighted entropy-switch objective, MBPP task splits."""
import ast
import hashlib
import logging
import math
import urllib.request
from typing import Any, Dict
import torch
from torch import nn
from torch.nn import functional as F
from .core import MODEL, REVISION, UPSTREAM, Deadline, prompt, save_state, load_state, rng_state, restore_rng, append, write_json


def load_models(cfg, out, *, device_index=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import snapshot_download
    if not torch.cuda.is_available(): raise RuntimeError('Enable a Kaggle GPU accelerator')
    chosen=(max(range(torch.cuda.device_count()),key=lambda i:torch.cuda.mem_get_info(i)[0])
            if device_index is None else int(device_index))
    if not 0<=chosen<torch.cuda.device_count():raise ValueError('Unavailable CUDA device index')
    device = torch.device('cuda', chosen)
    precision = torch.bfloat16 if torch.cuda.get_device_capability(device)[0]>=8 and torch.cuda.is_bf16_supported() else torch.float16
    if cfg.get('precision') in ('fp16','bf16','fp32'): precision = {'fp16':torch.float16,'bf16':torch.bfloat16,'fp32':torch.float32}[cfg['precision']]
    path = snapshot_download(MODEL, revision=REVISION, allow_patterns=['*.json','*.safetensors','*.model','*.txt','tokenization_inflm.py'])
    from pathlib import Path
    custom = Path(path)/'tokenization_inflm.py'
    if not custom.is_file(): raise RuntimeError('Missing pinned tokenizer implementation')
    if not cfg.get('allow_pinned_tokenizer_code'): raise RuntimeError('Review pinned tokenizer source, then enable allow_pinned_tokenizer_code')
    write_json(out/'manifests/model.json',{'model':MODEL,'revision':REVISION,'tokenizer_sha256':hashlib.sha256(custom.read_bytes()).hexdigest(),'precision':str(precision),'gpu':torch.cuda.get_device_name(device),'torch':str(torch.__version__)})
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True, local_files_only=True)
    lm = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, trust_remote_code=False, use_safetensors=True, torch_dtype=precision, local_files_only=True).to(device).eval().requires_grad_(False)
    if (lm.config.hidden_size,lm.config.vocab_size)!=(2240,96640): raise ValueError('Unexpected model dimensions')
    url=f'https://raw.githubusercontent.com/TimeLovercc/CodeTracer/{UPSTREAM}/src/watermark/models.py'
    with urllib.request.urlopen(url,timeout=60) as response: source=response.read()
    if hashlib.sha1(f'blob {len(source)}\0'.encode()+source).hexdigest()!='94808b424a751bed8cc638531becede3ba49e485': raise ValueError('CodeModel source hash mismatch')
    node=next(n for n in ast.parse(source).body if getattr(n,'name','')=='CodeModel')
    ns=dict(torch=torch,nn=nn,Any=Any,Dict=Dict,logger=logging.getLogger('codetracer'))
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<verified CodeModel>','exec'),ns)
    head=ns['CodeModel']({'vocab_size':96640}).to(device)
    return lm,tok,head,device,precision


def sft_loss(output, target, entropy):
    ce=F.cross_entropy(output['logits'].float(),target,label_smoothing=.1)
    active=(entropy>=1.2).float()
    sw=F.binary_cross_entropy_with_logits(output['switch'].float().reshape(-1),active,weight=1+active)
    return .5*ce+.5*sw


def targets(rows,lm,tok,device,cfg,out,budget):
    # First occurrence per trigram, just as upstream. Cache only tensors used by loss.
    path=out/f"manifests/targets_{rows[0]['split']}.json"
    seen={}; skipped=[]; truncated=[]
    for row in rows:
        budget.check(60)
        text=prompt(row)+row['code']
        ids=tok(text,add_special_tokens=False)['input_ids']
        if len(ids)>cfg['sft']['max_length']: truncated.append(row['task_id'])
        ids=ids[:cfg['sft']['max_length']]
        if len(ids)<3: skipped.append(row['task_id']); continue
        with torch.inference_mode():
            scores=lm(input_ids=torch.tensor([ids],device=device),use_cache=False).logits[0].float()
            probs=scores.softmax(-1); entropy=torch.special.entr(probs).sum(-1).cpu().tolist()
        for i in range(2,len(ids)):
            if not math.isfinite(entropy[i-1]): raise ValueError(f"Nonfinite entropy for task {row['task_id']}")
            seen.setdefault(tuple(ids[i-2:i+1]),entropy[i-1])
    write_json(path,{'rows':[[*k,v] for k,v in seen.items()],'skipped':skipped,'truncated':truncated,'tasks':len(rows)})
    return tensor_targets(seen)


def tensor_targets(seen):
    keys=list(seen); return (torch.tensor(keys,dtype=torch.long)[:,:2],torch.tensor(keys,dtype=torch.long)[:,2],torch.tensor(list(seen.values()),dtype=torch.float32))


def train_sft(lm,tok,head,device,precision,splits,cfg,out,budget,fingerprint,resume):
    from transformers import get_cosine_schedule_with_warmup
    p=out/'checkpoints/sft/latest/state.pt'; best=out/'checkpoints/sft/best/state.pt'; s=cfg['sft']
    if resume and p.exists():
        state=load_state(p,fingerprint)
        if state['done']:
            head.load_state_dict(load_state(best,fingerprint)['model']); return head.eval().requires_grad_(False)
    else: state=None
    data=[]
    for name in ('train','validation'):
        rows=splits[name][:s.get('train_samples',374) if name=='train' else s.get('validation_samples',60)]
        cache=out/f'manifests/targets_{name}.json'
        if resume and cache.exists():
            from .core import read_json
            records=read_json(cache)['rows']; data.append(tensor_targets({tuple(x[:3]):x[3] for x in records}))
        else: data.append(targets(rows,lm,tok,device,cfg,out,budget))
    train,val=data
    if not len(train[0]) or not len(val[0]): raise ValueError('Empty SFT data')
    opt=torch.optim.AdamW(head.parameters(),lr=s['lr'],weight_decay=.01,eps=1e-8)
    bs=s['batch_size']; accum=s['accumulation']; steps=math.ceil(math.ceil(len(train[0])/bs)/accum)
    sched=get_cosine_schedule_with_warmup(opt,min(s['warmup_steps'],max(1,steps*s['epochs']//10)),steps*s['epochs'])
    scaler=torch.amp.GradScaler('cuda',enabled=precision==torch.float16)
    start=0; lowest=float('inf'); stale=0; history=[]
    if state:
        head.load_state_dict(state['model']); opt.load_state_dict(state['optimizer']); sched.load_state_dict(state['scheduler']); scaler.load_state_dict(state['scaler']); restore_rng(state)
        start=state['epoch']; lowest=state['lowest']; stale=state['stale']; history=state['history']
    epoch_time=0
    for epoch in range(start,s['epochs']):
        import time
        if epoch>start and budget.remaining()<epoch_time*1.25+120: break
        begin=time.monotonic(); head.train(); opt.zero_grad(set_to_none=True); total=0.; count=0
        order=torch.randperm(len(train[0]),generator=torch.Generator().manual_seed(cfg['seed']+epoch)); chunks=list(order.split(bs))
        for i,ix in enumerate(chunks):
            budget.check(90)
            x,y,e=(t[ix].to(device) for t in train)
            with torch.autocast('cuda',dtype=precision,enabled=precision!=torch.float32): result=head(x)
            loss=sft_loss(result,y,e)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite SFT loss')
            n=min(accum,len(chunks)-(i//accum)*accum)
            scaler.scale(loss/n).backward(); total+=float(loss.detach())*len(ix); count+=len(ix)
            if (i+1)%accum==0 or i+1==len(chunks):
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(head.parameters(),1.0)
                old_scale=scaler.get_scale(); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                if scaler.get_scale()>=old_scale: sched.step()
        head.eval(); vl=0.; nv=0
        with torch.no_grad():
            for ix in torch.arange(len(val[0])).split(bs):
                budget.check(90); x,y,e=(t[ix].to(device) for t in val)
                with torch.autocast('cuda',dtype=precision,enabled=precision!=torch.float32): result=head(x)
                vl+=float(sft_loss(result,y,e))*len(ix); nv+=len(ix)
        vl/=nv; improved=vl<lowest; lowest=min(vl,lowest); stale=0 if improved else stale+1
        epoch_time=time.monotonic()-begin; metrics=dict(epoch=epoch+1,train_loss=total/count,val_loss=vl,seconds=epoch_time); history.append(metrics)
        print('SFT',metrics,flush=True); append(out/'logs/training_log.jsonl',{'stage':'sft',**metrics})
        done=epoch+1==s['epochs'] or stale>=s['patience']
        checkpoint=dict(fingerprint=fingerprint,model=head.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),epoch=epoch+1,lowest=lowest,stale=stale,history=history,done=done,**rng_state())
        if improved: save_state(best,checkpoint)
        save_state(p,checkpoint); write_json(out/'validation/sft_metrics.json',history)
        if done: break
    if not best.exists(): raise Deadline('No completed SFT epoch yet')
    if not load_state(p,fingerprint)['done']: raise Deadline('SFT incomplete; resume before GRPO')
    del opt,sched,scaler,state,checkpoint
    head.load_state_dict(load_state(best,fingerprint)['model']); torch.cuda.empty_cache()
    return head.eval().requires_grad_(False)
