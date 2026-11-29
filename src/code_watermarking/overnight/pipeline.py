"""Runtime-aware orchestration. Missing isolation blocks correctness-based RL."""
import csv
import hashlib
import json
import random
import time
from pathlib import Path
import zipfile
import torch
from .core import Budget, Deadline, append, write_json, read_json, save_state, load_state, sha, seed_all, prepare, rng_state, restore_rng, MODEL, REVISION, DATA_REV, UPSTREAM
from .sft import load_models, train_sft
from .grpo import new_policy, update
from .reward import reward
from .grading import Grader
from .generate import generate, assess
from .metrics import calibrate, summarize, auroc
from grpo_mbpp_rollouts import save_record, read_record

METHODS=['unwatermarked','green_red','sweet','sft','fixed:0','fixed:1.5','fixed:2','fixed:3','initial','trained']

def fingerprint(cfg):
    return hashlib.sha256(json.dumps({'config':cfg,'model':MODEL,'revision':REVISION,'data':DATA_REV,'upstream':UPSTREAM,'pipeline_version':1},sort_keys=True).encode()).hexdigest()

class Run:
    def __init__(self,cfg,out,budget,resume):
        self.cfg=cfg; self.out=out; self.budget=budget; self.resume=resume; self.fp=fingerprint(cfg)
        self.status=read_json(out/'run_summary.json') if resume and (out/'run_summary.json').exists() else {}; self.grader=Grader(cfg.get('grader_image'),cfg.get('grader_backend','auto')); self.rollout_seconds=None
        out.mkdir(parents=True,exist_ok=True)
        p=out/'configs/run_config.json'
        if p.exists():
            if not resume: raise ValueError('Output exists; use --resume or a new --output')
            if read_json(p)['fingerprint']!=self.fp: raise ValueError('Configuration changed; choose a new output directory')
        write_json(p,{'fingerprint':self.fp,'config':cfg})
    def mark(self,stage,status,**details):
        self.status[stage]={'status':status,**details}; write_json(self.out/'run_summary.json',self.status); print(stage,status,details,flush=True)
    def setup(self):
        seed_all(self.cfg['seed']); self.splits=prepare(self.cfg,self.out)
        self.lm,self.tok,self.head,self.device,self.precision=load_models(self.cfg,self.out)
        self.initial=new_policy(self.lm.config.hidden_size,self.device); self.policy=new_policy(self.lm.config.hidden_size,self.device)
        previous=self.status.get('functional_grading',{})
        if (self.out/'checkpoints/grpo/latest/state.pt').exists() and previous.get('backend')!=self.grader.backend:
            raise RuntimeError('Existing GRPO checkpoint has a different or unknown grading backend; use separate output and preserve SFT')
        self.grader.probe(); self.mark('functional_grading','ready' if self.grader.ready else 'blocked',reason=self.grader.reason,backend=self.grader.backend)
    def sft(self,train=True):
        if train:
            # A soft stage deadline leaves time for later work. Incomplete SFT resumes next session.
            limit=min(self.budget.remaining()-90,self.cfg['sft']['max_minutes']*60)
            self.head=train_sft(self.lm,self.tok,self.head,self.device,self.precision,self.splits,self.cfg,self.out,Budget(limit),self.fp,self.resume)
        else:
            sft_fingerprint=self.cfg.get('sft_checkpoint_fingerprint',self.fp)
            state=load_state(self.out/'checkpoints/sft/latest/state.pt',sft_fingerprint)
            if not state['done']: raise RuntimeError('SFT has not completed')
            self.head.load_state_dict(load_state(self.out/'checkpoints/sft/best/state.pt',sft_fingerprint)['model']); self.head.eval().requires_grad_(False)
        self.mark('sft','completed')
    def record(self,row,method,seed,path,attacks,policy=None,detectors=None):
        if path.exists():
            result,h=read_record(path)
            if result['task_id']!=row['task_id'] or result['seed']!=seed or result['method']!=method: raise ValueError('Rollout identity mismatch')
            if self.grader.ready and result['evaluations'][next(iter(result['evaluations']))]['original']['passed'] is None and row.get('host_tests') and self.grader.canonical_ok(row):
                for detector,ev in result['evaluations'].items():
                    ev['original']['passed']=self.grader.grade(row,ev['original']['source'])
                    for variant in ev['attacks'].values(): variant['passed']=self.grader.grade(row,variant['source'])
                save_record(path,result,h)
            return result,h
        self.budget.check(90)
        start=time.monotonic()
        pol=policy if policy is not None else self.initial if method=='initial' else self.policy
        protocol=self.cfg.get('generation_protocol','legacy')
        if protocol=='chat':
            from .generate import phase2_generate
            result,h=phase2_generate(row,self.lm,self.tok,self.head,pol,self.device,seed,method,self.cfg,protocol='chat')
        elif protocol=='legacy':
            result,h=generate(row,self.lm,self.tok,self.head,pol,self.device,seed,method,self.cfg)
            result['protocol']='legacy'
        else:
            raise ValueError('Unknown generation protocol')
        # inference-mode tensors do not reach optimization; sample saves numpy arrays.
        ds=detectors or [method if method in ('green_red','sweet') else 'codetracer']
        result['evaluations']={}
        for detector in ds:
            original,transformed=assess(result,row,self.lm,self.tok,self.head,self.device,self.grader,self.cfg,detector,attacks)
            result['evaluations'][detector]={'original':original,'attacks':transformed}
        result['seconds']=time.monotonic()-start; result['hidden_sha256']=hashlib.sha256(h.tobytes()).hexdigest()
        path.parent.mkdir(parents=True,exist_ok=True); save_record(path,result,h)
        return result,h
    def grpo(self,smoke_only=False):
        g=self.cfg['grpo']; p=self.out/'checkpoints/grpo/latest/state.pt'; opt=torch.optim.Adam(self.policy.parameters(),lr=g['lr'])
        cursor=0; history=[]
        if self.resume and p.exists():
            st=load_state(p,self.fp); self.policy.load_state_dict(st['model']); opt.load_state_dict(st['optimizer']); restore_rng(st); cursor=st['cursor']; history=st['history']
        pool=[r for r in self.splits['train'] if r['host_tests']]
        random.Random(self.cfg['seed']).shuffle(pool)
        if not pool: self.mark('grpo','blocked',reason='No compatible tasks'); return
        if not self.grader.ready:
            self.mark('grpo','blocked',reason=self.grader.reason)
            # Export a small detector-only batch. It cannot be optimized until trusted verdicts exist.
            for row in pool[:g['blocked_export_tasks']]:
                for k in range(4):
                    self.record(row,'initial',row['task_id']*100+k,self.out/f'rollouts/ungraded/{row["task_id"]}_{k}.npz',self.cfg['attacks'])
            self.mark('ungraded_rollouts','completed',tasks=min(len(pool),g['blocked_export_tasks'])); return
        verified=[]
        for row in pool:
            self.budget.check(90)
            if self.grader.canonical_ok(row): verified.append(row)
            if len(verified)>=max(25,g['train_samples']): break
        write_json(self.out/'manifests/canonical_grading.json',{'verdicts':self.grader.canonical})
        pool=verified
        if len(pool)<5: self.mark('grpo','blocked',reason='Fewer than five canonical-compatible tasks'); return
        batches=[('smoke',pool[:5],4)]
        if not smoke_only:
            batches.append(('pilot',pool[5:25],g['group_size']))
            for r in range(g['rounds']):
                cohort=pool[:g['train_samples']].copy(); random.Random(self.cfg['seed']+r+1).shuffle(cohort)
                for i in range(0,len(cohort),g['tasks_per_batch']): batches.append((f'round{r+1}',cohort[i:i+g['tasks_per_batch']],g['group_size']))
        for b,(label,rows,kcount) in enumerate(batches):
            if b<cursor or not rows: continue
            if self.rollout_seconds and self.budget.remaining()<self.rollout_seconds*len(rows)*kcount*1.3+self.cfg['evaluation']['reserve_minutes']*60:
                self.mark('grpo','partial',completed_batches=b,reason='Reserved evaluation time'); return
            start=time.monotonic(); groups=[]; flat=[]
            for row in rows:
                group=[]
                for k in range(kcount):
                    seed=10000000+b*100000+row['task_id']*100+k
                    rec,h=self.record(row,'trained',seed,self.out/f'rollouts/batch{b:04d}/{row["task_id"]}_{k}.npz',self.cfg['attacks'])
                    if hashlib.sha256(h.tobytes()).hexdigest()!=rec['hidden_sha256']: raise ValueError('Rollout hash mismatch')
                    ev=rec['evaluations']['codetracer']; ev['original']['generated_token_count']=len(rec['token_ids']); parts=reward(ev['original'],ev['attacks'],self.cfg['reward']); rec.update(parts); group.append((rec,h)); flat.append({'batch':b,'task_id':row['task_id'],'seed':seed,**parts,'actions':len(rec['decisions'])})
                groups.append(group)
            metrics=update(self.policy,opt,groups,g); self.rollout_seconds=(time.monotonic()-start)/len(flat)
            delta=[a['delta'] for group in groups for rec,h in group for a in rec['decisions']]
            metrics.update(batch=b,phase=label,seconds_per_rollout=self.rollout_seconds,pass_rate=sum(r['correctness'] for r in flat)/len(flat),mean_delta=sum(delta)/len(delta) if delta else None)
            history.append(metrics); write_json(self.out/f'rewards/batch{b:04d}.json',flat)
            save_state(p,dict(fingerprint=self.fp,model=self.policy.state_dict(),optimizer=opt.state_dict(),cursor=b+1,history=history,**rng_state()))
            write_json(self.out/'validation/grpo_metrics.json',history); print('GRPO',metrics,flush=True)
            if metrics['steps'] and (label in ('smoke','pilot') or (b+1)%g.get('selection_interval',5)==0):
                self.select_policy(b,g)
            if label in ('smoke','pilot') and metrics['steps']==0:
                self.mark('grpo','partial',reason='No informative gradient-bearing trajectories; inspect rewards',completed_batches=b+1); return
        self.mark('grpo','completed',batches=len(batches))
    def evaluate(self,split,methods,limit,attacks=(),calibrations=None):
        rows=self.splits[split][:limit]; records=[]; interrupted=False
        # Round-robin by task ensures paired prefixes if a deadline is hit.
        try:
            for row in rows:
                for method in methods:
                    self.budget.check(90)
                    detectors=['codetracer','green_red','sweet'] if method=='unwatermarked' else None
                    rec,_=self.record(row,method,row['task_id']*100+42,self.out/f'{split}/{row["task_id"]}_{method.replace(":","_")}{self.policy_tag() if method=="trained" else ""}.npz',attacks,detectors=detectors)
                    records.append(rec)
        except Deadline:
            interrupted=True
        # Retain only fully matched tasks for comparative metrics; individual rollouts remain on disk.
        counts={}
        for rec in records: counts[rec['task_id']]=counts.get(rec['task_id'],0)+1
        records=[rec for rec in records if counts[rec['task_id']]==len(methods)]
        summary=[]
        for method in methods:
            subset=[r for r in records if r['method']==method]
            detector=method if method in ('green_red','sweet') else 'codetracer'
            for attack in ['original',*attacks]:
                def pick(rec,det):
                    ev=rec['evaluations'][det]; return ev['original'] if attack=='original' else ev['attacks'][attack]
                vals=[pick(r,detector) for r in subset]
                controls=[pick(r,detector) for r in records if r['method']=='unwatermarked']
                threshold=(calibrations or {}).get(detector,{}).get('threshold')
                base=summarize(vals,threshold); ctl=summarize(controls,threshold)
                n=len(subset)
                summary.append({'split':split,'method':method,'attack':attack,'detector':detector,'threshold':threshold,'is_watermarked':method not in ('unwatermarked','fixed:0'),**base,'tpr_at_calibrated_1pct_target':base['detected_overall'] if method not in ('unwatermarked','fixed:0') else None,'observed_control_fpr':ctl['detected_overall'],'calibration_underpowered':(calibrations or {}).get(detector,{}).get('underpowered'),'extraction_success':sum(r['source'] is not None for r in subset)/n if n else None,'truncation_rate':sum(r['truncated'] for r in subset)/n if n else None,'mean_scored_positions':sum(v['scored_tokens'] for v in vals)/n if n else None,'auroc_scorable':auroc([x['z_score'] for x in controls],[x['z_score'] for x in vals]) if method not in ('unwatermarked','fixed:0') else None,'expected_tasks':len(rows),'full_split_tasks':len(self.splits[split])})
        write_json(self.out/f'{split}/metrics.json',summary)
        if interrupted:
            self.mark(split,'partial',matched_tasks=len(records)//len(methods),requested_tasks=len(rows))
            raise Deadline('Evaluation deadline reached; partial matched results exported')
        return records,summary
    def calibration(self):
        # Independent validation prompt cohort. One completion per prompt: underpowered at 1% FPR.
        records,_=self.evaluate('calibration',['unwatermarked'],len(self.splits['calibration']))
        thresholds={d:calibrate([r['evaluations'][d]['original']['z_score'] for r in records]) for d in ['codetracer','green_red','sweet']}
        write_json(self.out/'validation/detector_calibration.json',thresholds)
        self.mark('calibration','completed',warning='30 independent controls; 1% FPR underpowered'); return thresholds
    def select_policy(self,b,g):
        # Selection uses only independent validation tasks, never calibration/test.
        pool=[r for r in self.splits['validation'] if r['host_tests'] and self.grader.canonical_ok(r)][:g.get('selection_tasks',5)]
        if not pool or (self.rollout_seconds and self.budget.remaining()<self.rollout_seconds*len(pool)*1.5+120): return
        from code_watermarking.training.selection import should_select
        values=[]; components=[]; coverage=[]
        for row in pool:
            rec,_=self.record(row,'trained',row['task_id']*100+91,self.out/f'validation/policy_selection/batch{b:04d}/{row["task_id"]}.npz',self.cfg['attacks'])
            ev=rec['evaluations']['codetracer']; ev['original']['generated_token_count']=len(rec['token_ids']); part=reward(ev['original'],ev['attacks'],self.cfg['reward'])
            values.append(part['reward']); components.append(part)
            coverage.append(float(ev['original']['z_score'] is not None))
        value=sum(values)/len(values); best=self.out/'checkpoints/grpo/best/state.pt'; latest=self.out/'checkpoints/grpo/latest/state.pt'
        state=load_state(latest,self.fp)
        loaded_tag=hashlib.sha256(b''.join(t.detach().cpu().numpy().tobytes() for t in state['model'].values())).hexdigest()[:16]
        if loaded_tag!=self.policy_tag(): raise RuntimeError('Validation policy differs from latest checkpoint')
        metrics={'batch':b,'cursor':state['cursor'],'mean_reward':value,'n':len(values),
                 'correctness':sum(float(x['correctness']) for x in components)/len(values),
                 'detectability':sum(x['detectability'] for x in components)/len(values),
                 'robustness':sum(x['robustness'] for x in components)/len(values),
                 'coverage':sum(coverage)/len(coverage),'protocol':self.cfg.get('generation_protocol','legacy'),'policy_tag':loaded_tag}
        incumbent=load_state(best,self.fp).get('selection_metrics') if best.exists() else None
        if should_select(metrics,incumbent):
            state['selection_reward']=value; state['selection_metrics']=metrics
            save_state(best,state)
            metrics['selected']=True
        else: metrics['selected']=False
        append(self.out/'validation/policy_selection.jsonl',metrics)
    def policy_tag(self):
        digest=hashlib.sha256(b''.join(t.detach().cpu().numpy().tobytes() for t in self.policy.state_dict().values())).hexdigest()[:16]
        return '_'+digest
    def load_policy(self):
        p=self.out/'checkpoints/grpo/best/state.pt'
        if not p.exists(): p=self.out/'checkpoints/grpo/latest/state.pt'
        if p.exists(): self.policy.load_state_dict(load_state(p,self.cfg.get('policy_checkpoint_fingerprint',self.fp))['model'])
    def run(self,mode):
        for stage in ('sft','sft_baseline','grpo','calibration','fixed_bias_comparison','mbpp_benchmark','multilingual','ablations','llm_refactoring'):
            if stage not in self.status: self.mark(stage,'pending')
        self.setup(); self.sft(train=mode not in ('grpo-only','evaluate-only'))
        if mode=='sft-only': return
        if mode not in ('grpo-only','evaluate-only'):
            self.evaluate('validation',METHODS[:4],self.cfg['evaluation']['initial_validation_tasks']); self.mark('sft_baseline','completed',tasks=self.cfg['evaluation']['initial_validation_tasks'])
        if mode!='evaluate-only': self.grpo(smoke_only=mode=='smoke-test')
        if mode in ('smoke-test','grpo-only'): return
        self.load_policy(); methods=METHODS if any((self.out/f'checkpoints/grpo/{name}/state.pt').exists() for name in ('best','latest')) else METHODS[:-1]
        thresholds=self.cfg.get('frozen_thresholds') or self.calibration()
        # Use separate output location for final comparison to avoid stale policy outputs.
        self.splits['comparison']=self.splits['validation']
        self.evaluate('comparison',methods,self.cfg['evaluation']['comparison_tasks'],self.cfg['attacks'],thresholds); self.mark('fixed_bias_comparison','completed',tasks=self.cfg['evaluation']['comparison_tasks'])
        self.evaluate('test',methods,self.cfg['evaluation']['test_tasks'],self.cfg['attacks'],thresholds); self.mark('mbpp_benchmark','completed' if self.cfg['evaluation']['test_tasks']==500 else 'partial',tasks=self.cfg['evaluation']['test_tasks'])
        self.mark('multilingual','deferred',reason='No integrated isolated Java/JS backend'); self.mark('ablations','deferred',reason='Run separate reward-mode configurations'); self.mark('llm_refactoring','deferred',reason='Disabled by default; enable evaluation.llm_refactoring_tasks')
        if self.cfg['evaluation'].get('llm_refactoring_tasks',0)>0:
            self.splits['refactoring']=self.splits['test']
            self.evaluate('refactoring',['unwatermarked','sft']+(['trained'] if 'trained' in methods else []),self.cfg['evaluation']['llm_refactoring_tasks'],['llm_refactoring'],thresholds)
            self.mark('llm_refactoring','completed',model=MODEL,revision=REVISION)
        from .transfer import transfer
        if self.cfg['evaluation'].get('humaneval_tasks',0)>0:
            n=transfer(self,'humaneval','python',self.cfg['evaluation']['humaneval_tasks']); self.mark('humaneval','partial',tasks=n,reason='Detector-only transfer protocol')
        if self.cfg['evaluation'].get('humanevalpack_tasks',0)>0:
            counts={lang:transfer(self,'humanevalpack',lang,self.cfg['evaluation']['humanevalpack_tasks']) for lang in ('python','java','js')}
            self.mark('multilingual','partial',tasks=counts,reason='Detector-only; language-specific functional grading not integrated')

def export(out,status):
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for split in ('validation','comparison','test','calibration','refactoring'):
        p=out/f'{split}/metrics.json'
        if p.exists(): rows.extend(read_json(p))
    if rows:
        with (out/'benchmark_metrics.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    reward_rows=[]
    for p in sorted((out/'rewards').glob('batch*.json')): reward_rows.extend(read_json(p))
    if reward_rows:
        with (out/'reward_components.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(reward_rows[0])); w.writeheader(); w.writerows(reward_rows)
    manifest={str(p.relative_to(out)):sha(p) for p in sorted((out/'checkpoints').rglob('*.pt'))}
    write_json(out/'checkpoint_manifest.json',manifest)
    lines=['# Overnight run status','',*[f"- **{k}**: {v['status']} — {json.dumps({a:b for a,b in v.items() if a!='status'})}" for k,v in status.items()], '', 'Missing verdicts are not failures or passes. No final claim is made for deferred stages.']
    (out/'FINAL_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8'); write_json(out/'run_summary.json',status)
    try:
        import matplotlib
        matplotlib.use('Agg'); import matplotlib.pyplot as plt
        (out/'figures').mkdir(exist_ok=True)
        for name,fields in [('sft_metrics',['train_loss','val_loss']),('grpo_metrics',['reward_mean','pass_rate','mean_delta'])]:
            p=out/f'validation/{name}.json'
            if not p.exists(): continue
            history=read_json(p); fig,ax=plt.subplots()
            for field in fields:
                vals=[(i+1,r[field]) for i,r in enumerate(history) if r.get(field) is not None]
                if vals: ax.plot(*zip(*vals),marker='o',label=field)
            ax.legend(); ax.set_xlabel('Epoch / batch'); ax.set_title(name.replace('_',' ')); fig.tight_layout(); fig.savefig(out/f'figures/{name}.png',dpi=150); plt.close(fig)
    except ImportError: pass

    # Do not include large rollout NPZ files in checkpoint ZIP; notebook outputs retain them separately.
    target=out/'watermark_checkpoints.zip'; tmp=target.with_suffix('.partial')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_STORED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p!=tmp and p!=target and p.suffix not in ('.npz','.tmp','.partial'):
                z.write(p,p.relative_to(out))
    tmp.replace(target)
