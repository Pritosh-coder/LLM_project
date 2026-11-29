"""Persistent spawn-based, one-model-per-GPU inference workers.

Only the CPU strength policy is optimized in the parent. Every worker receives
the exact policy snapshot before generating trajectories for an optimizer step.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import queue
import sys
import time
import traceback
import uuid


class WorkerFailure(RuntimeError):pass


class DeterministicWorkerFailure(WorkerFailure):pass


def _json_safe(value):
    if isinstance(value,dict):return {str(key):_json_safe(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)):return [_json_safe(item) for item in value]
    if isinstance(value,float) and not math.isfinite(value):return str(value)
    return value


def assignment(job,workers):
    if workers<1:raise ValueError('At least one worker required')
    if job['kind']=='train':
        return int(job['rollout_index'])%workers
    return int(job.get('task_slot',job['row']['task_id']))%workers


def assemble_groups(results,jobs,group_size):
    """Reassemble all eight candidate IDs before GRPO advantage normalization."""
    grouped={}
    for job in jobs:
        if job['kind']!='train':continue
        key=(job['round_index'],job['row']['task_id'])
        if job['job_id'] not in results:raise WorkerFailure('Missing candidate trajectory')
        grouped.setdefault(key,{})[job['rollout_index']]=results[job['job_id']]
    for key,group in grouped.items():
        if set(group)!=set(range(group_size)):
            raise WorkerFailure(f'Incomplete GRPO group: {key}')
    return {key:[group[index] for index in range(group_size)] for key,group in grouped.items()}


def _policy_hash(policy):
    return hashlib.sha256(b''.join(value.detach().cpu().numpy().tobytes()
        for value in policy.state_dict().values())).hexdigest()


def _worker_main(slot,gpu_id,requests,responses,spec):
    import torch
    from code_watermarking.overnight.sft import load_models
    from code_watermarking.overnight.grpo import new_policy
    from code_watermarking.overnight.core import load_state
    from code_watermarking.overnight.grading import Grader
    from code_watermarking.overnight.generate import phase2_generate,KEY
    from code_watermarking.phase3.policy import SweetStrengthPolicy,PolicyContextError
    from code_watermarking.phase3.generation import generate_sweet
    from code_watermarking.phase3.runtime import assess_record
    from code_watermarking.phase3.evidence import score_source
    from .training import reward_record
    from .benchmark import generate_arm
    instance_id=spec['_worker_instance_id']
    try:
        torch.cuda.set_device(gpu_id)
        worker_dir=Path(spec['output'])/'workers'/f'gpu{gpu_id}'
        lm,tok,head,device,precision=load_models(spec['old_cfg'],worker_dir,device_index=gpu_id)
        manifest=json.loads((worker_dir/'manifests/model.json').read_text(encoding='utf-8'))
        prior=spec['model_provenance']
        if (manifest['revision'],manifest['tokenizer_sha256'])!=(prior['revision'],prior['tokenizer_sha256']):
            raise ValueError('Worker model/tokenizer provenance mismatch')
        baseline=Path(spec['output'])/'baseline_checkpoints'
        fingerprint=spec['original_fingerprint']
        head.load_state_dict(load_state(baseline/'checkpoints/sft/best/state.pt',fingerprint)['model'])
        head.eval().requires_grad_(False)
        old_policy=new_policy(lm.config.hidden_size,device)
        old_policy.load_state_dict(load_state(baseline/'checkpoints/grpo/latest/state.pt',fingerprint)['model'])
        old_policy.eval().requires_grad_(False)
        grader=Grader(backend='wasi')
        if not grader.probe():raise RuntimeError(f'Worker WASI probe failed: {grader.reason}')
        policy=SweetStrengthPolicy(lm.config.hidden_size,device=device).eval()
        current_sha=None;score_cache={};model_cache={};variant_cache={}
        responses.put({'type':'ready','slot':slot,'instance_id':instance_id,'gpu_id':gpu_id,
                       'precision':str(precision),'model':manifest,
                       'free_bytes':torch.cuda.mem_get_info(device)[0]})
        while True:
            message=requests.get()
            if message['type']=='stop':break
            if message['type']=='sync':
                try:
                    policy.load_state_dict(message['state'])
                    current_sha=_policy_hash(policy)
                    if current_sha!=message['policy_sha256']:
                        raise ValueError('Worker policy synchronization hash mismatch')
                    responses.put({'type':'sync_ok','slot':slot,'instance_id':instance_id,
                                   'sync_id':message['sync_id'],'policy_sha256':current_sha})
                except Exception as exc:
                    responses.put({'type':'error','slot':slot,'instance_id':instance_id,
                                   'sync_id':message['sync_id'],'error':repr(exc),
                                   'traceback':traceback.format_exc()})
                continue
            if message['type']!='job':
                responses.put({'type':'error','slot':slot,'instance_id':instance_id,
                               'error':'Unknown worker message'})
                continue
            job=message['job'];started=time.monotonic()
            try:
                if job.get('policy_sha256') and job['policy_sha256']!=current_sha:
                    raise ValueError('Stale worker policy for rollout')
                row=job['row'];seed=job['seed'];kind=job['kind'];cfg=spec['cfg']
                if kind in ('train','selection'):
                    record,features=generate_sweet(row,lm,tok,device,seed,cfg,policy=policy,
                        action_mode='mean' if kind=='selection' else 'sampled',
                        diagnostics_context={'stage':job['job_id'].split(':')[0],
                            'batch':job.get('job_id').split(':')[1],
                            'candidate_index':job.get('rollout_index'),
                            'worker_id':slot,'gpu_id':gpu_id,
                            'request_id':message['request_id'],
                            'dispatch_id':message['dispatch_id'],
                            'behavior_policy_sha256':current_sha})
                    record['behavior_policy_sha256']=current_sha
                    assess_record(record,row,lm,tok,None,device,grader,cfg,score_cache,
                        model_cache=model_cache,variant_cache=variant_cache)
                    record.update(reward_record(record,job['reward_cfg']))
                elif kind in ('benchmark','probe'):
                    arm=job['arm'];policies={arm:policy} if arm in ('sweet_initial','sweet_trained') or arm.startswith('ablation_') else {}
                    context=(lm,tok,device,grader,cfg,score_cache,worker_dir)
                    record=generate_arm(arm,row,seed,context,spec['old_cfg'],old_policy,head,policies,
                        model_cache=model_cache,variant_cache=variant_cache)
                    if policies:record['worker_policy_sha256']=current_sha
                    features=None
                elif kind=='calibration':
                    record,_=phase2_generate(row,lm,tok,None,old_policy,device,seed,
                        'unwatermarked',spec['old_cfg'],protocol='chat')
                    record['scores']={}
                    for detector in ('sweet','green_red','codetracer'):
                        kwargs={'mode':detector,'entropy_threshold':cfg['entropy_threshold'],
                                'fraction':cfg['green_fraction'],'model_cache':model_cache}
                        if detector=='codetracer':kwargs.update(head=head,
                            switch_threshold=cfg['codetracer_switch_threshold'])
                        else:kwargs['key']=KEY
                        record['scores'][detector]=score_source(record['source'],tok,lm,device,**kwargs)
                    features=None
                else:raise ValueError('Unknown worker job kind')
                duration=time.monotonic()-started
                responses.put({'type':'result','slot':slot,'gpu_id':gpu_id,
                    'instance_id':instance_id,'request_id':message['request_id'],
                    'dispatch_id':message['dispatch_id'],'job_id':job['job_id'],
                    'policy_sha256':job.get('policy_sha256'),'record':record,'features':features,
                    'seconds':duration,'peak_memory_bytes':torch.cuda.max_memory_allocated(device),
                    'free_bytes':torch.cuda.mem_get_info(device)[0]})
            except Exception as exc:
                diagnostic=(exc.diagnostics if isinstance(exc,PolicyContextError) else None)
                if diagnostic is not None:
                    diagnostic=_json_safe({**diagnostic,'error':repr(exc),
                        'traceback':traceback.format_exc()})
                    from .io import atomic_json
                    atomic_json(Path(spec['output'])/'training/numerical_failures'/
                        f"{message['request_id']}_{message['dispatch_id']}.json",diagnostic)
                responses.put({'type':'job_error','slot':slot,'gpu_id':gpu_id,
                    'instance_id':instance_id,'request_id':message['request_id'],
                    'dispatch_id':message['dispatch_id'],'job_id':job['job_id'],
                    'error':repr(exc),'traceback':traceback.format_exc(),
                    'diagnostics':diagnostic,'deterministic':diagnostic is not None,
                    'policy_sha256':current_sha})
    except Exception as exc:
        responses.put({'type':'startup_error','slot':slot,'instance_id':instance_id,'gpu_id':gpu_id,
                       'error':repr(exc),'traceback':traceback.format_exc()})


def _synthetic_worker(slot,gpu_id,requests,responses,spec):
    """CPU-only process target for scheduling and recovery tests."""
    instance_id=spec['_worker_instance_id']
    if spec.get('fail_second') and slot==1:
        responses.put({'type':'startup_error','slot':slot,'instance_id':instance_id,
                       'error':'synthetic second-worker failure'})
        return
    current=None
    responses.put({'type':'ready','slot':slot,'instance_id':instance_id,'gpu_id':gpu_id,'precision':'synthetic',
                   'free_bytes':0,'model':{}})
    while True:
        message=requests.get()
        if message['type']=='stop':return
        if message['type']=='sync':
            calculated=hashlib.sha256(b''.join(value.numpy().tobytes()
                for value in message['state'].values())).hexdigest()
            if calculated!=message['policy_sha256']:
                responses.put({'type':'error','slot':slot,'instance_id':instance_id,
                               'sync_id':message['sync_id'],'error':'synthetic state hash mismatch'})
                continue
            current=calculated
            acknowledgement={'type':'sync_ok','slot':slot,'instance_id':instance_id,
                           'sync_id':message['sync_id'],'policy_sha256':current}
            responses.put(acknowledgement)
            if spec.get('duplicate_sync'):responses.put(acknowledgement)
        elif message['type']=='job':
            job=message['job']
            if spec.get('deterministic_error'):
                responses.put({'type':'job_error','slot':slot,'instance_id':instance_id,
                    'request_id':message['request_id'],'dispatch_id':message['dispatch_id'],
                    'job_id':job['job_id'],'error':'Invalid policy context: green_mass_range',
                    'traceback':'synthetic numerical traceback','deterministic':True,
                    'diagnostics':{'condition':'green_mass_range','raw_green_probability_mass':1.1},
                    'policy_sha256':current})
                continue
            if spec.get('crash_second') and slot==1:
                import os
                os._exit(2)
            if spec.get('missing_second') and slot==1:continue
            if job.get('policy_sha256') and current!=job['policy_sha256']:
                responses.put({'type':'job_error','slot':slot,'instance_id':instance_id,
                               'request_id':message['request_id'],'dispatch_id':message['dispatch_id'],
                               'job_id':job['job_id'],
                               'error':'synthetic stale policy'})
                continue
            if spec.get('fail_job_on_second') and slot==1:
                responses.put({'type':'job_error','slot':slot,'instance_id':instance_id,
                               'request_id':message['request_id'],'dispatch_id':message['dispatch_id'],
                               'job_id':job['job_id'],
                               'error':'synthetic worker failure'})
                continue
            if spec.get('slow_first') and slot==0:time.sleep(.05)
            result={'type':'result','slot':slot,'instance_id':instance_id,'gpu_id':gpu_id,
                'request_id':message['request_id'],'dispatch_id':message['dispatch_id'],
                'job_id':job['job_id'],'policy_sha256':('wrong' if spec.get('bad_policy_hash')
                    else job.get('policy_sha256')),
                'record':{'job_id':job['job_id'],'seed':job['seed']},
                'features':None,'seconds':.01,'peak_memory_bytes':0,'free_bytes':0}
            responses.put(result)
            if spec.get('duplicate_result'):responses.put(result)


class InferencePool:
    def __init__(self,spec,*,gpu_ids=(0,1),target=None,startup_timeout=300,
                 job_timeout=300):
        import torch.multiprocessing as mp
        self.context=mp.get_context('spawn')
        self.spec=spec;self.gpu_ids=tuple(gpu_ids);self.target=target or _worker_main
        self.startup_timeout=startup_timeout;self.job_timeout=job_timeout
        self.processes=[];self.requests=[];self.responses=self.context.Queue()
        self.instances=[];self.ready=[];self.current_sha=None;self.failures=[];self.throughput={}
        self.retired_requests={};self.retired_sync={};self.stale_messages=[]
        try:self._start_one(0,self.gpu_ids[0])
        except Exception:
            self.close()
            raise
        if len(self.gpu_ids)>1:
            try:self._start_one(1,self.gpu_ids[1])
            except WorkerFailure as exc:
                self.failures.append({'stage':'startup','worker':1,'reason':str(exc)})
                self.single_fallback(f'Second worker startup failed: {exc}')

    @property
    def worker_count(self):return len(self.processes)

    def _start_one(self,slot,gpu_id):
        request=self.context.Queue()
        instance_id=uuid.uuid4().hex
        worker_spec={**self.spec,'_worker_instance_id':instance_id}
        process=self.context.Process(target=self.target,
            args=(slot,gpu_id,request,self.responses,worker_spec),daemon=True)
        process.start();self.processes.append(process);self.requests.append(request)
        self.instances.append(instance_id)
        try:message=self.responses.get(timeout=self.startup_timeout)
        except queue.Empty:
            self._remove_last()
            raise WorkerFailure(f'Worker {slot} startup timed out')
        if (message.get('type')!='ready' or message.get('slot')!=slot or
            message.get('instance_id')!=instance_id):
            self._remove_last()
            raise WorkerFailure(f'Worker {slot} startup failed: {message.get("error",message)}')
        self.ready.append(message)

    def _remove_last(self):
        if not self.processes:return
        process=self.processes.pop();request=self.requests.pop();self.instances.pop()
        if process.is_alive():process.terminate()
        process.join(timeout=10)
        request.close();request.join_thread()
        if len(self.ready)>len(self.processes):self.ready.pop()

    def close(self):
        for request in self.requests:
            try:request.put({'type':'stop'})
            except Exception:pass
        for process in self.processes:
            process.join(timeout=10)
            if process.is_alive():process.terminate();process.join(timeout=5)
        for request in self.requests:
            request.close();request.join_thread()
        if self.responses is not None:
            self.responses.close();self.responses.join_thread()
        self.responses=None
        self.processes=[];self.requests=[];self.instances=[];self.ready=[];self.current_sha=None

    def single_fallback(self,reason):
        self.failures.append({'stage':'runtime','reason':str(reason),
                              'from_workers':self.worker_count,'to_workers':1})
        self.close()
        self.responses=self.context.Queue();self.current_sha=None
        self._start_one(0,self.gpu_ids[0])

    @staticmethod
    def _remember(history,identifier,metadata):
        history[identifier]=metadata
        if len(history)>4096:history.pop(next(iter(history)))

    def _stale(self,message):
        request=message.get('request_id');sync=message.get('sync_id')
        if request in self.retired_requests or sync in self.retired_sync:
            self.stale_messages.append({'type':message.get('type'),'job_id':message.get('job_id'),
                'request_id':request,'dispatch_id':message.get('dispatch_id'),
                'sync_id':sync,'slot':message.get('slot')})
            if len(self.stale_messages)>200:self.stale_messages.pop(0)
            return True
        return False

    def _receive(self,deadline=None):
        timeout=self.job_timeout if deadline is None else max(0.,deadline-time.monotonic())
        try:return self.responses.get(timeout=timeout)
        except queue.Empty:
            dead=[index for index,process in enumerate(self.processes) if not process.is_alive()]
            raise WorkerFailure(f'Worker response timeout; dead workers={dead}')

    def sync_policy(self,policy,policy_sha256):
        if policy_sha256!=_policy_hash(policy):raise ValueError('Parent policy hash mismatch')
        if self.current_sha==policy_sha256:return
        state={key:value.detach().cpu().clone() for key,value in policy.state_dict().items()}
        sync_id=uuid.uuid4().hex
        for request in self.requests:
            request.put({'type':'sync','sync_id':sync_id,'state':state,
                         'policy_sha256':policy_sha256})
        received=set()
        deadline=time.monotonic()+self.job_timeout
        while len(received)<self.worker_count:
            message=self._receive(deadline)
            if self._stale(message):continue
            slot=message.get('slot')
            if (message.get('type')!='sync_ok' or message.get('sync_id')!=sync_id or
                message.get('policy_sha256')!=policy_sha256 or slot in received or
                not isinstance(slot,int) or not 0<=slot<self.worker_count or
                message.get('instance_id')!=self.instances[slot]):
                raise WorkerFailure(f'Policy sync failed: {self._identity(message)}')
            received.add(message['slot'])
        self._remember(self.retired_sync,sync_id,policy_sha256)
        self.current_sha=policy_sha256

    @staticmethod
    def _identity(message):
        return {key:message.get(key) for key in ('type','slot','instance_id','request_id',
            'dispatch_id','sync_id','job_id','policy_sha256','error')}

    def _run_once(self,jobs,policy=None,policy_sha256=None,force_slot=None):
        expected={job['job_id'] for job in jobs}
        if len(expected)!=len(jobs):raise ValueError('Duplicate worker job identifier')
        if policy is not None:self.sync_policy(policy,policy_sha256)
        elif policy_sha256 is not None:raise ValueError('Policy hash without policy')
        request_id=uuid.uuid4().hex
        dispatches={}
        for job in jobs:
            slot=assignment(job,self.worker_count) if force_slot is None else force_slot
            if not 0<=slot<self.worker_count:raise ValueError('Invalid forced worker slot')
            payload={**job,'policy_sha256':policy_sha256 if policy is not None else None}
            dispatch_id=uuid.uuid4().hex
            dispatches[dispatch_id]=(job['job_id'],slot,self.instances[slot])
            self.requests[slot].put({'type':'job','request_id':request_id,
                                     'dispatch_id':dispatch_id,'job':payload})
        results={}
        deadline=time.monotonic()+self.job_timeout*max(1,len(jobs))
        try:
            while len(results)<len(jobs):
                message=self._receive(deadline)
                if self._stale(message):continue
                dispatch_id=message.get('dispatch_id')
                match=dispatches.get(dispatch_id)
                if (message.get('request_id')!=request_id or match is None or
                    (message.get('job_id'),message.get('slot'),message.get('instance_id'))!=match):
                    raise WorkerFailure(f'Unexpected worker response: {self._identity(message)}')
                if message.get('type')=='job_error':
                    if message.get('deterministic'):
                        raise DeterministicWorkerFailure(
                            f'Worker numerical failure: {self._identity(message)}; '
                            f'diagnostics={message.get("diagnostics")}; '
                            f'traceback={message.get("traceback")}')
                    raise WorkerFailure(f'Worker job failed: {self._identity(message)}')
                if (message.get('type')!='result' or
                    message.get('policy_sha256')!=policy_sha256 or
                    message['job_id'] in results):
                    raise WorkerFailure(f'Duplicate or invalid worker result: {self._identity(message)}')
                results[message['job_id']]=(message['record'],message['features'])
                gpu=message['gpu_id'];metrics=self.throughput.setdefault(gpu,{'jobs':0,'seconds':0.,
                    'peak_memory_bytes':0,'minimum_free_bytes':None})
                metrics['jobs']+=1;metrics['seconds']+=message['seconds']
                metrics['peak_memory_bytes']=max(metrics['peak_memory_bytes'],message['peak_memory_bytes'])
                free=message['free_bytes'];metrics['minimum_free_bytes']=(free if metrics['minimum_free_bytes'] is None
                    else min(metrics['minimum_free_bytes'],free))
        finally:
            self._remember(self.retired_requests,request_id,tuple(expected))
        return results

    def run_jobs(self,jobs,*,policy=None,policy_sha256=None,force_slot=None):
        if not jobs:return {}
        try:return self._run_once(jobs,policy,policy_sha256,force_slot)
        except DeterministicWorkerFailure:
            raise
        except WorkerFailure as exc:
            # No caller commits a partial batch. A fresh queue isolates any late old response.
            self.single_fallback(exc)
            return self._run_once(jobs,policy,policy_sha256,
                                  0 if force_slot is not None else None)

    def report(self):
        return {'workers':self.worker_count,'gpus':[item['gpu_id'] for item in self.ready],
                'per_gpu':{str(gpu):{**value,'jobs_per_second':value['jobs']/max(value['seconds'],1e-6)}
                           for gpu,value in self.throughput.items()},
                'worker_failures':self.failures,'stale_messages':self.stale_messages[-50:],
                'policy_sha256':self.current_sha}


def throughput_probe(pool,rows,cfg,budget,*,calibration_available=False,
                     seed_offset=330000000):
    """Two warmups, then four independent development generations per arm."""
    if len(rows)<10:raise ValueError('Need ten development rows for throughput probe')
    def jobs(subset):
        return [{'kind':'probe','job_id':f'probe:{row["task_id"]}',
                 'row':row,'seed':seed_offset+row['task_id']*100,
                 'task_slot':index,'arm':'sweet_fixed:2'} for index,row in enumerate(subset)]
    if pool.worker_count<2:return {'status':'single_gpu','workers':1}
    estimate=budget.estimate('benchmark_arm',10,cfg['default_benchmark_arm_seconds'])
    if not budget.allow('pilot',estimate,calibration_available=calibration_available,
                        margin=cfg['batch_margin_seconds']):
        pool.failures.append({'stage':'probe','reason':'Pilot budget cannot cover throughput probe'})
        pool.single_fallback('Pilot budget cannot cover throughput probe')
        return {'status':'skipped_budget_single','workers':1}
    pool.run_jobs(jobs(rows[:2]))
    if pool.worker_count<2:
        return {'status':'runtime_single_fallback','workers':1,
                'reason':pool.failures[-1]['reason']}
    # Measure dual first, then temporarily route a disjoint cohort to one GPU.
    started=time.monotonic();pool.run_jobs(jobs(rows[6:10]));dual=time.monotonic()-started
    if pool.worker_count<2:
        budget.observe('train_rollout',dual,units=4)
        return {'status':'runtime_single_fallback','workers':1,
                'reason':pool.failures[-1]['reason']}
    # A one-GPU comparison requires suppressing worker 1 assignments, not reloading a model.
    started=time.monotonic();pool.run_jobs(jobs(rows[2:6]),force_slot=0)
    one=time.monotonic()-started
    if pool.worker_count<2:
        budget.observe('train_rollout',one,units=4)
        return {'status':'runtime_single_fallback','workers':1,
                'reason':pool.failures[-1]['reason']}
    # The scheduler is audited separately; conservative fallback handles noisy probes.
    ratio=one/max(dual,1e-6)
    threshold=cfg['dual_gpu']['minimum_speedup']
    result={'status':'dual' if ratio>=threshold else 'single_fallback',
            'single_seconds':one,'dual_seconds':dual,'speedup':ratio,
            'probe_jobs_per_arm':4}
    if ratio<threshold:
        pool.single_fallback(f'Dual GPU speedup below {threshold}x')
    budget.observe('train_rollout',dual if pool.worker_count==2 else one,units=4)
    budget.observe('benchmark_arm',dual if pool.worker_count==2 else one,units=4)
    return result
