"""Single-session, resumable final experiment controller."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
if str(ROOT/'scripts') not in sys.path:sys.path.insert(0,str(ROOT/'scripts'))

import torch

from code_watermarking.overnight.core import prepare,load_state
from code_watermarking.overnight.sft import load_models
from code_watermarking.overnight.grpo import new_policy
from code_watermarking.phase3.policy import SweetStrengthPolicy
from . import analysis,benchmark,calibration,data,export,preflight,report,training
from .workers import InferencePool,throughput_probe,DeterministicWorkerFailure
from .io import atomic_json,atomic_bytes,digest
from .scheduler import Budget

STAGES=('preflight','pilot','main','ablations','calibration','benchmark','report')


def load_benchmark_exclusions(path):
    if path is None:return set()
    row=json.loads(Path(path).read_text(encoding='utf-8'))
    ids=row.get('excluded_task_ids',row.get('task_ids'))
    if not isinstance(ids,list) or any(type(item) is not int for item in ids) or len(ids)!=len(set(ids)):
        raise ValueError('Invalid benchmark exclusion manifest')
    return set(ids)


def install_frozen_benchmark_cohort(source,target,run_hash,excluded_ids):
    if source is None:return
    cohort=json.loads(Path(source).read_text(encoding='utf-8'))
    ids=cohort.get('task_ids')
    if (cohort.get('fingerprint')!=run_hash or not isinstance(ids,list) or
        not ids or len(ids)!=len(set(ids)) or set(ids)&excluded_ids):
        raise ValueError('Frozen benchmark cohort is incompatible or overlaps exclusions')
    target=Path(target)
    if target.exists():
        if json.loads(target.read_text(encoding='utf-8'))!=cohort:
            raise ValueError('Existing benchmark cohort differs from frozen cohort')
    else:atomic_json(target,cohort)


def wanted_stage(name,mode,stage,test_locked):
    allowed={'full':set(STAGES),'training-only':{'pilot','main'},
             'evaluation-only':{'calibration','benchmark','report'}}[mode]
    return (name in allowed and (stage is None or stage==name) and not (
        test_locked and name in ('pilot','main','ablations','calibration')))


def fingerprint(cfg,source,feasible,hours=None):
    # Runtime length is operational, not part of the scientific experiment.
    payload={'config':cfg,'model_revision':source['model']['revision'],
             'tokenizer_sha256':source['model']['tokenizer_sha256'],
             'checkpoint_manifest':source['manifest'],
              'feasibility_sha256':feasible['summary_sha256']}
    if hours is not None:payload['hours']=hours  # Legacy 7.5-hour checkpoint identity.
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def compatible_run_hash(cfg,source,feasible,previous=None):
    current=fingerprint(cfg,source,feasible)
    if previous is None or previous==current:return current
    legacy=fingerprint(cfg,source,feasible,7.5)
    if previous==legacy:return legacy
    raise ValueError('Archive, feasibility or scientific configuration changed during resume')


def _status(out,key,value,budget,stage_started=None):
    path=out/'stage_status.json'
    state=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {
        'stages':{name:{'status':'pending'} for name in STAGES},'runtime_consumed_seconds':0.}
    if stage_started is not None:
        value['seconds']=getattr(budget,'stage_history',{}).get(key,0.)+time.monotonic()-stage_started
    state['stages'][key]=value
    state['runtime_consumed_seconds']=budget.elapsed()
    state['runtime_cumulative_seconds']=getattr(budget,'history_seconds',0.)+budget.elapsed()
    state['runtime_remaining_seconds']=budget.remaining()
    state['throughput_seconds_per_unit']=budget.ema
    atomic_json(path,state)
    return state


def _load_status(out):
    path=out/'stage_status.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def _policy(width,device,learning_rate):
    policy=SweetStrengthPolicy(width,device=device)
    return policy,torch.optim.Adam(policy.parameters(),lr=learning_rate)


def _load_original(out,source,old_cfg):
    lm,tok,head,device,_=load_models(old_cfg,out)
    current=json.loads((out/'manifests/model.json').read_text(encoding='utf-8'))
    previous=source['model']
    if (current['revision'],current['tokenizer_sha256'])!=(previous['revision'],previous['tokenizer_sha256']):
        raise ValueError('OpenCoder model/tokenizer provenance mismatch')
    baseline=out/'baseline_checkpoints'
    original_fingerprint=source['config']['fingerprint']
    head.load_state_dict(load_state(baseline/'checkpoints/sft/best/state.pt',original_fingerprint)['model'])
    head.eval().requires_grad_(False)
    old_policy=new_policy(lm.config.hidden_size,device)
    old_policy.load_state_dict(load_state(baseline/'checkpoints/grpo/latest/state.pt',original_fingerprint)['model'])
    old_policy.eval().requires_grad_(False)
    return lm,tok,head,device,old_policy


def _select_final(out,policy,optimizer,run_hash,cfg,*,allow_trained=True):
    for label in ('best','latest'):
        source_path=out/f'checkpoints/main/{label}/state.pt'
        if not source_path.exists():source_path=out/f'checkpoints/pilot/{label}/state.pt'
        if source_path.exists():
            alias=out/f'checkpoints/{label}/state.pt'
            raw=source_path.read_bytes()
            atomic_bytes(alias,raw)
            atomic_json(alias.with_suffix('.sha.json'),{'sha256':digest(raw)})
    candidates=[('main_best',out/'checkpoints/main/best/state.pt'),
                ('pilot_best',out/'checkpoints/pilot/best/state.pt')]
    if allow_trained:
        from code_watermarking.training.selection import selection_key
        scored=[]
        for label,candidate in candidates:
            if not candidate.exists():continue
            metrics=load_state(candidate,run_hash).get('selection_metrics')
            if metrics:scored.append((selection_key(metrics),label,candidate))
        if scored:
            _,label,path=max(scored,key=lambda item:(item[0],item[1]))
        else:
            label,path=('pilot_latest',out/'checkpoints/pilot/latest/state.pt')
            if not path.exists():label,path=('initial',out/'checkpoints/initial/state.pt')
    else:label,path=('initial',out/'checkpoints/initial/state.pt')
    if not path.exists():raise FileNotFoundError('No adaptive SWEET policy checkpoint')
    state=training.load_policy(path,policy,optimizer,run_hash)
    selection={'source':label,'source_path':str(path),'source_policy_sha256':state['policy_sha256'],
               'source_cursor':state.get('cursor',0),'optimizer_updates':state.get('optimizer_updates',0),
               'selection_metrics':state.get('selection_metrics'),
               'train_task_ids':state.get('train_task_ids',[]),
               'validation_task_ids':state.get('validation_task_ids',[]),
               'selection_rule':'development reward, coverage, correctness, detectability, robustness; earlier cursor wins ties',
               'selection_uses_final_test':False}
    selected=out/'checkpoints/selected/state.pt'
    replace_selected=False
    if selected.exists():
        existing=load_state(selected,run_hash)
        if existing['selection']['source_policy_sha256']!=selection['source_policy_sha256']:
            if any((out/'benchmark/records').glob('*.json')):
                raise ValueError('Selected checkpoint changed after test generation began; start a new run')
            replace_selected=True
    else:replace_selected=True
    if replace_selected:
        training.save_policy(selected,policy,optimizer,run_hash,selection=selection,
            cursor=selection['source_cursor'],optimizer_updates=selection['optimizer_updates'],
            model_revision=cfg['model_revision'],tokenizer_sha256=cfg['tokenizer_sha256'],
            policy_config={'features':['hidden_state','entropy','green_mass','position'],
                           'strength_bounds':cfg['strength_bounds']},
            reward_config=cfg['reward'])
    reloaded=training.load_policy(selected,policy,optimizer,run_hash)
    if reloaded['policy_sha256']!=selection['source_policy_sha256']:
        raise ValueError('Selected checkpoint reload failed')
    atomic_json(out/'training/final_checkpoint_selection.json',selection)
    return selection


def run(cfg,archive,feasibility,out,*,hours=9.5,resume=False,preflight_only=False,
        dry_run=False,stage=None,calibration_path=None,fpr_validation_path=None,
        preelapsed_seconds=0.,single_gpu=False,mode='full',pilot_minutes=None,
        main_minutes=None,benchmark_minutes=None,report_minutes=None,
        exclude_cohort=None,frozen_benchmark_cohort=None):
    out=Path(out)
    if mode not in ('full','training-only','evaluation-only'):raise ValueError('Invalid execution mode')
    if mode!='full' and stage is not None:raise ValueError('Stage and execution mode cannot be combined')
    cfg=copy.deepcopy(cfg)
    cfg['trajectory_precision']='fp32_v2'
    if hours>9.5 or hours<=0:raise ValueError('Use at most 9.5 internal hours')
    if preelapsed_seconds<0:raise ValueError('Preelapsed session time cannot be negative')
    if out.exists() and any(out.iterdir()) and not resume and not dry_run:
        raise FileExistsError('Run output already exists; specify --resume')
    out.mkdir(parents=True,exist_ok=True)
    existing=_load_status(out)
    if (resume and not dry_run and not preflight_only and stage is None and existing and
        all(existing['stages'].get(name,{}).get('status') in ('complete','skipped') for name in STAGES)):
        return existing
    # A fresh Kaggle session has its own wall-clock budget. Prior work remains in stage history.
    minutes=dict(cfg['stage_minutes'])
    if mode=='training-only':
        minutes['benchmark']=minutes['report']=minutes['calibration']=minutes['ablations']=0
        if pilot_minutes is not None:minutes['pilot']=pilot_minutes
        if main_minutes is not None:minutes['main']=main_minutes
    if mode=='evaluation-only':
        if benchmark_minutes is not None:minutes['benchmark']=benchmark_minutes
        if report_minutes is not None:minutes['report']=report_minutes
    if any(value is not None and value<=0 for value in
           (pilot_minutes,main_minutes,benchmark_minutes,report_minutes)):
        raise ValueError('Operational stage budgets must be positive')
    budget=Budget(hours*60,minutes,hard_minutes=(hours+.5)*60,
                  consumed=preelapsed_seconds)
    budget.history_seconds=(existing.get('runtime_cumulative_seconds',
        existing.get('runtime_consumed_seconds',0.)) if existing else 0.)
    budget.stage_history={name:existing['stages'].get(name,{}).get('seconds',0.)
                          for name in STAGES} if existing else {}
    if existing and existing.get('config_sha256'):
        initial_hash=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
        if existing['config_sha256']!=initial_hash:raise ValueError('Configuration changed during resume')
    if dry_run:
        checked=preflight.run(cfg,archive,feasibility,out,dry=True)
        report_value={'dry_run':'passed','feasibility_records':checked['feasibility_records'],
                      'model_revision':checked['original_model']['revision'],
                      'stages':list(STAGES),'would_load_model':False,'would_train':False}
        atomic_json(out/'dry_run.json',report_value)
        return report_value
    if stage=='report':
        prior=json.loads((out/'calibration/detector_thresholds.json').read_text(encoding='utf-8')) if (
            out/'calibration/detector_thresholds.json').exists() else None
        summary,metrics,records=analysis.analyze(out,prior)
        report.figures(out,metrics,records,{},{});report.tables_and_report(out,summary,metrics,{}, {},prior,
            (_load_status(out) or {}).get('stages',{}))
        return export.export_all(out)
    preflight.validate_config(cfg)
    if stage is not None and stage not in STAGES:raise ValueError('Unknown individual stage')
    if budget.hard_remaining()<=0:raise TimeoutError('Hard wall-clock limit exhausted')
    alarm_armed=False
    if hasattr(signal,'setitimer') and os.name=='posix':
        def hard_deadline(signum,frame):
            raise TimeoutError('Hard wall-clock limit reached')
        signal.signal(signal.SIGALRM,hard_deadline)
        signal.setitimer(signal.ITIMER_REAL,budget.hard_remaining())
        alarm_armed=True
    status=existing or {'stages':{name:{'status':'pending'} for name in STAGES},
                        'runtime_consumed_seconds':0.}
    status['config_sha256']=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    atomic_json(out/'stage_status.json',status)
    budget.begin('preflight')
    stage_start=time.monotonic()
    context=None;source=None;feasible=None;run_hash=None;pool=None
    current_stage='preflight'
    try:
        checked,grader,source,feasible=preflight.run(cfg,archive,feasibility,out)
        cfg=copy.deepcopy(cfg)
        cfg['model_revision']=source['model']['revision']
        cfg['tokenizer_sha256']=source['model']['tokenizer_sha256']
        run_hash=fingerprint(cfg,source,feasible)
        hash_path=out/'run_fingerprint.json'
        if hash_path.exists():
            previous=json.loads(hash_path.read_text(encoding='utf-8'))
            run_hash=compatible_run_hash(cfg,source,feasible,previous['sha256'])
            # Keep the exact identity in existing policy and rollout files.
        atomic_json(hash_path,{'sha256':run_hash,'feasibility_sha256':feasible['summary_sha256'],
                              'original_model':source['model'],
                              'identity_version':'legacy_7.5h' if run_hash!=fingerprint(cfg,source,feasible) else 'scientific_v2'})
        import yaml
        (out/'config_resolved.yaml').write_text(yaml.safe_dump(cfg,sort_keys=True),encoding='utf-8')
        old_cfg=copy.deepcopy(source['config']['config'])
        old_cfg['grpo']['max_tokens']=cfg['max_new_tokens']
        old_cfg['grpo']['entropy_threshold']=cfg['entropy_threshold']
        environment_path=out/'environment.json'
        environment=json.loads(environment_path.read_text(encoding='utf-8'))
        if cfg.get('worker_mode'):
            lm=tok=head=old_policy=None;device='cpu';width=cfg.get('policy_hidden_size',2240)
            environment['model_loading']='persistent per-GPU workers; initialized in pilot budget'
        else:
            lm,tok,head,device,old_policy=_load_original(out,source,old_cfg)
            width=lm.config.hidden_size
            environment['loaded_model']=json.loads((out/'manifests/model.json').read_text(encoding='utf-8'))
            environment['cuda_precision']=str(next(lm.parameters()).dtype)
        atomic_json(environment_path,environment)
        splits=prepare(old_cfg,out,include_test=False)
        cohorts=data.choose_cohorts(splits,feasible['cohort']['task_ids'],grader,cfg)
        calibration_available=bool(calibration_path and fpr_validation_path)
        external_cohorts=(calibration.validate_cohorts(calibration_path,fpr_validation_path,
            out/'manifests/dataset.json') if calibration_available else None)
        atomic_json(out/'training/cohorts.json',{'dataset_revision':
            json.loads((out/'manifests/dataset.json').read_text(encoding='utf-8'))['revision'],
            'feasibility_task_ids':feasible['cohort']['task_ids'],
            **{name:[row['task_id'] for row in rows] for name,rows in cohorts.items()},
            'final_test_used':False})
        cache={};context=(lm,tok,device,grader,cfg,cache,out)
        def ensure_pool(*,probe=False):
            nonlocal pool
            if not cfg.get('worker_mode'):return None
            if pool is None:
                available=torch.cuda.device_count()
                requested=cfg.get('dual_gpu',{}).get('gpu_ids',[0,1])
                gpu_ids=tuple(gpu for gpu in requested if gpu<available)
                if single_gpu or not cfg.get('dual_gpu',{}).get('enabled',True):gpu_ids=gpu_ids[:1]
                previous_probe=out/'training/throughput_probe.json'
                if previous_probe.exists() and json.loads(previous_probe.read_text(encoding='utf-8')).get('status')!='dual':
                    gpu_ids=gpu_ids[:1]
                if not gpu_ids:raise RuntimeError('No configured CUDA device is available')
                spec={'output':str(out),'old_cfg':old_cfg,'cfg':cfg,
                      'original_fingerprint':source['config']['fingerprint'],
                      'model_provenance':source['model']}
                options=cfg.get('dual_gpu',{})
                try:
                    pool=InferencePool(spec,gpu_ids=gpu_ids,
                        startup_timeout=options.get('startup_timeout_seconds',300),
                        job_timeout=options.get('job_timeout_seconds',300))
                except Exception:
                    if len(gpu_ids)>1:
                        pool=InferencePool(spec,gpu_ids=(gpu_ids[1],),
                            startup_timeout=options.get('startup_timeout_seconds',300),
                            job_timeout=options.get('job_timeout_seconds',300))
                    else:raise
                environment['inference_workers']=pool.ready
                atomic_json(environment_path,environment)
            if probe and not (out/'training/throughput_probe.json').exists():
                result=throughput_probe(pool,cohorts['selection'][:10],cfg,budget,
                                        calibration_available=calibration_available)
                atomic_json(out/'training/throughput_probe.json',result)
                environment['throughput_probe']=result
                environment['worker_performance']=pool.report()
                atomic_json(environment_path,environment)
            return pool
        initial,initial_optimizer=_policy(width,device,cfg['pilot']['lr'])
        initial_path=out/'checkpoints/initial/state.pt'
        if not initial_path.exists():
            training.save_policy(initial_path,initial,initial_optimizer,run_hash,cursor=0,
                optimizer_updates=0,initialization='zero_linear_strength_policy',
                model_revision=cfg['model_revision'],tokenizer_sha256=cfg['tokenizer_sha256'])
        else:training.load_policy(initial_path,initial,initial_optimizer,run_hash)
        # Model loading belongs to setup, leaving the pilot's 25 minutes for probe and rollouts.
        if cfg.get('worker_mode'):ensure_pool(probe=False)
        _status(out,'preflight',{'status':'complete','model_revision':cfg['model_revision'],
            'dataset_disjoint':True,'wasi_fuel':checked['wasi_fuel']},budget,stage_start)
        if preflight_only:
            if cfg.get('worker_mode'):ensure_pool(probe=False)
            return checked
        training_results={};ablation_results={};pilot_ok=False
        test_locked=any((out/'benchmark/records').glob('*.json'))
        if test_locked and (stage in ('pilot','main','ablations','calibration') or mode=='training-only'):
            raise ValueError('Training and detector thresholds are frozen after held-out generation begins')
        wanted=lambda name:wanted_stage(name,mode,stage,test_locked)
        if wanted('pilot'):
            current_stage='pilot'
            budget.begin('pilot')
            started=time.monotonic()
            executor=ensure_pool(probe=True)
            pilot_policy,pilot_optimizer=_policy(width,device,cfg['pilot']['lr'])
            try:
                pilot_result=training.train('pilot',cohorts['pilot'],cohorts['selection'],pilot_policy,pilot_optimizer,
                    context,budget,run_hash,cfg['pilot'],resume=resume,
                    calibration_available=calibration_available,executor=executor,
                    progress=lambda item:_status(out,'pilot',{'status':'running',**item},budget,started))
                pilot_ok,checks=training.pilot_passed(pilot_result,cfg,
                    feasible['summary']['methods']['sweet_fixed:2']['functional_correctness'])
                pilot_result['continuation_checks']=checks;pilot_result['continuation_allowed']=pilot_ok
                training_results['pilot']=pilot_result['metrics']
                _status(out,'pilot',{'status':pilot_result['status'],'continuation_allowed':pilot_ok,
                    'checks':checks,'completed_batches':pilot_result['completed_batches'],
                    'optimizer_updates':pilot_result['optimizer_updates'],
                    'completed_generation_identifiers':pilot_result['completed_generation_identifiers']},budget,started)
            except (RuntimeError,ValueError) as pilot_error:
                pilot_ok=False
                metrics_path=out/'training/pilot_metrics.json'
                if metrics_path.exists():training_results['pilot']=json.loads(metrics_path.read_text(encoding='utf-8'))
                _status(out,'pilot',{'status':'failed','continuation_allowed':False,
                    'error_type':type(pilot_error).__name__,'error':str(pilot_error),
                    'baseline_evaluation_continues':mode=='full' and not isinstance(
                        pilot_error,DeterministicWorkerFailure)},budget,started)
                if mode=='training-only' or isinstance(pilot_error,DeterministicWorkerFailure):raise
        else:
            prior=(_load_status(out) or status)['stages']['pilot']
            pilot_ok=prior.get('continuation_allowed',False)
            path=out/'training/pilot_metrics.json'
            if path.exists():training_results['pilot']=json.loads(path.read_text(encoding='utf-8'))
        pilot_path=out/'checkpoints/pilot/latest/state.pt'
        main_failed=False
        if wanted('main'):
            current_stage='main'
            budget.begin('main')
            started=time.monotonic()
            if pilot_ok and pilot_path.exists():
                try:
                    executor=ensure_pool()
                    main_policy,main_optimizer=_policy(width,device,cfg['main']['lr'])
                    pilot_state=training.load_policy(pilot_path,main_policy,main_optimizer,run_hash)
                    result=training.train('main',cohorts['main'],cohorts['selection'],main_policy,main_optimizer,
                        context,budget,run_hash,cfg['main'],resume=resume,
                        calibration_available=calibration_available,initial_label='pilot_latest',executor=executor,
                        initial_optimizer_updates=pilot_state['optimizer_updates'],
                        progress=lambda item:_status(out,'main',{'status':'running',**item},budget,started))
                    training_results['main']=result['metrics']
                    _status(out,'main',{'status':result['status'],'completed_batches':result['completed_batches'],
                        'optimizer_updates':result['optimizer_updates'],
                        'completed_generation_identifiers':result['completed_generation_identifiers']},budget,started)
                except (RuntimeError,ValueError) as main_error:
                    main_failed=True
                    metrics_path=out/'training/main_metrics.json'
                    if metrics_path.exists():training_results['main']=json.loads(metrics_path.read_text(encoding='utf-8'))
                    _status(out,'main',{'status':'failed','error_type':type(main_error).__name__,
                        'error':str(main_error),'baseline_evaluation_continues':mode=='full' and not isinstance(
                            main_error,DeterministicWorkerFailure)},budget,started)
                    if mode=='training-only' or isinstance(main_error,DeterministicWorkerFailure):raise
            else:_status(out,'main',{'status':'skipped','reason':'Pilot continuation safeguards failed'},budget,started)
        else:
            path=out/'training/main_metrics.json'
            if path.exists():training_results['main']=json.loads(path.read_text(encoding='utf-8'))
        if mode=='training-only':
            final_policy,final_optimizer=_policy(width,device,cfg['main']['lr'])
            _select_final(out,final_policy,final_optimizer,run_hash,cfg,allow_trained=pilot_ok)
            return _load_status(out)
        if wanted('ablations'):
            current_stage='ablations'
            budget.begin('ablations')
            started=time.monotonic()
            if pilot_ok and pilot_path.exists() and not main_failed:
                executor=ensure_pool()
                modes=[('correctness',{'mode':'correctness'}),
                       ('detection',{'mode':'reliable_adjusted','beta':0.}),
                       ('full',{'mode':'average_worst'})]
                estimate_per_task=budget.estimate('train_rollout',8*len(modes),cfg['default_rollout_seconds'])
                affordable=int(max(0.,budget.stage_remaining('ablations')-600)/max(estimate_per_task,1.))
                n=min(len(cohorts['ablation']),affordable)
                if n<cfg['ablations']['tasks']:
                    modes=modes[1:]
                    estimate_per_task=budget.estimate('train_rollout',8*len(modes),cfg['default_rollout_seconds'])
                    n=min(len(cohorts['ablation']),int(max(0.,budget.stage_remaining('ablations')-600)/max(estimate_per_task,1.)))
                ablation_rows=cohorts['ablation'][:n]
                for name,changes in modes:
                    if not ablation_rows:break
                    settings=copy.deepcopy(cfg['ablations']);settings['batch_tasks']=len(ablation_rows)
                    mode_cfg={**cfg['reward'],**changes}
                    independent_hash=hashlib.sha256((run_hash+name+json.dumps(mode_cfg,sort_keys=True)).encode()).hexdigest()
                    policy,optimizer=_policy(width,device,settings['lr'])
                    pilot_state=training.load_policy(pilot_path,policy,optimizer,run_hash)
                    init_hash=training.policy_hash(policy)
                    try:
                        result=training.train(f'ablation_{name}',ablation_rows,cohorts['selection'],policy,optimizer,
                            context,budget,independent_hash,settings,resume=resume,reward_cfg=mode_cfg,
                            calibration_available=calibration_available,initial_label='same_pilot_latest',executor=executor,
                            budget_stage='ablations',initial_optimizer_updates=pilot_state['optimizer_updates'],
                            progress=lambda item:_status(out,'ablations',{'status':'running',
                                'variant':name,**item},budget,started))
                    except (RuntimeError,ValueError) as ablation_error:
                        ablation_results[name]={'status':'failed','error_type':type(ablation_error).__name__,
                            'error':str(ablation_error),'initial_policy_sha256':init_hash,
                            'task_ids':[r['task_id'] for r in ablation_rows],
                            'fingerprint':independent_hash}
                        break
                    ablation_results[name]={'status':result['status'],'rollouts':result['rollouts'],
                        'optimizer_updates':result['optimizer_updates'],'mean_reward':
                            result['metrics'][-1]['reward_mean'] if result['metrics'] else None,
                        'development_common_reward':result['selection_history'][-1]['mean_reward']
                            if result['selection_history'] else None,
                        'initialization':'pilot_latest','initial_policy_sha256':init_hash,
                        'task_ids':[r['task_id'] for r in ablation_rows],
                        'seed_offset':settings['seed_offset']}
                    ablation_results[name]['fingerprint']=independent_hash
                    ablation_results[name]['completed_generation_identifiers']=result['completed_generation_identifiers']
                    training_results[f'ablation_{name}']=result['metrics']
                statuses=[r['status'] for r in ablation_results.values()]
                if len({r['initial_policy_sha256'] for r in ablation_results.values()})>1:
                    raise ValueError('Ablation policies did not share the same initialization')
                if statuses and all(x=='complete' for x in statuses) and len({(
                    r['rollouts'],r['optimizer_updates']) for r in ablation_results.values()})>1:
                    raise ValueError('Completed ablations have unmatched training budgets')
                state='complete' if len(statuses)==len(modes) and all(x=='complete' for x in statuses) else 'partial'
                _status(out,'ablations',{'status':state,'variants':ablation_results},budget,started)
            else:_status(out,'ablations',{'status':'skipped','reason':
                'Main training failed; evaluation reserve protected' if main_failed else
                'Pilot continuation safeguards failed'},budget,started)
        else:
            ablation_results=(_load_status(out) or status)['stages']['ablations'].get('variants',{})
        atomic_json(out/'ablations/status.json',ablation_results)
        threshold_result=None
        if wanted('calibration'):
            current_stage='calibration'
            budget.begin('calibration')
            started=time.monotonic()
            if calibration_available:
                executor=ensure_pool()
                cal_rows,val_rows,provenance=external_cohorts
                try:
                    threshold_result=calibration.run(cal_rows,val_rows,provenance,context,old_cfg,
                        old_policy,head,budget,cfg,run_hash,
                        progress=lambda item:_status(out,'calibration',{'status':'running',**item},budget,started),
                        executor=executor)
                    _status(out,'calibration',{'status':'complete' if threshold_result['complete'] else 'partial',
                        'calibration_count':threshold_result['calibration_count'],
                        'validation_count':threshold_result['validation_count']},budget,started)
                except (RuntimeError,ValueError) as calibration_error:
                    _status(out,'calibration',{'status':'failed','error_type':type(calibration_error).__name__,
                        'error':str(calibration_error),'benchmark_continues_without_verified_threshold':True},
                        budget,started)
            else:_status(out,'calibration',{'status':'skipped',
                    'reason':'Independent calibration and FPR-validation manifests unavailable'},budget,started)
        calibration_file=out/'calibration/detector_thresholds.json'
        if threshold_result is None and calibration_file.exists():
            threshold_result=json.loads(calibration_file.read_text(encoding='utf-8'))
        final_policy,final_optimizer=_policy(width,device,cfg['main']['lr'])
        selected=_select_final(out,final_policy,final_optimizer,run_hash,cfg,
                               allow_trained=pilot_ok)
        initial_policy,_=_policy(width,device,cfg['pilot']['lr'])
        training.load_policy(initial_path,initial_policy,None,run_hash)
        policies={'sweet_initial':initial_policy,'sweet_trained':final_policy}
        for name,item in ablation_results.items():
            if item.get('status')!='complete' or not item.get('fingerprint'):continue
            path=out/f'checkpoints/ablation_{name}/best/state.pt'
            if not path.exists():path=out/f'checkpoints/ablation_{name}/latest/state.pt'
            if not path.exists():continue
            candidate,_=_policy(width,device,cfg['ablations']['lr'])
            training.load_policy(path,candidate,None,item['fingerprint'])
            policies[f'ablation_{name}']=candidate
        if wanted('benchmark'):
            current_stage='benchmark'
            budget.begin('benchmark')
            started=time.monotonic()
            executor=ensure_pool()
            excluded_ids=load_benchmark_exclusions(exclude_cohort)
            benchmark_cohort=out/'benchmark/cohort.json'
            install_frozen_benchmark_cohort(frozen_benchmark_cohort,benchmark_cohort,
                                            run_hash,excluded_ids)
            heldout=data.heldout_rows(grader,cfg,[*splits['train'],*splits['validation'],*splits['calibration']],
                                      excluded_task_ids=excluded_ids)
            arms=list(benchmark.ESSENTIAL)
            if not pilot_ok or selected['source']=='initial':arms.remove('sweet_trained')
            optional_cost=budget.estimate('benchmark_arm',
                len(heldout)*(len(arms)+len(benchmark.OPTIONAL))*cfg['benchmark']['seeds_per_task'],
                cfg['default_benchmark_arm_seconds'])
            if cfg['benchmark']['include_optional_when_affordable'] and optional_cost<budget.stage_remaining('benchmark')-600:
                arms.extend(benchmark.OPTIONAL)
            ablation_arms=sorted(name for name in policies if name.startswith('ablation_'))
            ablation_cost=budget.estimate('benchmark_arm',
                len(heldout)*(len(arms)+len(ablation_arms))*cfg['benchmark']['seeds_per_task'],
                cfg['default_benchmark_arm_seconds'])
            if ablation_arms and ablation_cost<budget.stage_remaining('benchmark')-600:
                arms.extend(ablation_arms)
            if benchmark_cohort.exists():
                arms=json.loads(benchmark_cohort.read_text(encoding='utf-8'))['arms']
            benchmark_result=benchmark.run(heldout,context,old_cfg,old_policy,head,policies,
                budget,cfg,run_hash,arms=arms,executor=executor,
                progress=lambda item:_status(out,'benchmark',{'status':'running',**item},budget,started))
            _status(out,'benchmark',benchmark_result,budget,started)
        if wanted('report'):
            current_stage='report'
            budget.begin('report')
            started=time.monotonic()
            summary,metrics,records=analysis.analyze(out,threshold_result)
            figures,skipped=report.figures(out,metrics,records,training_results,ablation_results)
            report.tables_and_report(out,summary,metrics,training_results,ablation_results,
                threshold_result,(_load_status(out) or status)['stages'])
            _status(out,'report',{'status':'complete','figures':figures,'skipped_figures':skipped},budget,started)
            summary.update(stage_status=(_load_status(out) or status)['stages'],
                selected_checkpoint=selected,
                calibration_counts={'calibration':threshold_result.get('calibration_count',0),
                    'fpr_validation':threshold_result.get('validation_count',0)} if threshold_result else None,
                figures=figures,skipped_figures=skipped)
            atomic_json(out/'run_summary.json',summary)
        return _load_status(out)
    except Exception as exc:
        previous=(_load_status(out) or {}).get('stages',{}).get(current_stage,{})
        _status(out,current_stage,{'status':'failed','error_type':type(exc).__name__,
            'error':str(exc),'previous_status':previous.get('status')},budget,
            budget.stage_started.get(current_stage))
        atomic_json(out/'pipeline_error.json',{'type':type(exc).__name__,'message':str(exc),
            'runtime_consumed_seconds':budget.elapsed()})
        raise
    finally:
        # Export useful partial artifacts after exceptions or stage budget cutoffs.
        if pool is not None:
            try:
                atomic_json(out/'training/worker_performance.json',pool.report())
                pool.close()
            except Exception as worker_close_error:
                atomic_json(out/'training/worker_close_error.json',{'error':str(worker_close_error)})
        try:
            exported=export.export_all(out)
            atomic_json(out/'export_status.json',exported)
        except Exception as export_error:
            atomic_json(out/'export_error.json',{'type':type(export_error).__name__,
                                                 'message':str(export_error)})
        if alarm_armed:signal.setitimer(signal.ITIMER_REAL,0)


def synthetic_smoke(out,cfg):
    """Exercise all orchestration outputs with mocked generation and grading."""
    import numpy as np
    from code_watermarking.phase3.policy import sample_action
    from code_watermarking.phase3.evidence import summarize_evidence
    from code_watermarking.phase3.runtime import ATTACKS
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cfg=copy.deepcopy(cfg);cfg['model_revision']='synthetic';cfg['tokenizer_sha256']='synthetic'
    cfg['benchmark'].update(min_tasks=3,max_tasks=3,seeds_per_task=1)
    cfg['calibration']['minimum_provisional']=1
    cfg['batch_margin_seconds']=0
    budget=Budget(570,cfg['stage_minutes'],clock=time.monotonic)
    stages={name:{'status':'pending','synthetic':True} for name in STAGES}
    class FakeGrader:backend='synthetic'
    context=(None,None,'cpu',FakeGrader(),cfg,{},out)
    def mock_score(seed,method):
        green=(method!='unwatermarked' and seed%2==0)
        return summarize_evidence([{'green':green or i%2==0,
            'green_probability_mass':.5,'green_set_cardinality':5} for i in range(24)])
    def mock_generate(row,lm,tok,device,seed,settings,*,policy=None,fixed_bias=None,
                      action_mode='sampled'):
        feature=np.ones((1,7),dtype=np.float16)
        action=sample_action(policy,torch.from_numpy(feature[0]).float(),
            torch.Generator().manual_seed(seed),(0.,4.)) if policy else None
        record={'task_id':row['task_id'],'seed':seed,'method':'sweet_adaptive' if policy else
            f'sweet_fixed:{fixed_bias:g}','decisions':[action] if action else [],
            'generated_token_count':24,'source':'def f(): return 1\n','token_ids':[1,2,3]}
        return record,feature if policy else np.empty((0,0),dtype=np.float16)
    def mock_assess(record,row,lm,tok,head,device,grader,settings,cache):
        methods=('green_red','sweet','codetracer') if record['method']=='unwatermarked' else (
            analysis.native_detector(record['method']),)
        score=mock_score(record['seed'],record['method'])
        item={'score':score,'passed':record['seed']%2==0,'transform_status':'unchanged',
              'source':record['source']}
        record['evaluations']={method:{'original':item,'attacks':{attack:item for attack in ATTACKS}}
                               for method in methods}
        return record
    def mock_phase2(row,lm,tok,head,policy,device,seed,method,old_cfg,protocol='chat'):
        record={'task_id':row['task_id'],'seed':seed,'method':method,'source':'def f(): return 1\n',
                'generated_token_count':24,'decisions':[],'token_ids':[1,2,3]}
        return record,np.empty((0,0),dtype=np.float16)
    def mock_score_source(source,tok,lm,device,**kwargs):
        return mock_score(len(source), 'unwatermarked')
    originals=(training.generate_sweet,training.assess_record,
               calibration.phase2_generate,calibration.score_source,benchmark.generate_arm)
    def mock_arm(arm,row,seed,context,old_cfg,old_policy,head,policies):
        record,_=mock_generate(row,None,None,'cpu',seed,cfg,policy=policies.get(arm),
                               fixed_bias=2. if arm.startswith('sweet_fixed:') else None) if (
                               arm.startswith('sweet_') or arm.startswith('ablation_')) else mock_phase2(
                               row,None,None,None,None,'cpu',seed,arm,{})
        record['method']=arm;mock_assess(record,row,None,None,None,'cpu',FakeGrader(),cfg,{})
        return record
    training.generate_sweet=mock_generate;training.assess_record=mock_assess
    calibration.phase2_generate=mock_phase2;calibration.score_source=mock_score_source
    benchmark.generate_arm=mock_arm
    try:
        fingerprint_value='synthetic'
        rows=[{'task_id':i,'text':f'synthetic task {i}','entry':'f'} for i in range(3)]
        initial,init_optimizer=_policy(4,'cpu',1e-3)
        training.save_policy(out/'checkpoints/initial/state.pt',initial,init_optimizer,
            fingerprint_value,cursor=0,optimizer_updates=0)
        stages['preflight']={'status':'complete','synthetic':True}
        small={**cfg['pilot'],'group_size':2,'batch_tasks':1,'selection_every_batches':2,
               'updates':1,'lr':1e-3}
        budget.begin('pilot')
        pilot_policy,pilot_optimizer=_policy(4,'cpu',1e-3)
        pilot=training.train('pilot',rows[:2],rows[2:],pilot_policy,pilot_optimizer,context,
            budget,fingerprint_value,small)
        stages['pilot']={'status':pilot['status'],'synthetic':True}
        budget.begin('main')
        main_policy,main_optimizer=_policy(4,'cpu',1e-3)
        training.load_policy(out/'checkpoints/pilot/latest/state.pt',main_policy,main_optimizer,fingerprint_value)
        main=training.train('main',rows[:2],rows[2:],main_policy,main_optimizer,context,
            budget,fingerprint_value,small)
        stages['main']={'status':main['status'],'synthetic':True}
        budget.begin('ablations')
        ablations={}
        initialization_hashes={}
        for label,mode in (('detection','reliable_adjusted'),('full','average_worst')):
            policy,optimizer=_policy(4,'cpu',1e-3)
            training.load_policy(out/'checkpoints/pilot/latest/state.pt',policy,optimizer,fingerprint_value)
            initialization_hashes[label]=training.policy_hash(policy)
            reward_cfg={**cfg['reward'],'mode':mode,'beta':0. if label=='detection' else .5}
            result=training.train(f'ablation_{label}',rows[:2],rows[2:],policy,optimizer,
                context,budget,fingerprint_value,small,reward_cfg=reward_cfg,budget_stage='ablations')
            ablations[label]={'status':result['status'],'development_common_reward':
                result['selection_history'][-1]['mean_reward'] if result['selection_history'] else None}
        if len(set(initialization_hashes.values()))!=1:raise ValueError('Synthetic ablation initialization mismatch')
        atomic_json(out/'ablations/initialization.json',initialization_hashes)
        stages['ablations']={'status':'complete','synthetic':True}
        budget.begin('calibration')
        specs=[{'source_id':str(i),'source_dataset':'synthetic','source_revision':'one',
                'split':'train','text':f'synthetic calibration {i}','entry':'f'} for i in range(3)]
        cal=calibration.run(specs,specs,{'synthetic':True},context,{},None,None,budget,cfg,
                            fingerprint_value)
        stages['calibration']={'status':'complete' if cal['complete'] else 'partial','synthetic':True}
        budget.begin('benchmark')
        final,final_optimizer=_policy(4,'cpu',1e-3)
        _select_final(out,final,final_optimizer,fingerprint_value,cfg)
        policies={'sweet_initial':initial,'sweet_trained':final}
        methods=('unwatermarked','green_red','sweet_fixed:2','codetracer_latest',
                 'sweet_initial','sweet_trained')
        bench=benchmark.run(rows,context,{},None,None,policies,budget,cfg,fingerprint_value,arms=methods)
        stages['benchmark']={'status':bench['status'],'synthetic':True}
        budget.begin('report')
        summary,metrics,records=analysis.analyze(out,cal)
        training_metrics={'pilot':pilot['metrics'],'main':main['metrics']}
        generated,skipped=report.figures(out,metrics,records,training_metrics,ablations)
        report.tables_and_report(out,summary,metrics,training_metrics,ablations,cal,stages)
        stages['report']={'status':'complete','synthetic':True}
        atomic_json(out/'stage_status.json',{'stages':stages,'runtime_consumed_seconds':budget.elapsed(),
                                          'synthetic':True})
        exported=export.export_all(out)
        atomic_json(out/'synthetic_smoke.json',{'status':'complete','stages':list(STAGES),
                    'mocked_generation':True,'mocked_grading':True,'figures':generated,
                    'skipped_figures':skipped,'exported':exported})
        return {'status':'complete','records':len(records),'stages':list(STAGES),
                'results_zip':exported['results']['path']}
    finally:
        (training.generate_sweet,training.assess_record,calibration.phase2_generate,
         calibration.score_source,benchmark.generate_arm)=originals
