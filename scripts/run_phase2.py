"""Resumable, development-only Kaggle diagnostics. Never trains or touches MBPP test."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def bootstrap(archive_path, target):
    """Extract only SFT best and the two tiny policy states; verify every byte."""
    with zipfile.ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read('checkpoint_manifest.json'))
        cfg = json.loads(archive.read('configs/run_config.json'))
        for name in ('checkpoints/sft/best/state.pt', 'checkpoints/grpo/best/state.pt',
                     'checkpoints/grpo/latest/state.pt'):
            dest = target / name
            expected = manifest[name]
            if dest.exists():
                with dest.open('rb') as stream:
                    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                if digest != expected:
                    raise ValueError(f'Existing checkpoint mismatch: {dest}')
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                temp = dest.with_suffix('.tmp')
                h = hashlib.sha256()
                with archive.open(name) as source, temp.open('wb') as sink:
                    for block in iter(lambda: source.read(4 * 1024 * 1024), b''):
                        sink.write(block); h.update(block)
                if h.hexdigest() != expected:
                    temp.unlink(); raise ValueError(f'Checkpoint SHA-256 mismatch: {name}')
                os.replace(temp, dest)
            write_json(dest.with_suffix('.sha.json'), {'sha256': expected})
    return cfg


def _record_path(out, protocol, method, task):
    return out / 'records' / f'{protocol}_{method.replace(":", "_")}_{task}.json'


def _calibration_rows(settings, splits, args):
    manifest=args.calibration_manifest or settings.get('calibration_manifest')
    if not manifest:
        return splits['calibration'][:settings['calibration_prompts']], 'MBPP validation remainder'
    source=Path(manifest)
    rows=[json.loads(line) for line in source.read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(rows)<300 or len({r['source_id'] for r in rows})!=len(rows):
        raise ValueError('External calibration needs at least 300 distinct source_id prompts')
    if any(not all(k in r for k in ('text','entry','source_dataset','split')) or
           r['split'].lower()=='test' or
           any(k in r for k in ('code','reference','reference_solution','test_list','host_tests','solution'))
           for r in rows):
        raise ValueError('Calibration rows need text, entry, source_dataset and a non-test split')
    result=[]
    for i,row in enumerate(rows):
        result.append({'task_id':1_000_000+i,'text':row['text'],'entry':row['entry'],
                       'host_tests':None,'split':'calibration','source_id':row['source_id'],
                       'source_dataset':row['source_dataset']})
    return result,str(source)


def _evaluate_source(source, row, lm, tok, head, device, grader, cfg, detector):
    from code_watermarking.overnight.feature_cache import codetracer_features
    from code_watermarking.overnight.generate import green_detect
    from code_watermarking.evaluation.sensitivity import rescore
    feature = codetracer_features(source, tok, head, lm, device)
    score = rescore(feature['features'], switch_threshold=.5, min_positions=20)
    own = green_detect(source, lm, tok, device, detector, cfg) if detector in ('green_red', 'sweet') and source is not None else score
    return {'source': source, 'passed': grader.grade(row, source),
            'features': feature['features'], 'feature_status': feature['status'],
            'token_ids': feature['token_ids'], 'score': score, 'own_detector_score': own}


def _generate_record(row, protocol, method, policy, cursor, policy_sha, lm, tok, head, device, grader, cfg, seed, attacks):
    from code_watermarking.overnight.generate import phase2_generate, variants
    action_mode = 'mean' if method.endswith('_mean') else 'sampled'
    record, hidden = phase2_generate(row, lm, tok, head, policy, device, seed, method, cfg,
                                     protocol=protocol, action_mode=action_mode)
    record['policy_cursor'] = cursor
    record['policy_sha256'] = policy_sha
    record['max_new_tokens'] = cfg['grpo']['max_tokens']
    record['grader_backend'] = grader.backend
    detector = method if method in ('green_red', 'sweet') else 'codetracer'
    record['evaluations'] = {'original': _evaluate_source(record['source'], row, lm, tok, head, device, grader, cfg, detector)}
    source_ids=record['evaluations']['original']['token_ids']
    generated=record['token_ids']
    record['detector_green_fraction']=record['evaluations']['original']['score']['green_fraction']
    record['detector_tokens_contiguous_in_generation']=any(
        generated[i:i+len(source_ids)]==source_ids for i in range(len(generated)-len(source_ids)+1)
    ) if source_ids else False
    for name, (source, status) in variants(record['source'], seed, attacks).items():
        record['evaluations'][name] = _evaluate_source(source, row, lm, tok, head, device, grader, cfg, detector)
        record['evaluations'][name]['transform_status'] = status
    return record, hidden


def _policy_probe(hidden, policies):
    import torch
    if hidden.size == 0:
        return None
    h = torch.as_tensor(hidden).float().to(next(iter(policies.values())).weight.device)
    with torch.no_grad():
        means = {name: policy(h).flatten().cpu() for name, policy in policies.items()}
    return {'n_hidden_states': len(h),
            'max_abs_mean_difference': {f'{a}_vs_{b}': float((means[a]-means[b]).abs().max())
                                        for a,b in (('initial','best'),('initial','latest'),('best','latest'))},
            'mean_actions': {name: float((3*value.sigmoid()).mean()) for name, value in means.items()}}


def _aggregate(out):
    from statistics import mean, median
    records = [json.loads(p.read_text(encoding='utf-8')) for p in sorted((out/'records').glob('*.json'))]
    summary=[]
    for protocol in sorted({r['protocol'] for r in records}):
        for method in sorted({r['method'] for r in records if r['protocol']==protocol}):
            arm=[r for r in records if r['protocol']==protocol and r['method']==method]
            scores=[r['evaluations']['original']['own_detector_score']['z_score'] for r in arm]
            correct=[r['evaluations']['original']['passed'] for r in arm]
            available=[z for z in scores if z is not None]
            summary.append({'protocol':protocol,'method':method,'n':len(arm),
                            'detector':'green_red' if method=='green_red' else 'sweet' if method=='sweet' else 'codetracer',
                            'coverage':len(available)/len(arm),
                            'mean_z':mean(available) if available else None,
                            'median_z':median(available) if available else None,
                            'graded':sum(type(x) is bool for x in correct),
                            'functional_correctness':sum(x is True for x in correct)/len(correct) if all(type(x) is bool for x in correct) else None,
                            'length_limit_rate':sum(r['length_limit_reached'] for r in arm)/len(arm),
                            'extraction_success':sum(r['extraction_success'] for r in arm)/len(arm),
                            'mean_actions':mean(r['watermark_actions'] for r in arm),
                            'mean_eligible':mean(r['eligible_positions'] for r in arm),
                            'mean_strength':mean(r['strength_mean'] for r in arm if r['strength_mean'] is not None) if any(r['strength_mean'] is not None for r in arm) else None,
                            'mean_codetracer_green_fraction':mean(r['detector_green_fraction'] for r in arm if r['detector_green_fraction'] is not None) if any(r['detector_green_fraction'] is not None for r in arm) else None,
                            'token_alignment_rate':mean(r['detector_tokens_contiguous_in_generation'] for r in arm)})
    equality=[]
    for protocol in sorted({r['protocol'] for r in records}):
        tasks=sorted({r['task_id'] for r in records if r['protocol']==protocol})
        for task in tasks:
            group={r['method']:r for r in records if r['protocol']==protocol and r['task_id']==task}
            if 'initial' in group:
                for method in ('best','latest','fixed:1.5','fixed:2','fixed:3'):
                    if method in group:
                        equality.append({'protocol':protocol,'task_id':task,'pair':f'initial_vs_{method}',
                                         'exact_tokens':group['initial']['token_ids']==group[method]['token_ids'],
                                         'exact_code':group['initial']['source']==group[method]['source']})
    codetracer=[r for r in summary if r['method']=='latest']
    if codetracer and mean(r['coverage'] for r in codetracer)<.3:
        recommendation='Coverage remains low: inspect switch gating and source retokenization before training a new policy.'
    elif codetracer and mean(r['length_limit_rate'] for r in codetracer)>.5:
        recommendation='Length limits dominate: validate chat stopping and extracted correctness before reward ablations.'
    else:
        recommendation='Compare sampled policy actions and frozen detector calibration; select one reward ablation on development data.'
    write_json(out/'aggregate.json', {'summary':summary,'equality':equality,'recommendation':recommendation})
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(12,4))
        ax.bar([f"{x['protocol']}:{x['method']}" for x in summary], [x['coverage'] for x in summary])
        ax.tick_params(axis='x', rotation=90); ax.set_ylabel('Detector coverage')
        fig.tight_layout(); fig.savefig(out/'coverage.png', dpi=120); plt.close(fig)
    except ImportError:
        pass


def _reward_candidates(out, base_cfg):
    from code_watermarking.overnight.reward import reward
    from statistics import mean, pstdev
    rows=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((out/'records').glob('*.json'))]
    controls={(r['protocol'],r['task_id']):r for r in rows if r['method']=='unwatermarked'}
    result={}
    for protocol in sorted({r['protocol'] for r in rows}):
        result[protocol]={}
        for mode in ('full','continuous','coverage','reliability','relative','average','hard_min','soft_min'):
            values=[]; detection=[]; skipped=0
            cfg={**base_cfg,'mode':mode,'coverage_target':20,'minimum_evidence':5,
                 'reliability_tau':20,'max_reward_tokens':192,'length_penalty':.05,'gamma':.1}
            for row in (r for r in rows if r['protocol']==protocol):
                ev=row['evaluations']
                original={**ev['original']['score'],'passed':ev['original']['passed'],
                          'generated_token_count':row['generated_token_count']}
                attacks={name:{**ev[name]['score'],'passed':ev[name]['passed']}
                         for name in ('ruff','black','comment_removal','variable_renaming') if name in ev}
                if type(original['passed']) is not bool or any(type(x['passed']) is not bool for x in attacks.values()):
                    skipped+=1;continue
                if mode=='relative':
                    control=controls.get((row['protocol'],row['task_id']))
                    if control is None: skipped+=1;continue
                    control_score=control['evaluations']['original']['score']
                    original['matched_control_z']=control_score['continuous_z']
                    if original['matched_control_z'] is None: skipped+=1;continue
                parts=reward(original,attacks,cfg)
                values.append(parts['reward']);detection.append(parts['detectability'])
            result[protocol][mode]={'n':len(values),'skipped_missing_verdict_or_control':skipped,
                          'reward_mean':mean(values) if values else None,
                          'reward_std':pstdev(values) if len(values)>1 else None,
                          'nonzero_detection_reward':sum(x>0 for x in detection) if detection else None}
    write_json(out/'reward_candidate_diagnostics.json',result)


def run(args):
    import yaml
    settings = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    archive=Path(args.archive or settings['checkpoint_archive'])
    from audit_checkpoints import audit
    if args.dry_run:
        result=audit(archive,verify_large=False)
        print(json.dumps({'status':result['status'],'issues':result['issues'],
                          'development_tasks':settings['development_tasks'],
                          'calibration_prompts':settings['calibration_prompts'],
                          'runtime_budget_minutes':settings['runtime_budget_minutes'],
                          'test_split_used':False},indent=2))
        return
    from code_watermarking.overnight.core import prepare, load_state, seed_all
    from code_watermarking.overnight.sft import load_models
    from code_watermarking.overnight.grpo import new_policy
    from code_watermarking.overnight.grading import Grader
    import detector_sensitivity
    out = Path(args.output or settings['output']).resolve()
    if out.exists() and not args.resume:
        raise FileExistsError('Output exists; use --resume')
    out.mkdir(parents=True, exist_ok=True)
    budget = float(settings['runtime_budget_minutes'])*60
    started=time.monotonic()
    audit_result=audit(archive, verify_large=False)
    if audit_result['issues']:
        raise RuntimeError(audit_result['issues'])
    write_json(out/'checkpoint_audit.json',audit_result)
    from analyze_reward_density import analyze as reward_density
    write_json(out/'historical_reward_density.json',reward_density(archive))
    manifest=bootstrap(archive,out)
    cfg=manifest['config']; fp=manifest['fingerprint']
    seed_all(cfg['seed'])
    splits=prepare(cfg,out,include_test=False)
    calibration_rows,calibration_source=_calibration_rows(settings,splits,args)
    calibration_provenance={'source':calibration_source,
               'independent_prompt_count':len(calibration_rows),
               'prompt_sha256':hashlib.sha256(json.dumps([(r['task_id'],r['text'],r['entry']) for r in calibration_rows],sort_keys=True).encode()).hexdigest(),
               'test_split_used':False}
    provenance_path=out/'calibration_provenance.json'
    if provenance_path.exists() and json.loads(provenance_path.read_text(encoding='utf-8'))!=calibration_provenance:
        raise ValueError('Calibration cohort changed in an existing output directory')
    write_json(provenance_path,calibration_provenance)
    grader=Grader(backend='wasi')
    if not grader.probe():
        raise RuntimeError(f'Isolated functional grader unavailable: {grader.reason}')
    write_json(out/'grader_provenance.json', {'backend':grader.backend,'probe':grader.reason,
               'fuel':__import__('code_watermarking.overnight.wasi_backend',fromlist=['FUEL']).FUEL})
    lm,tok,head,device,_=load_models(cfg,out)
    with zipfile.ZipFile(archive) as source:
        prior_model=json.loads(source.read('manifests/model.json'))
    current_model=json.loads((out/'manifests/model.json').read_text(encoding='utf-8'))
    if (current_model['revision'],current_model['tokenizer_sha256']) != (prior_model['revision'],prior_model['tokenizer_sha256']):
        raise ValueError('Pinned model/tokenizer provenance differs from the training archive')
    head.load_state_dict(load_state(out/'checkpoints/sft/best/state.pt',fp)['model'])
    head.eval().requires_grad_(False)
    policies={name:new_policy(lm.config.hidden_size,device) for name in ('initial','best','latest')}
    cursors={'initial':0}
    for name in ('best','latest'):
        state=load_state(out/f'checkpoints/grpo/{name}/state.pt',fp)
        policies[name].load_state_dict(state['model']); policies[name].eval()
        cursors[name]=state['cursor']
    policy_hashes={'initial':'zero_linear_policy'}
    for name in ('best','latest'):
        with (out/f'checkpoints/grpo/{name}/state.pt').open('rb') as stream:
            policy_hashes[name]=hashlib.file_digest(stream,'sha256').hexdigest()
    methods=['unwatermarked','green_red','sweet','sft','fixed:0','fixed:1.5','fixed:2','fixed:3',
             'initial','best','latest','initial_mean','best_mean','latest_mean']
    attacks=cfg['attacks']
    probe=None
    try:
        for protocol in ('legacy','chat'):
            cfg['grpo']['max_tokens']=settings['max_tokens'][protocol]
            for row in splits['validation'][:settings['development_tasks']]:
                if not row.get('entry'):
                    continue
                for method in methods:
                    if time.monotonic()-started > budget-300:
                        raise TimeoutError('Diagnostic runtime budget reached')
                    path=_record_path(out,protocol,method,row['task_id'])
                    policy_name=method.removesuffix('_mean')
                    if path.exists():
                        if not args.resume: raise FileExistsError(path)
                        cached=json.loads(path.read_text(encoding='utf-8'))
                        if (cached.get('policy_sha256'),cached.get('max_new_tokens'),cached.get('seed')) != (
                            policy_hashes.get(policy_name,policy_hashes['initial']),cfg['grpo']['max_tokens'],row['task_id']*100+42):
                            raise ValueError(f'Stale cached generation: {path}')
                        continue
                    policy=policies.get(policy_name,policies['initial'])
                    seed=row['task_id']*100+42
                    record,hidden=_generate_record(row,protocol,method,policy,cursors.get(policy_name),
                        policy_hashes.get(policy_name,policy_hashes['initial']),
                        lm,tok,head,device,grader,cfg,seed,attacks)
                    if probe is None and hidden.size:
                        probe=_policy_probe(hidden,policies)
                        write_json(out/'policy_action_probe.json',probe)
                    write_json(path,record)
                    print('done',protocol,method,row['task_id'],record['stopping_reason'],flush=True)
        # The untouched final test split is never used for diagnostics or calibration.
        for protocol in ('legacy','chat'):
            cfg['grpo']['max_tokens']=settings['max_tokens'][protocol]
            for row in calibration_rows:
                if not row.get('entry'):
                    continue
                if time.monotonic()-started > budget-300:
                    raise TimeoutError('Calibration runtime budget reached')
                path=out/'calibration'/f'{protocol}_{row["task_id"]}.json'
                if path.exists() and args.resume: continue
                rec,_=_generate_record(row,protocol,'unwatermarked',policies['initial'],None,policy_hashes['initial'],
                    lm,tok,head,device,grader,cfg,row['task_id']*100+42,())
                write_json(path,rec)
        records=detector_sensitivity.load_records(out/'records')
        calibration=detector_sensitivity.load_records(out/'calibration')
        write_json(out/'detector_sensitivity.json',detector_sensitivity.analyze(records,calibration))
        _reward_candidates(out,cfg['reward'])
        _aggregate(out)
        write_json(out/'status.json',{'status':'complete','seconds':time.monotonic()-started,
                   'calibration_underpowered':len(calibration_rows)<300,
                   'test_split_used':False})
    except TimeoutError as exc:
        _aggregate(out)
        write_json(out/'status.json',{'status':'partial','reason':str(exc),'seconds':time.monotonic()-started})
    print('Phase 2 artifacts:',out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--archive',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--calibration-manifest',type=Path)
    run(p.parse_args())
