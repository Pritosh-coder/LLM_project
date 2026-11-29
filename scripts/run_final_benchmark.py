"""Manual final evaluation only after independent detector and policy freeze."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    import yaml
    from train_improved_grpo import copy_sft
    from code_watermarking.overnight.core import Budget,Deadline,load_state
    from code_watermarking.overnight.pipeline import Run,export
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,default=ROOT/'configs/final_benchmark.yaml')
    p.add_argument('--freeze',type=Path,required=True)
    p.add_argument('--archive',type=Path)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    settings=yaml.safe_load(a.config.read_text(encoding='utf-8'))
    freeze=json.loads(a.freeze.read_text(encoding='utf-8'))
    if freeze.get('protocol') not in ('legacy','chat'):
        raise ValueError('Freeze must identify the selected generation protocol')
    if freeze.get('test_split_used') or freeze.get('independent_calibration_prompts',0)<300:
        raise ValueError('Freeze requires at least 300 independent calibration prompts and no test access')
    from code_watermarking.evaluation.sensitivity import rescore
    detector_config=freeze.get('detector_config')
    if not isinstance(detector_config,dict) or set(detector_config)!={'switch_threshold','min_positions','entropy_threshold'}:
        raise ValueError('Freeze must include the selected detector configuration')
    rescore([],**detector_config)
    thresholds=freeze.get('thresholds',{})
    if not all(k in thresholds and thresholds[k].get('threshold') is not None for k in ('codetracer','green_red','sweet')):
        raise ValueError('Freeze must contain all three independent control thresholds')
    out=Path(settings['output'])
    if out.exists() and any(out.iterdir()) and not a.resume:
        raise FileExistsError('Final output exists; use --resume')
    out.mkdir(parents=True,exist_ok=True)
    source=copy_sft(a.archive or Path(settings['source_checkpoint_archive']),out)
    cfg=source['config']
    cfg['sft_checkpoint_fingerprint']=source['fingerprint']
    cfg['policy_checkpoint_fingerprint']=freeze['policy_fingerprint']
    cfg['generation_protocol']=freeze['protocol']
    if freeze['protocol']=='chat':
        cfg['grpo']['max_tokens']=384
        if settings['humaneval_tasks'] or settings['humanevalpack_tasks_per_language']:
            raise ValueError('Chat transfer needs a separate HumanEval prompt protocol; set transfer task counts to zero')
    cfg['frozen_thresholds']=thresholds
    cfg['detector_config']=detector_config
    cfg['grader_backend']='wasi'
    cfg['evaluation'].update(test_tasks=settings['mbpp_test_tasks'],
                             humaneval_tasks=settings['humaneval_tasks'],
                             humanevalpack_tasks=settings['humanevalpack_tasks_per_language'],
                             llm_refactoring_tasks=settings['llm_refactoring_tasks'],
                             comparison_tasks=0)
    policy=Path(freeze['selected_policy_state'])
    if not policy.is_file(): raise FileNotFoundError(policy)
    expected_policy_sha=freeze.get('selected_policy_sha256')
    if not isinstance(expected_policy_sha,str) or len(expected_policy_sha)!=64:
        raise ValueError('Freeze must pin the selected policy SHA-256')
    with policy.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=expected_policy_sha:
            raise ValueError('Selected policy file differs from freeze')
    dest=out/'checkpoints/grpo/best/state.pt';dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        shutil.copy2(policy,dest)
        shutil.copy2(policy.with_suffix('.sha.json'),dest.with_suffix('.sha.json'))
    with dest.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=expected_policy_sha:
            raise ValueError('Final output contains a different policy checkpoint')
    load_state(dest,freeze['policy_fingerprint'])
    (out/'frozen_selection.json').write_text(json.dumps(freeze,indent=2),encoding='utf-8')
    run=Run(cfg,out,Budget(settings['runtime_hours']*3600),a.resume)
    try:
        run.run('evaluate-only')
    except Deadline as exc:
        run.mark('session','partial',reason=str(exc))
    finally:
        export(out,run.status)


if __name__=='__main__': main()
