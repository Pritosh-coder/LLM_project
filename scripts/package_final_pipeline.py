"""Create a verified source-only final implementation overlay."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT/'outputs/final/final_implementation_recovery.zip'
TRAINING_TARGET=ROOT/'outputs/final/adaptive_grpo_training_fix.zip'
EXPLICIT=(
    'README.md','RESEARCH_PROGRESS.md','FINAL_EXPERIMENTS_README.md',
    'KAGGLE_RECOVERY.md','Kaggle_Final_Recovery.ipynb',
    'KAGGLE_ADAPTIVE_TRAINING.md','Kaggle_Adaptive_Training.ipynb',
    'docs/validation/kaggle_dual_gpu_preflight_2026-11-29.json',
    'configs/final_10h.yaml','configs/final_8h.yaml',
    'scripts/run_final_experiments.py','scripts/package_final_pipeline.py',
    'scripts/restore_final_run.py','scripts/gpu_worker_preflight.py',
    'scripts/assemble_kaggle_recovery.py','scripts/build_recovery_notebook.py',
    'scripts/build_training_notebook.py','scripts/reproduce_policy_context_failure.py',
    'scripts/training_gpu_preflight.py',
    'scripts/probe_wasi_grader.py',
    'src/code_watermarking/overnight/wasi_backend.py',
    'src/code_watermarking/phase3/policy.py',
    'src/code_watermarking/phase3/evaluation.py',
    'src/code_watermarking/phase3/generation.py',
    'src/code_watermarking/phase3/evidence.py',
    'src/code_watermarking/phase3/runtime.py',
    'src/code_watermarking/phase3/reward.py',
    'src/code_watermarking/overnight/sft.py',
    'tests/test_phase3_reward.py','tests/test_wasi_backend.py',
    'tests/test_wasi_runtime_setup.py','tests/test_kaggle_assembly.py',
    'tests/test_kaggle_recovery_notebook.py','tests/test_policy_context_recovery.py',
)


def package(target=TARGET):
    paths=[ROOT/name for name in EXPLICIT]
    paths+=sorted((ROOT/'src/code_watermarking/final_run').glob('*.py'))
    paths+=sorted((ROOT/'tests').glob('test_final_*.py'))
    target.parent.mkdir(parents=True,exist_ok=True)
    temp=target.with_name(target.name+'.partial');manifest={}
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in paths:
            raw=path.read_bytes();name=path.relative_to(ROOT).as_posix()
            manifest[name]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
            archive.writestr(name,raw)
        archive.writestr('implementation_manifest.json',json.dumps(manifest,indent=2))
    temp.replace(target)
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None:raise ValueError('Implementation archive CRC failure')
        if any(len(archive.read(name))!=meta['bytes'] or
               hashlib.sha256(archive.read(name)).hexdigest()!=meta['sha256']
               for name,meta in manifest.items()):raise ValueError('Implementation archive hash failure')
    return {'path':str(target),'files':len(paths),'bytes':target.stat().st_size,
            'sha256':hashlib.sha256(target.read_bytes()).hexdigest()}


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--training-fix',action='store_true')
    args=parser.parse_args()
    report=package(TRAINING_TARGET if args.training_fix else TARGET)
    if not args.training_fix:shutil.copy2(TARGET,TARGET.with_name('final_implementation.zip'))
    print(json.dumps(report,indent=2))
