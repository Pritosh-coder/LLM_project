"""Create a verified source-only final implementation overlay."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT/'outputs/final/final_implementation.zip'
EXPLICIT=(
    'RESEARCH_PROGRESS.md','FINAL_EXPERIMENTS_README.md','configs/final_10h.yaml',
    'KAGGLE_RECOVERY.md','configs/final_8h.yaml',
    'scripts/run_final_experiments.py','scripts/package_final_pipeline.py',
    'scripts/restore_final_run.py','scripts/gpu_worker_preflight.py',
    'src/code_watermarking/phase3/policy.py',
    'src/code_watermarking/phase3/evaluation.py',
    'src/code_watermarking/phase3/generation.py',
    'src/code_watermarking/phase3/evidence.py',
    'src/code_watermarking/phase3/runtime.py',
    'src/code_watermarking/phase3/reward.py',
    'src/code_watermarking/overnight/sft.py',
    'tests/test_phase3_reward.py',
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
        if any(hashlib.sha256(archive.read(name)).hexdigest()!=meta['sha256']
               for name,meta in manifest.items()):raise ValueError('Implementation archive hash failure')
    return {'path':str(target),'files':len(paths),'bytes':target.stat().st_size}


if __name__=='__main__':print(json.dumps(package(),indent=2))
