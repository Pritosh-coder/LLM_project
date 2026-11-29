"""Build a small implementation-only overlay without weights or historical results."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT/'outputs/phase3/phase3_implementation.zip'
EXPLICIT=(
    'RESEARCH_PROGRESS.md','PHASE3_README.md',
    'configs/phase3_feasibility.yaml','configs/phase3_pilot.yaml',
    'configs/phase3_calibration.yaml',
    'scripts/audit_phase2_results.py','scripts/audit_codetracer_mechanism.py',
    'scripts/run_phase3_feasibility.py','scripts/train_sweet_pilot.py',
    'scripts/prepare_phase3_cohorts.py','scripts/run_phase3_calibration.py',
    'scripts/export_phase3_results.py','scripts/package_phase3.py',
)


def package(target=TARGET):
    paths=[ROOT/name for name in EXPLICIT]
    paths+=sorted((ROOT/'src/code_watermarking/phase3').glob('*.py'))
    paths+=sorted((ROOT/'tests').glob('test_phase3_*.py'))
    target.parent.mkdir(parents=True,exist_ok=True)
    temp=target.with_suffix('.partial')
    manifest={}
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in paths:
            raw=path.read_bytes()
            name=path.relative_to(ROOT).as_posix()
            manifest[name]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
            archive.writestr(name,raw)
        archive.writestr('implementation_manifest.json',json.dumps(manifest,indent=2))
    temp.replace(target)
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None:
            raise ValueError('Implementation ZIP failed CRC verification')
    return target,len(paths)


if __name__=='__main__':
    target,count=package()
    print(f'{target}: {count} files, {target.stat().st_size} bytes')
