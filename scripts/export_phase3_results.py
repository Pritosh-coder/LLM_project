"""Atomic Phase 3 results export; pilot checkpoint archive stays separate."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from export_phase2_results import export


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    root=a.output_dir
    results=root/'phase3_results.zip'
    print(f'Exported {export(root,results)} result files to {results}')
    checkpoint_root=root/'checkpoints/sweet'
    if checkpoint_root.exists():
        target=root/'checkpoints/phase3_pilot_checkpoints.zip';temp=target.with_suffix('.partial')
        manifest={}
        with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_STORED) as archive:
            for path in sorted(checkpoint_root.rglob('*')):
                if path.is_file() and path not in (target,temp):
                    name=path.relative_to(root).as_posix()
                    data=path.read_bytes()
                    manifest[name]={'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
                    archive.writestr(name,data)
            archive.writestr('checkpoint_manifest.json',json.dumps(manifest,indent=2))
        temp.replace(target)
        print(target)
