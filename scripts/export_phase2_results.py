"""Atomically export diagnostics without duplicating large checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def export(root, target):
    files=[p for p in root.rglob('*') if p.is_file() and 'checkpoints' not in p.relative_to(root).parts
           and p != target and p.suffix not in ('.tmp','.partial','.pt')]
    manifest={}
    temp=target.with_suffix('.partial')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in sorted(files):
            relative=path.relative_to(root).as_posix()
            raw=path.read_bytes()
            manifest[relative]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
            archive.writestr(relative,raw)
        archive.writestr('export_manifest.json',json.dumps(manifest,indent=2))
    temp.replace(target)
    return len(files)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output-dir',type=Path,default=Path('/kaggle/working/phase2_diagnostics'))
    p.add_argument('--archive',type=Path)
    a=p.parse_args()
    target=a.archive or a.output_dir/'phase2_results.zip'
    print(f'Exported {export(a.output_dir,target)} files to {target}')
