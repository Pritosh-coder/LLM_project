"""Atomic result and checkpoint ZIPs with per-file hashes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile


def make_zip(root,target,files):
    root=Path(root);target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    temp=target.with_name(target.name+'.partial');manifest={}
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,
                         allowZip64=True) as archive:
        for path in sorted(files):
            if not path.is_file():continue
            name=path.relative_to(root).as_posix()
            hasher=hashlib.sha256();size=0
            with path.open('rb') as source,archive.open(name,'w',force_zip64=True) as sink:
                for block in iter(lambda:source.read(4*1024*1024),b''):
                    sink.write(block);hasher.update(block);size+=len(block)
            manifest[name]={'sha256':hasher.hexdigest(),'bytes':size}
        archive.writestr('export_manifest.json',json.dumps(manifest,indent=2))
    temp.replace(target)
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None:raise ValueError('Export ZIP CRC failure')
    return {'path':str(target),'files':len(manifest),'bytes':target.stat().st_size}


def export_all(root):
    root=Path(root)
    # Checkpoint archive is separate; no frozen model or original CodeTracer weights.
    checkpoint_files=[p for p in (root/'checkpoints').rglob('*') if p.is_file()]
    checkpoint_files += [p for p in (root/'run_fingerprint.json',root/'config_resolved.yaml',
        root/'training/final_checkpoint_selection.json',root/'environment.json') if p.is_file()]
    checkpoint=make_zip(root,root/'final_checkpoints.zip',checkpoint_files)
    result_files=[p for p in root.rglob('*') if p.is_file() and 'checkpoints' not in p.relative_to(root).parts
                  and 'baseline_checkpoints' not in p.relative_to(root).parts
                  and p.name not in ('final_results.zip','final_checkpoints.zip') and
                  not p.name.endswith('.partial') and p.suffix!='.pt']
    results=make_zip(root,root/'final_results.zip',result_files)
    return {'results':results,'checkpoints':checkpoint}
