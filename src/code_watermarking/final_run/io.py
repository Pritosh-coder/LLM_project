"""Atomic, fingerprinted run files and small archive readers."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import zipfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def atomic_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.partial')
    temporary.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False),encoding='utf-8')
    os.replace(temporary,path)


def atomic_bytes(path, raw):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.partial')
    temporary.write_bytes(raw);os.replace(temporary,path)


class Archive:
    def __init__(self, location):
        location=Path(location)
        if location.is_file() and zipfile.is_zipfile(location):
            self.location=location;self.zipped=True;self.zip=zipfile.ZipFile(location)
        elif location.is_dir():
            roots=[location] if (location/'checkpoint_manifest.json').exists() or (location/'feasibility_summary.json').exists() else []
            if not roots:
                roots=[p.parent for p in location.rglob('checkpoint_manifest.json')]
                roots += [p.parent for p in location.rglob('feasibility_summary.json')]
            if len(roots)!=1:raise ValueError(f'Expected one archive root in {location}; found {len(roots)}')
            self.location=roots[0];self.zipped=False;self.zip=None
        else:raise FileNotFoundError(location)

    def read(self,name):
        if PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts:
            raise ValueError('Unsafe archive member')
        return self.zip.read(name) if self.zipped else (self.location/name).read_bytes()

    def exists(self,name):
        return name in self.zip.namelist() if self.zipped else (self.location/name).is_file()

    def names(self):
        return self.zip.namelist() if self.zipped else [p.relative_to(self.location).as_posix()
                                                         for p in self.location.rglob('*') if p.is_file()]

    def json(self,name):
        return json.loads(self.read(name))

    def hash_member(self,name):
        hasher=hashlib.sha256();size=0
        if self.zipped:
            stream=self.zip.open(name)
        else:
            stream=(self.location/name).open('rb')
        with stream:
            for block in iter(lambda:stream.read(4*1024*1024),b''):
                hasher.update(block);size+=len(block)
        return hasher.hexdigest(),size

    def copy_member(self,name,target):
        target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
        temporary=target.with_name(target.name+'.partial')
        source=self.zip.open(name) if self.zipped else (self.location/name).open('rb')
        with source,temporary.open('wb') as sink:
            for block in iter(lambda:source.read(4*1024*1024),b''):
                sink.write(block)
        os.replace(temporary,target)

    def verify(self,manifest_name):
        manifest=self.json(manifest_name)
        for name,metadata in manifest.items():
            actual,size=self.hash_member(name)
            expected=metadata if isinstance(metadata,str) else metadata['sha256']
            if actual!=expected or (isinstance(metadata,dict) and size!=metadata['bytes']):
                raise ValueError(f'Archive hash mismatch: {name}')
        return manifest

    def close(self):
        if self.zip:self.zip.close()


def verify_feasibility(location):
    source=Archive(location)
    try:
        source.verify('export_manifest.json')
        status=source.json('status.json');summary=source.json('feasibility_summary.json')
        records=[n for n in source.names() if n.startswith('records/') and n.endswith('.json')]
        if status.get('status')!='complete' or status.get('records')!=540 or len(records)!=540:
            raise ValueError('Feasibility archive is incomplete or unexpected')
        if not summary['feasibility_gate']['pilot_allowed_by_predefined_screen'] or not all(
            summary['feasibility_gate']['criteria'].values()):
            raise ValueError('Feasibility gate did not pass')
        if summary['adaptive_reward_groups']['groups_with_repeats']!=30:
            raise ValueError('Unexpected feasibility cohort')
        cohort=source.json('development_cohort.json')
        return {'status':status,'summary':summary,'cohort':cohort,
                'summary_sha256':digest(source.read('feasibility_summary.json')),
                'archive':str(location)}
    finally:source.close()


def verify_original(location, *, extract_to=None):
    source=Archive(location)
    try:
        manifest=source.verify('checkpoint_manifest.json')
        config=source.json('configs/run_config.json')
        model=source.json('manifests/model.json')
        required=('checkpoints/sft/best/state.pt','checkpoints/grpo/latest/state.pt')
        if not all(name in manifest for name in required):raise ValueError('Missing original checkpoints')
        if extract_to:
            for name in required:
                destination=Path(extract_to)/name
                expected=manifest[name] if isinstance(manifest[name],str) else manifest[name]['sha256']
                if destination.exists() and file_hash(destination)!=expected:
                    raise ValueError(f'Existing checkpoint differs: {destination}')
                if not destination.exists():source.copy_member(name,destination)
                atomic_json(destination.with_suffix('.sha.json'),{'sha256':expected})
        return {'manifest':manifest,'config':config,'model':model,
                'archive':str(location)}
    finally:source.close()
