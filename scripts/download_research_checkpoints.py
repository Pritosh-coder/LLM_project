"""Download verified checkpoint archives; never starts training or extracts weights."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

REPO = 'uthith/adaptive-sweet-grpo'
ARCHIVES = {
    'baseline': ('baselines/watermark_checkpoints.zip',
                 '1e5bdc715691e4d27f4037a8303f45d6a568941f3b22ec03b156eeafd75598fb'),
    'adaptive': ('adaptive/evaluation_final_checkpoints.zip',
                 'e2287a379c5e82abf56717f0306cacd069fa575c158ebf301c93d424b90ec19b'),
}


def verify(path, expected):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            hasher.update(block)
    if hasher.hexdigest() != expected:
        raise ValueError(f'Archive SHA-256 mismatch: {path}')
    with ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError(f'Archive CRC mismatch: {path}')
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError(f'Duplicate archive members: {path}')
        if 'export_manifest.json' in names:
            manifest = json.loads(archive.read('export_manifest.json'))
            if set(names) != set(manifest) | {'export_manifest.json'}:
                raise ValueError('Checkpoint export manifest member mismatch')
            for name, meta in manifest.items():
                raw = archive.read(name)
                if len(raw) != meta['bytes'] or hashlib.sha256(raw).hexdigest() != meta['sha256']:
                    raise ValueError(f'Checkpoint export manifest mismatch: {name}')
        elif 'checkpoint_manifest.json' in names:
            manifest = json.loads(archive.read('checkpoint_manifest.json'))
            for name, expected_member_hash in manifest.items():
                if name not in names:
                    raise ValueError(f'Baseline checkpoint missing: {name}')
                member_hash = hashlib.sha256()
                with archive.open(name) as stream:
                    for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                        member_hash.update(block)
                if member_hash.hexdigest() != expected_member_hash:
                    raise ValueError(f'Baseline checkpoint manifest mismatch: {name}')
    return {'path': str(path), 'bytes': Path(path).stat().st_size,
            'sha256': expected, 'internal_manifest': 'verified' if (
                'export_manifest.json' in names or 'checkpoint_manifest.json' in names)
            else 'unavailable'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--which', choices=(*ARCHIVES, 'both'), default='both')
    parser.add_argument('--destination', type=Path, default=Path('checkpoints/downloads'))
    parser.add_argument('--revision', default='main')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    names = ARCHIVES if args.which == 'both' else {args.which: ARCHIVES[args.which]}
    for label, (filename, expected) in names.items():
        local = args.destination / filename
        if not local.is_file():
            if args.verify_only:
                raise FileNotFoundError(local)
            from huggingface_hub import hf_hub_download
            # token=None uses `hf auth login` or HF_TOKEN automatically; no token is logged.
            local = Path(hf_hub_download(repo_id=REPO, filename=filename,
                                         revision=args.revision,
                                         local_dir=args.destination, token=None))
        print(json.dumps({'archive': label, **verify(local, expected)}))


if __name__ == '__main__':
    main()
