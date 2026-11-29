"""Shared configuration, durable state and MBPP preparation."""
import ast
import hashlib
import json
import os
import random
import time
from pathlib import Path

MODEL = 'infly/OpenCoder-1.5B-Instruct'
REVISION = '6d857a7e2ea67aa49af9deb80bad1eb460246b9d'
DATA_REV = '4bb6404fdc6cacfda99d4ac4205087b89d32030c'
UPSTREAM = 'b36003c1bfd4250127561a1f6f94e7240827a7c0'
ROOT = Path(__file__).resolve().parents[3]

class Deadline(Exception):
    pass

class Budget:
    def __init__(self, seconds):
        self.end = time.monotonic() + seconds
    def remaining(self):
        return self.end - time.monotonic()
    def check(self, reserve=0):
        if self.remaining() <= reserve:
            raise Deadline('Runtime budget reached')

def sha(path):
    h=hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def append(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(obj, allow_nan=False) + '\n'); f.flush()

def seed_all(seed):
    import torch
    import numpy as np
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def prepare(cfg, out, *, include_test=True):
    from datasets import load_dataset
    from mbpp_reward_adapter_smoke import check_for_task
    if include_test:
        ds = load_dataset('google-research-datasets/mbpp', 'full', revision=DATA_REV)
        assert {k:len(ds[k]) for k in ds} == {'train':374,'validation':90,'test':500,'prompt':10}
    else:
        ds = {name:load_dataset('google-research-datasets/mbpp', 'full', split=name, revision=DATA_REV)
              for name in ('train','validation')}
        assert {k:len(v) for k,v in ds.items()} == {'train':374,'validation':90}
    val = sorted(list(ds['validation']), key=lambda x:x['task_id'])
    random.Random(cfg['seed']).shuffle(val)
    splits = {'train':list(ds['train']), 'validation':val[:60], 'calibration':val[60:]}
    if include_test: splits['test']=list(ds['test'])
    manifest = []
    for split, rows in splits.items():
        for row in rows:
            entry = tests = reason = None
            try: entry, tests = check_for_task(row)
            except (ValueError, SyntaxError, TypeError) as e: reason = str(e)
            if entry is None:
                # Best effort name for detector-only generation. Not a grading claim.
                try:
                    funcs = [n.name for n in ast.parse(row['code']).body if isinstance(n, ast.FunctionDef)]
                    entry = funcs[-1] if funcs else None
                except SyntaxError: pass
            row.update(entry=entry, host_tests=tests, split=split)
            manifest.append(dict(task_id=row['task_id'], split=split, entry=entry, text=row['text'], tests=row['test_list'],
                reference_sha256=hashlib.sha256(row['code'].encode()).hexdigest(), compatible=tests is not None, reason=reason))
    assert len({r['task_id'] for r in manifest}) == len(manifest)
    write_json(out/'manifests/dataset.json', {'revision':DATA_REV,'tasks':manifest})
    return splits

def prompt(row):
    name = f"# Required function name: {row['entry']}\n" if row.get('entry') else ''
    return f"# {row['text']}\n{name}# Write the Python implementation below.\n"

def save_state(path, state):
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp'); torch.save(state, tmp); os.replace(tmp,path)
    write_json(path.with_suffix('.sha.json'), {'sha256':sha(path)})

def load_state(path, fingerprint):
    import torch
    if sha(path) != read_json(path.with_suffix('.sha.json'))['sha256']: raise ValueError(f'Checkpoint hash mismatch: {path}')
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['fingerprint'] != fingerprint: raise ValueError('Incompatible checkpoint configuration')
    return state

def rng_state():
    import torch
    return {'cpu_rng':torch.get_rng_state(), 'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

def restore_rng(state):
    import torch
    torch.set_rng_state(state['cpu_rng'])
    if torch.cuda.is_available() and state['cuda_rng']: torch.cuda.set_rng_state_all(state['cuda_rng'])
