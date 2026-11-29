# Kaggle recovery notebook

Run these cells in order. Attach the corrected dataset containing the uniquely named
`final_implementation_recovery.zip`, the original checkpoint notebook output, and
Phase 3 feasibility results. Attach the failed final notebook output if available.
The corrected archive is selected by its unique filename and verified manifest; the
older `final_version_new` package is never selected.

## Cell 1 — assemble source and restore verified partial outputs

```python
from pathlib import Path
from zipfile import ZipFile
import hashlib, json, os, shutil, subprocess, sys, time
session_started = time.monotonic()
inputs, work = Path('/kaggle/input'), Path('/kaggle/working')

def unique(paths, label, required=True):
    paths = sorted(set(paths))
    if len(paths) != 1:
        if not paths and not required: return None
        raise RuntimeError(f'{label}: expected one input, found {paths}')
    return paths[0]

def overlay(archive_path, destination, verified=False):
    with ZipFile(archive_path) as z:
        names = z.namelist()
        if len(names) != len(set(names)): raise RuntimeError('Duplicate ZIP members')
        if verified:
            manifest = json.loads(z.read('implementation_manifest.json'))
            if set(names) != set(manifest) | {'implementation_manifest.json'}:
                raise RuntimeError('Corrected package manifest mismatch')
            for name, item in manifest.items():
                raw = z.read(name)
                if len(raw) != item['bytes'] or hashlib.sha256(raw).hexdigest() != item['sha256']:
                    raise RuntimeError(f'Corrected package hash mismatch: {name}')
        for name in names:
            if not (destination/name).resolve().is_relative_to(destination.resolve()):
                raise RuntimeError(f'Unsafe ZIP member: {name}')
        z.extractall(destination)

base = unique(inputs.rglob('LLM_project-main.zip'), 'base source', required=False)
if base is None:
    base = unique(inputs.rglob('LLM_project_Kaggle.zip'), 'base source', required=False)
if base:
    overlay(base, work)
    base_root = unique((p.parents[1] for p in work.rglob('scripts/grpo_mbpp_rollouts.py')),
                       'extracted source')
else:
    base_root = unique((p.parents[1] for p in inputs.rglob('scripts/grpo_mbpp_rollouts.py')),
                       'extracted source')
    target = work/'LLM_project-main'
    shutil.copytree(base_root, target, dirs_exist_ok=True)
    base_root = target
repo = base_root

for archive_name, marker in [('phase2_implementation.zip', 'src/code_watermarking/overnight'),
                             ('phase3_implementation.zip', 'src/code_watermarking/phase3')]:
    item = unique(inputs.rglob(archive_name), archive_name, required=False)
    if item: overlay(item, repo)
    elif not (repo/marker).is_dir(): raise RuntimeError(f'Missing {archive_name} or {marker}')

corrected = unique(inputs.rglob('final_implementation_recovery.zip'),
                   'corrected implementation')
overlay(corrected, repo, verified=True)
assert (repo/'scripts/gpu_worker_preflight.py').is_file()
assert (repo/'scripts/restore_final_run.py').is_file()
assert (repo/'src/code_watermarking/final_run/workers.py').is_file()
archive = unique(inputs.rglob('watermark_checkpoints.zip'), 'original checkpoints', required=False)
if archive is None:
    archive = unique((p.parent for p in inputs.rglob('checkpoint_manifest.json')),
                     'extracted original checkpoints')
feasibility = unique(inputs.rglob('phase3_results.zip'), 'Phase 3 results', required=False)
if feasibility is None:
    feasibility = unique((p.parent for p in inputs.rglob('feasibility_summary.json')),
                         'extracted Phase 3 results')

# Set True only for a new training run. A run with existing held-out records
# cannot resume training under the same experiment identity.
FRESH_RUN = False
run_dir = work/('final_experiments_fresh' if FRESH_RUN else 'final_experiments')
old_results = unique((p for p in inputs.rglob('final_results.zip')
                      if 8_000_000 <= p.stat().st_size <= 20_000_000),
                     'failed-run results', required=False)
if old_results and not FRESH_RUN:
    old_checkpoints = old_results.with_name('final_checkpoints.zip')
    if not old_checkpoints.is_file(): raise RuntimeError('Missing matching failed-run checkpoints')
    subprocess.run([sys.executable, str(repo/'scripts/restore_final_run.py'),
                    '--results', str(old_results), '--checkpoints', str(old_checkpoints),
                    '--output', str(run_dir)], check=True)
resume = (run_dir/'stage_status.json').is_file()
os.environ['PYTHONPATH'] = f"{repo/'src'}:{repo/'scripts'}"
os.environ['WM_GRADER_BACKEND'] = 'wasi'
os.environ['WM_WASI_RUNTIME'] = str(work/'wm_wasi_runtime')
os.environ['PYTHONUNBUFFERED'] = '1'
print('Source:', repo, 'Corrected package:', corrected)
print('Original checkpoints:', archive, 'Feasibility:', feasibility)
print('Run directory:', run_dir, 'Resume:', resume)
```

## Cell 2 — dependencies, recovery inspection, real-GPU preflight

```python
%pip install -q wasmtime==51.0.0 ruff==0.11.13 black==25.1.0 matplotlib pandas
import torch, subprocess, sys, json
GPU_MODE = 'dual'  # Change to 'single' for a one-GPU recovery run.
assert torch.cuda.is_available(), 'Enable a Kaggle GPU accelerator'
assert torch.cuda.device_count() >= (2 if GPU_MODE == 'dual' else 1)
print('Visible GPUs:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
if resume:
    status = json.loads((run_dir/'stage_status.json').read_text())
    print('Saved stages:', {k:v.get('status') for k,v in status['stages'].items()})
    print('Pilot checks:', status['stages'].get('pilot',{}).get('checks'))
    print('Main updates:', status['stages'].get('main',{}).get('optimizer_updates'))
    locked = any((run_dir/'benchmark/records').glob('*.json'))
    print('Training locked by held-out records:', locked)
    if locked and status['stages'].get('main',{}).get('status') != 'complete':
        print('This resume can finish the saved benchmark, but cannot resume main training.')
        print('For new training, set FRESH_RUN=True in Cell 1 and use a new run directory.')
smoke = [sys.executable, '-u', str(repo/'scripts/gpu_worker_preflight.py'),
         '--config', str(repo/'configs/final_8h.yaml'),
         '--archive', str(archive), '--feasibility-dir', str(feasibility),
         '--output', str(work/'gpu_worker_preflight'), '--gpus', GPU_MODE]
subprocess.run(smoke, cwd=repo, check=True, env=os.environ.copy())
print('GPU worker smoke passed; inspect gpu_worker_preflight/gpu_preflight.json.')
```

## Cell 3 — resume or start the final experiment

```python
import shutil, subprocess, sys, time
# Select 7.5 for a fresh full allowance, 7.0 after a ~25-minute quota loss,
# or 6.0 when only six hours remain. This is the current session's internal cap.
HOURS = 7.0
command = [sys.executable, '-u', str(repo/'scripts/run_final_experiments.py'),
           '--config', str(repo/'configs/final_8h.yaml'),
           '--archive', str(archive), '--feasibility-dir', str(feasibility),
           '--output', str(run_dir), '--hours', str(HOURS),
           '--preelapsed-seconds', str(time.monotonic()-session_started)]
if resume: command.append('--resume')
if GPU_MODE == 'single': command.append('--single-gpu')
print('Launching:', ' '.join(command), flush=True)
try:
    subprocess.run(command, cwd=repo, env=os.environ.copy(), check=True)
    print('Final pipeline completed successfully.', flush=True)
finally:
    for name in ('final_results.zip', 'final_checkpoints.zip'):
        item = run_dir/name
        if item.is_file():
            shutil.copy2(item, work/name)
            print('Preserved:', work/name, item.stat().st_size, 'bytes', flush=True)
    if (run_dir/'stage_status.json').is_file():
        print('Stage status:', (run_dir/'stage_status.json').read_text()[:3000], flush=True)
```

Save a Kaggle notebook version with outputs after each run. The ZIPs copied to
`/kaggle/working` are downloadable from that version's Output tab and can be
attached to the next session. A nonzero subprocess exit is a failure even when
partial ZIPs were preserved.
