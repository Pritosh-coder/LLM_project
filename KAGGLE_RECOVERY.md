# Kaggle final recovery notebook

The executable version is [Kaggle_Final_Recovery.ipynb](Kaggle_Final_Recovery.ipynb).
Attach original source, Phase 2, Phase 3, final recovery, original checkpoints,
and Phase 3 feasibility inputs. Each source role can be a ZIP or extracted
dataset. Set an override to an exact source root or ZIP when discovery is
ambiguous. The final recovery overlay is applied last and every manifest file
is verified before and after assembly.

## Cell 1 — source assembly and inputs

~~~python
from pathlib import Path
from zipfile import ZipFile
import hashlib, importlib.util, json, os, subprocess, sys, time

session_started = globals().get('session_started', time.monotonic())
GPU_PREFLIGHT_PASSED = False  # Reassembly invalidates any earlier preflight.
inputs = Path(globals().get('KAGGLE_INPUT_ROOT', '/kaggle/input'))
work = Path(globals().get('KAGGLE_WORK_ROOT', '/kaggle/working'))
work.mkdir(parents=True, exist_ok=True)
SOURCE_OVERRIDES = {'base': None, 'phase2': None, 'phase3': None, 'recovery': None}
CHECKPOINT_OVERRIDE = None
FEASIBILITY_OVERRIDE = None
FAILED_RESULTS_OVERRIDE = None
WASI_RUNTIME_OVERRIDE = None

# Bootstrap the verified assembly module from the corrected dataset.
recovery = SOURCE_OVERRIDES['recovery']
if recovery is None:
    extracted = sorted({p.parent for p in inputs.rglob('implementation_manifest.json')
                        if 'final-recovery' in str(p.parent).lower().replace('_', '-')})
    zipped = sorted(inputs.rglob('final_implementation_recovery.zip'))
    choices = extracted if extracted else zipped
    if len(choices) != 1:
        raise RuntimeError(f'Choose SOURCE_OVERRIDES["recovery"]; found {choices}')
    recovery = choices[0]
recovery = Path(recovery)
if recovery.is_dir():
    manifest = json.loads((recovery/'implementation_manifest.json').read_text())
    module_bytes = (recovery/'scripts/assemble_kaggle_recovery.py').read_bytes()
else:
    with ZipFile(recovery) as z:
        manifest = json.loads(z.read('implementation_manifest.json'))
        module_bytes = z.read('scripts/assemble_kaggle_recovery.py')
meta = manifest['scripts/assemble_kaggle_recovery.py']
if len(module_bytes) != meta['bytes'] or hashlib.sha256(module_bytes).hexdigest() != meta['sha256']:
    raise RuntimeError('Recovery assembly module hash mismatch')
bootstrap = work/'recovery_assembly_bootstrap.py'
bootstrap.write_bytes(module_bytes)
spec = importlib.util.spec_from_file_location('recovery_assembly_bootstrap', bootstrap)
assembly_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assembly_module)
SOURCE_OVERRIDES['recovery'] = recovery
assembled = assembly_module.assemble(inputs, work, overrides=SOURCE_OVERRIDES)
repo = assembled['repo']
archive = assembly_module.discover_artifact(
    inputs, 'watermark_checkpoints.zip', 'checkpoint_manifest.json', CHECKPOINT_OVERRIDE)
feasibility = assembly_module.discover_artifact(
    inputs, 'phase3_results.zip', 'feasibility_summary.json', FEASIBILITY_OVERRIDE)
print('Verified source:', repo, assembled['sources'])
print('Verified recovery files:', assembled['verified_recovery_files'])
print('Original checkpoints:', archive, 'Phase 3 results:', feasibility)

# Preserve failed-run artifacts separately; Cell 3 chooses fresh or resume.
previous_run = work/'final_experiments_recovered'
old_candidates = sorted(p for p in inputs.rglob('final_results.zip')
                        if 8_000_000 <= p.stat().st_size <= 20_000_000)
if not FAILED_RESULTS_OVERRIDE and len(old_candidates) > 1:
    raise RuntimeError(f'Ambiguous failed-run archives: {old_candidates}')
old_results = (Path(FAILED_RESULTS_OVERRIDE) if FAILED_RESULTS_OVERRIDE else
               (old_candidates[0] if old_candidates else None))
if old_results:
    old_checkpoints = old_results.with_name('final_checkpoints.zip')
    if not old_checkpoints.is_file(): raise RuntimeError('Matching checkpoint ZIP is missing')
    subprocess.run([sys.executable, str(repo/'scripts/restore_final_run.py'),
                    '--results', str(old_results), '--checkpoints', str(old_checkpoints),
                    '--output', str(previous_run)], check=True)
os.environ['PYTHONPATH'] = f"{repo/'src'}:{repo/'scripts'}"
os.environ['WM_GRADER_BACKEND'] = 'wasi'
os.environ['PYTHONUNBUFFERED'] = '1'
# WM_WASI_RUNTIME is set in Cell 2 only after verification or preparation.
os.environ.pop('WM_WASI_RUNTIME', None)
print('Elapsed session seconds:', time.monotonic()-session_started)
~~~

## Cell 2 — dependencies, WASI isolation and real GPU preflight

~~~python
%pip install -q wasmtime==51.0.0 ruff==0.11.13 black==25.1.0 matplotlib pandas
import torch, subprocess, sys, os
sys.path[:0] = [str(repo/'src'), str(repo/'scripts')]
from code_watermarking.overnight import wasi_backend

GPU_PREFLIGHT_PASSED = False
GPU_MODE = 'dual'  # Choose 'single' for a one-GPU session.
assert torch.cuda.is_available(), 'Enable a Kaggle GPU accelerator'
assert torch.cuda.device_count() >= (2 if GPU_MODE == 'dual' else 1)
print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda)
print('GPUs:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
runtime = wasi_backend.find_verified_runtime(inputs, override=WASI_RUNTIME_OVERRIDE)
if runtime is None:
    runtime = work/'wm_wasi_runtime'  # Do not create this directory.
os.environ['WM_WASI_RUNTIME'] = str(runtime)
wasi_backend.prepare()  # Reuses verified input or safely prepares a new runtime.
assert wasi_backend.locate_runtime(runtime).is_file()
subprocess.run([sys.executable, '-u', str(repo/'scripts/probe_wasi_grader.py')],
               cwd=repo, env=os.environ.copy(), check=True)
smoke = [sys.executable, '-u', str(repo/'scripts/gpu_worker_preflight.py'),
         '--config', str(repo/'configs/final_8h.yaml'),
         '--archive', str(archive), '--feasibility-dir', str(feasibility),
         '--output', str(work/'gpu_worker_preflight'), '--gpus', GPU_MODE]
subprocess.run(smoke, cwd=repo, env=os.environ.copy(), check=True)
GPU_PREFLIGHT_PASSED = True
GPU_PREFLIGHT_MODE = GPU_MODE
print('WASI and GPU preflight passed; ready for Cell 3.')
~~~

## Cell 3 — deadline-aware experiment

~~~python
import json, os, shutil, subprocess, sys, time
FRESH_RUN = True
GPU_MODE = 'dual'
HOURS = 6.0  # Also supports 7.0 or 7.5 if the current quota permits.
assert GPU_PREFLIGHT_PASSED and GPU_PREFLIGHT_MODE == GPU_MODE, (
    'Run Cell 2 successfully after the latest source assembly')
run_dir = work/('final_experiments_fresh' if FRESH_RUN else 'final_experiments_recovered')
resume = (run_dir/'stage_status.json').is_file()
if run_dir.exists() and any(run_dir.iterdir()) and not resume:
    raise RuntimeError(f'Output has files without resumable stage status: {run_dir}')
if resume:
    status = json.loads((run_dir/'stage_status.json').read_text())
    print('Saved stages:', {k:v.get('status') for k,v in status['stages'].items()})
    if any((run_dir/'benchmark/records').glob('*.json')):
        print('Held-out records exist: training is locked for this run.')
calibration = None  # Set to independent calibration.jsonl only if available.
fpr_validation = None  # Set to disjoint fpr_validation.jsonl only if available.
if bool(calibration) != bool(fpr_validation):
    raise RuntimeError('Calibration and FPR validation must be supplied together')
command = [sys.executable, '-u', str(repo/'scripts/run_final_experiments.py'),
           '--config', str(repo/'configs/final_8h.yaml'),
           '--archive', str(archive), '--feasibility-dir', str(feasibility),
           '--output', str(run_dir), '--hours', str(HOURS),
           '--preelapsed-seconds', str(time.monotonic()-session_started)]
if resume: command.append('--resume')
if GPU_MODE == 'single': command.append('--single-gpu')
if calibration: command += ['--calibration', str(calibration),
                            '--fpr-validation', str(fpr_validation)]
print('Launching:', ' '.join(command), flush=True)
try:
    result = subprocess.run(command, cwd=repo, env=os.environ.copy(), check=False)
    if result.returncode:
        raise RuntimeError(f'Final pipeline exited {result.returncode}; inspect partial artifacts')
    print('Pipeline command completed; inspect stage_status.json for partial stages.', flush=True)
finally:
    for name in ('final_results.zip', 'final_checkpoints.zip'):
        item = run_dir/name
        if item.is_file():
            shutil.copy2(item, work/name)
            print('Preserved:', work/name, item.stat().st_size, 'bytes', flush=True)
    if (run_dir/'stage_status.json').is_file():
        status = json.loads((run_dir/'stage_status.json').read_text())
        print('Stage states:', {k:v.get('status') for k,v in status['stages'].items()}, flush=True)
~~~

Save a Kaggle notebook version with outputs so the ZIPs under
`/kaggle/working` are retained and downloadable. The internal scheduler
protects evaluation and export time; its budget is not a guaranteed hard
process timeout. A completed command may still report partial experiment
stages. The real dual-GPU smoke passed on two Tesla T4s with one optimizer
update. Its final one-GPU state was an intentional fallback test. Full
training and held-out results remain pending.
