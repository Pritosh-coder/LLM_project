"""Build the five-cell Kaggle training recovery notebook from verified assembly cells."""
from __future__ import annotations

import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'Kaggle_Final_Recovery.ipynb'
TARGET=ROOT/'Kaggle_Adaptive_Training.ipynb'


def build():
    original=json.loads(SOURCE.read_text(encoding='utf-8'))
    source=''.join(original['cells'][0]['source'])
    start=source.index("recovery = SOURCE_OVERRIDES['recovery']")
    end=source.index('recovery = Path(recovery)',start)
    discovery="""recovery = SOURCE_OVERRIDES['recovery']
if recovery is None:
    extracted = sorted({p.parent for p in inputs.rglob('implementation_manifest.json')
                        if 'adaptive-grpo-training-fix' in str(p.parent).lower().replace('_', '-')})
    zipped = sorted(inputs.rglob('adaptive_grpo_training_fix.zip'))
    choices = extracted if extracted else zipped
    if len(choices) != 1:
        raise RuntimeError(f'Choose SOURCE_OVERRIDES["recovery"]; found {choices}')
    recovery = choices[0]
"""
    source=source[:start]+discovery+source[end:]
    wasi=''.join(original['cells'][1]['source'])
    wasi=wasi[:wasi.index('smoke = [')]
    cell1=source+'\n'+wasi+"\nGPU_TRAINING_PREFLIGHT_PASSED = False\nprint('Verified source and WASI isolation ready.')\n"
    cell2="""# Targeted real-GPU replay; legacy and corrected traces are saved separately.
REPRO_POLICIES = ('pilot/latest',)  # Add 'initial' for the untrained policy.
assert archive and feasibility and old_results is not None and old_checkpoints.is_file()
for policy_name in REPRO_POLICIES:
    command = [sys.executable, '-u', str(repo/'scripts/reproduce_policy_context_failure.py'),
               '--config', str(repo/'configs/final_8h.yaml'), '--archive', str(archive),
               '--feasibility-dir', str(feasibility), '--checkpoint-zip', str(old_checkpoints),
               '--output', str(work/'context_reproduction'), '--task-id', '698',
               '--candidate', '5', '--policy', policy_name, '--numerics', 'both']
    subprocess.run(command, cwd=repo, env=os.environ.copy(), check=True)
print('Inspect saved legacy/corrected token traces before training.')
"""
    cell3="""# Three real eight-candidate batches, with updates and checkpoint reload.
GPU_MODE = 'dual'  # Use 'single' if only one GPU is available.
GPU_TRAINING_PREFLIGHT_PASSED = False
command = [sys.executable, '-u', str(repo/'scripts/training_gpu_preflight.py'),
           '--config', str(repo/'configs/final_8h.yaml'), '--archive', str(archive),
           '--feasibility-dir', str(feasibility), '--output', str(work/'training_gpu_preflight'),
           '--gpus', GPU_MODE, '--hours', '1.0']
subprocess.run(command, cwd=repo, env=os.environ.copy(), check=True)
preflight_report = json.loads((work/'training_gpu_preflight/training_preflight.json').read_text())
assert preflight_report['status'] == 'passed' and preflight_report['batches'] == 3
GPU_TRAINING_PREFLIGHT_PASSED = True
print('Multi-batch GPU training preflight passed:', preflight_report['optimizer_updates'])
"""
    cell4="""# New experiment identity: never resume the old held-out-locked failed run.
import shutil
FRESH_RUN = True
HOURS = 6.0
PILOT_MINUTES = 90
MAIN_MINUTES = 210
assert GPU_TRAINING_PREFLIGHT_PASSED
assert FRESH_RUN, 'The old failed run has held-out records and cannot resume training'
run_dir = work/'adaptive_grpo_training_fp32_v2'
resume = (run_dir/'stage_status.json').is_file()
if run_dir.exists() and any(run_dir.iterdir()) and not resume:
    raise RuntimeError(f'Existing output is not resumable: {run_dir}')
command = [sys.executable, '-u', str(repo/'scripts/run_final_experiments.py'),
           '--config', str(repo/'configs/final_8h.yaml'), '--archive', str(archive),
           '--feasibility-dir', str(feasibility), '--output', str(run_dir),
           '--mode', 'training-only', '--hours', str(HOURS),
           '--pilot-minutes', str(PILOT_MINUTES), '--main-minutes', str(MAIN_MINUTES),
           '--preelapsed-seconds', str(time.monotonic()-session_started)]
if GPU_MODE == 'single': command.append('--single-gpu')
if resume: command.append('--resume')
print('Training only:', ' '.join(command), flush=True)
try:
    completed = subprocess.run(command, cwd=repo, env=os.environ.copy(), check=False)
    if completed.returncode:
        raise RuntimeError(f'Training exited {completed.returncode}; inspect partial artifacts')
finally:
    for name in ('final_results.zip', 'final_checkpoints.zip'):
        item = run_dir/name
        if item.is_file():
            shutil.copy2(item, work/name)
            print('Preserved', work/name, item.stat().st_size, 'bytes', flush=True)
    if (run_dir/'stage_status.json').is_file():
        status = json.loads((run_dir/'stage_status.json').read_text())
        print('Stages:', {k:v.get('status') for k,v in status['stages'].items()}, flush=True)
"""
    cell5="""# Verify and retain training artifacts as Kaggle notebook outputs.
from zipfile import ZipFile
for name in ('final_results.zip', 'final_checkpoints.zip'):
    item = work/name
    if not item.is_file(): raise RuntimeError(f'Missing training export: {item}')
    with ZipFile(item) as packed:
        manifest = json.loads(packed.read('export_manifest.json'))
        for member, metadata in manifest.items():
            raw = packed.read(member)
            if len(raw) != metadata['bytes'] or hashlib.sha256(raw).hexdigest() != metadata['sha256']:
                raise RuntimeError(f'Export hash mismatch: {member}')
    print('Verified:', item, item.stat().st_size, 'bytes', len(manifest), 'files')
print('Save a Kaggle notebook version with outputs to retain the ZIPs.')
"""
    cells=[cell1,cell2,cell3,cell4,cell5]
    output={'cells':[{'cell_type':'code','id':f'adaptive-training-{i}',
        'metadata':{},'execution_count':None,'outputs':[],
        'source':text.splitlines(keepends=True)} for i,text in enumerate(cells,1)],
        'metadata':original.get('metadata',{}),'nbformat':4,'nbformat_minor':5}
    TARGET.write_text(json.dumps(output,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
    return TARGET


if __name__=='__main__':print(build())
