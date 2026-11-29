"""Package only Phase 2 source/config/test files for Kaggle overlay."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'outputs/phase2/phase2_implementation.zip'
SCRIPTS=['audit_checkpoints.py','run_phase2.py','compare_policy_checkpoints.py','detector_sensitivity.py','analyze_reward_density.py',
         'diagnose_generation.py','train_improved_grpo.py','run_reward_ablations.py',
         'run_final_benchmark.py','summarize_final_benchmark.py','export_phase2_results.py',
         'package_phase2.py','probe_wasi_grader.py']
CONFIGS=['kaggle_overnight.yaml','phase2_diagnostics.yaml','improved_grpo.yaml',
         'reward_ablation.yaml','final_benchmark.yaml']
TESTS=['test_overnight.py','test_wasi_backend.py','test_generation_stopping.py',
       'test_detector_sensitivity.py','test_reward_density.py','test_checkpoint_selection.py',
       'test_policy_actions.py']


def paths():
    entries=[ROOT/x for x in ('run_kaggle.py','requirements-kaggle.txt','KAGGLE_TRAINING.md',
                              'PHASE2_README.md','RESEARCH_PROGRESS.md')]
    entries += [ROOT/'scripts'/x for x in SCRIPTS]
    entries += [ROOT/'configs'/x for x in CONFIGS]
    entries += [ROOT/'tests'/x for x in TESTS]
    entries += list((ROOT/'src/code_watermarking/overnight').glob('*.py'))
    entries += [ROOT/x for x in ('src/code_watermarking/evaluation/sensitivity.py',
                                 'src/code_watermarking/models/policy_network.py',
                                 'src/code_watermarking/robustness/comment_removal.py',
                                 'src/code_watermarking/training/selection.py')]
    return sorted(set(entries))


def main():
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    manifest={}
    temp=OUTPUT.with_suffix('.partial')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for path in paths():
            if not path.is_file(): raise FileNotFoundError(path)
            name=path.relative_to(ROOT).as_posix()
            data=path.read_bytes()
            archive.writestr(name,data)
            manifest[name]={'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
        archive.writestr('phase2_file_manifest.json',json.dumps(manifest,indent=2))
    temp.replace(OUTPUT)
    print(f'{OUTPUT} ({OUTPUT.stat().st_size} bytes, {len(manifest)} files)')


if __name__=='__main__': main()
