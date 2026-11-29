"""CPU-only provenance and deduplication gate for 300+ control prompts per cohort."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from code_watermarking.phase3.cohorts import load_manifest,verify_independent,prompt_digest


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--calibration',type=Path,required=True)
    p.add_argument('--fpr-validation',type=Path,required=True)
    p.add_argument('--exclude-dataset-manifest',type=Path,required=True,
                   help='Phase 3 MBPP train/validation manifest; excludes all reward and policy-selection prompts')
    p.add_argument('--output',type=Path,default=Path('outputs/phase3/cohort_provenance.json'))
    a=p.parse_args()
    excluded=json.loads(a.exclude_dataset_manifest.read_text(encoding='utf-8'))
    excluded_ids={('google-research-datasets/mbpp',excluded['revision'],str(r['task_id']))
                  for r in excluded['tasks']}
    excluded_hashes={prompt_digest({'text':r['text'],'entry':r['entry']})
                     for r in excluded['tasks'] if r['entry']}
    result=verify_independent(load_manifest(a.calibration),load_manifest(a.fpr_validation),
        excluded_ids=excluded_ids,excluded_digests=excluded_hashes)
    result.update(calibration_source=str(a.calibration),fpr_validation_source=str(a.fpr_validation))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
