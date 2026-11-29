"""Single-command Kaggle final adaptive SWEET experiment pipeline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    import yaml
    from code_watermarking.final_run.pipeline import run,synthetic_smoke
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,default=ROOT/'configs/final_10h.yaml')
    p.add_argument('--archive',type=Path)
    p.add_argument('--feasibility-dir',type=Path)
    p.add_argument('--calibration',type=Path)
    p.add_argument('--fpr-validation',type=Path)
    p.add_argument('--hours',type=float,default=9.5)
    p.add_argument('--preelapsed-seconds',type=float,default=0.,
                   help='Time already spent assembling/checking this Kaggle session')
    p.add_argument('--output',type=Path,default=Path('/kaggle/working/final_experiments'))
    p.add_argument('--resume',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--single-gpu',action='store_true',
                   help='Use one GPU without changing the scientific run fingerprint')
    p.add_argument('--smoke-test',action='store_true')
    p.add_argument('--stage',choices=('pilot','main','ablations','calibration','benchmark','report'))
    p.add_argument('--mode',choices=('full','training-only','evaluation-only'),default='full')
    p.add_argument('--pilot-minutes',type=float,help='Training-only operational pilot cap')
    p.add_argument('--main-minutes',type=float,help='Training-only operational main cap')
    p.add_argument('--benchmark-minutes',type=float,
                   help='Evaluation-only operational benchmark cap; scientific config unchanged')
    p.add_argument('--report-minutes',type=float,
                   help='Evaluation-only operational report cap; scientific config unchanged')
    p.add_argument('--exclude-cohort',type=Path,
                   help='Previous benchmark task-ID manifest, excluded before final selection')
    p.add_argument('--frozen-benchmark-cohort',type=Path,
                   help='Exact held-out cohort to reproduce without resampling')
    args=p.parse_args()
    cfg=yaml.safe_load(args.config.read_text(encoding='utf-8'))
    if args.smoke_test:
        result=synthetic_smoke(args.output,cfg)
    else:
        if args.stage!='report' and (args.archive is None or args.feasibility_dir is None):
            p.error('--archive and --feasibility-dir are required outside synthetic smoke/report mode')
        result=run(cfg,args.archive,args.feasibility_dir,args.output,hours=args.hours,
                   resume=args.resume,dry_run=args.dry_run,preflight_only=args.preflight_only,
                   stage=args.stage,calibration_path=args.calibration,
                   fpr_validation_path=args.fpr_validation,
                   preelapsed_seconds=args.preelapsed_seconds,
                   single_gpu=args.single_gpu,mode=args.mode,
                   pilot_minutes=args.pilot_minutes,main_minutes=args.main_minutes,
                   benchmark_minutes=args.benchmark_minutes,report_minutes=args.report_minutes,
                   exclude_cohort=args.exclude_cohort,
                   frozen_benchmark_cohort=args.frozen_benchmark_cohort)
        if args.mode=='training-only' and not result['stages']['pilot'].get('continuation_allowed',False):
            raise RuntimeError('Pilot safeguards rejected main training; partial artifacts were exported')
    print(json.dumps(result,indent=2,default=str))


if __name__=='__main__':main()
