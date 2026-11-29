"""Single launcher for the new overnight pipeline. Dry-run requires only PyYAML."""
import argparse
import importlib.metadata as md
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/kaggle_overnight.yaml')
    parser.add_argument('--hours',type=float,default=8)
    parser.add_argument('--output',type=Path,default=Path('/kaggle/working/watermark_run') if Path('/kaggle/working').exists() else ROOT/'outputs/watermark_run')
    parser.add_argument('--resume',action='store_true'); parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--resume-from',type=Path,help='Extracted checkpoint archive directory; copy into empty output')
    parser.add_argument('--skip-install',action='store_true')
    modes=parser.add_mutually_exclusive_group()
    for mode in ('smoke-test','sft-only','grpo-only','evaluate-only'): modes.add_argument('--'+mode,dest='mode',action='store_const',const=mode)
    a=parser.parse_args(); start=time.monotonic()
    if a.hours<=0: parser.error('--hours must be positive')
    if not a.dry_run and not a.skip_install:
        from packaging.requirements import Requirement
        reqs=[Requirement(x) for x in (ROOT/'requirements-kaggle.txt').read_text().splitlines() if x.strip()]
        missing=[]
        for req in reqs:
            try: compatible=md.version(req.name) in req.specifier
            except md.PackageNotFoundError: compatible=False
            if not compatible: missing.append(str(req))
        if missing: subprocess.run([sys.executable,'-m','pip','install',*missing],check=True,timeout=min(900,a.hours*3600))
    import yaml
    cfg=yaml.safe_load(a.config.read_text())
    from code_watermarking.overnight.core import Budget,Deadline
    if a.dry_run:
        print(json.dumps({'mode':a.mode or 'all','output':str(a.output),'hours':a.hours,'config':cfg,'functional_grading':'requires verified isolated backend; otherwise GRPO blocked','stages':['prepare','SFT','SFT validation','grading gate','GRPO or ungraded export','calibration','comparisons','benchmark','export']},indent=2)); return
    if a.resume_from:
        import shutil
        if a.output.exists() and any(a.output.iterdir()): parser.error('--resume-from requires an empty output')
        shutil.copytree(a.resume_from,a.output,dirs_exist_ok=True); a.resume=True
    if not a.skip_install:
        subprocess.run([sys.executable,'-m','pytest','-q',str(ROOT/'tests')],cwd=ROOT,env={**os.environ,'PYTHONPATH':os.pathsep.join([str(ROOT/'src'),str(ROOT/'scripts')])},check=True,timeout=180)
    from code_watermarking.overnight.pipeline import Run,export
    budget=Budget(a.hours*3600-(time.monotonic()-start)); run=Run(cfg,a.output,budget,a.resume)
    try: run.run(a.mode or 'all')
    except (Deadline,KeyboardInterrupt) as e: run.mark('session','partial',reason=str(e) or 'Interrupted')
    except Exception as e:
        run.mark('session','failed',reason=f'{type(e).__name__}: {e}'); raise
    finally: export(a.output,run.status)
if __name__=='__main__': main()
