"""Launch exactly one requested ablation with its own policy checkpoint."""
import argparse
from pathlib import Path
import subprocess
import sys
import yaml

ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--ablation',required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--protocol',choices=['legacy','chat'],default='legacy')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    modes=yaml.safe_load((ROOT/'configs/reward_ablation.yaml').read_text(encoding='utf-8'))['modes']
    if a.ablation not in modes: p.error('Unknown ablation: '+a.ablation)
    command=[sys.executable,str(ROOT/'scripts/train_improved_grpo.py'),'--mode',modes[a.ablation],
             '--protocol',a.protocol,'--archive',str(a.archive),
             '--output',f'/kaggle/working/phase2_training/{a.protocol}/{a.ablation}']
    if a.resume: command.append('--resume')
    raise SystemExit(subprocess.call(command))
