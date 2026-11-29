"""Rebuild final summaries and the portable checkpoint ZIP from a saved run."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from code_watermarking.overnight.core import read_json
from code_watermarking.overnight.pipeline import export
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True); a=p.parse_args(); export(a.output,read_json(a.output/'run_summary.json'))
