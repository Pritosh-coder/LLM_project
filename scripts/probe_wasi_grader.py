"""Run the real candidate-grader compatibility checks before GPU training."""
import os
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
os.environ['WM_GRADER_BACKEND'] = 'wasi'
from code_watermarking.overnight import wasi_backend
from code_watermarking.overnight.grading import Grader

wasi_backend.prepare()
# Expose stderr from a trusted interpreter boot separately from candidate probes.
subprocess.run(wasi_backend.command('import sys, math, json; print("Guest:",sys.platform,sys.version); print("Math:",math.sqrt(4))'),
               cwd='/', env=Grader().env(), stdin=subprocess.DEVNULL, check=True, timeout=60)
grader = Grader()
ready = grader.probe()
print('Grader ready:', ready)
print('Reason:', grader.reason)
raise SystemExit(0 if ready else 1)
