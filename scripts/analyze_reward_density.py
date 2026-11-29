"""Read historical reward rows without loading model checkpoints."""
import argparse
import csv
import io
import json
from pathlib import Path
import zipfile


def analyze(archive):
    with zipfile.ZipFile(archive) as z:
        rows=list(csv.DictReader(io.StringIO(z.read('reward_components.csv').decode())))
    correct=[r for r in rows if str(r['correctness']).lower() in ('true','1')]
    def zero(value):
        return abs(float(value)) <= 1e-12
    return {'rollouts':len(rows),'functionally_correct':len(correct),
            'zero_detection':sum(zero(r['detectability']) for r in rows),
            'correct_zero_detection':sum(zero(r['detectability']) for r in correct),
            'correct_zero_detection_and_robustness':sum(zero(r['detectability']) and zero(r['robustness']) for r in correct)}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('outputs/phase2/reward_density.json'))
    a=p.parse_args()
    result=analyze(a.archive)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
