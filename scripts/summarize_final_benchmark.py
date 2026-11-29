"""Add task-level intervals and paired fixed-bias comparisons to final outputs."""
import argparse
import json
import math
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from grpo_mbpp_rollouts import read_record


def wilson(successes,n,z=1.959963984540054):
    if not n: return None
    p=successes/n; d=1+z*z/n
    center=(p+z*z/(2*n))/d
    radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0,center-radius),min(1,center+radius)]


def quantile(values,q):
    values=sorted(values)
    if not values: return None
    return values[min(len(values)-1,max(0,int(q*(len(values)-1))))]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output-dir',type=Path,default=Path('/kaggle/working/phase2_final'))
    a=p.parse_args()
    out=a.output_dir
    thresholds=json.loads((out/'frozen_selection.json').read_text(encoding='utf-8'))['thresholds']
    records=[read_record(path)[0] for path in sorted((out/'test').glob('*.npz'))]
    by_method={method:{r['task_id']:r for r in records if r['method']==method} for method in sorted({r['method'] for r in records})}
    result={'n_records':len(records),'methods':{},'paired_differences':{}}
    for method,tasks in by_method.items():
        detector=method if method in ('green_red','sweet') else 'codetracer'
        threshold=thresholds[detector]['threshold']
        rows=[r['evaluations'][detector]['original'] for r in tasks.values()]
        n=len(rows); graded=sum(type(r['passed']) is bool for r in rows)
        passed=sum(r['passed'] is True for r in rows)
        scorable=sum(r['z_score'] is not None for r in rows)
        detected=sum(r['z_score'] is not None and r['z_score']>threshold for r in rows)
        joint=sum(r['passed'] is True and r['z_score'] is not None and r['z_score']>threshold for r in rows)
        attack_retention={}
        for attack in ('ruff','black','comment_removal','variable_renaming','llm_refactoring'):
            if not all(attack in r['evaluations'][detector]['attacks'] for r in tasks.values()): continue
            kept=sum(r['evaluations'][detector]['original']['z_score'] is not None and
                     r['evaluations'][detector]['original']['z_score']>threshold and
                     r['evaluations'][detector]['attacks'][attack]['z_score'] is not None and
                     r['evaluations'][detector]['attacks'][attack]['z_score']>threshold
                     for r in tasks.values())
            attack_retention[attack]=kept/detected if detected else None
        result['methods'][method]={'tasks':n,'graded':graded,'grading_coverage':graded/n if n else None,
            'pass_at_1':passed/n if n and graded==n else None,'pass_on_graded':passed/graded if graded else None,
            'pass_on_graded_ci95':wilson(passed,graded),'detector_coverage':scorable/n if n else None,
            'coverage_ci95':wilson(scorable,n),'detection_rate':detected/n if n else None,
            'detection_ci95':wilson(detected,n),'joint_correct_detection':joint/n if n and graded==n else None,
            'attack_detection_retention':attack_retention}
    if 'trained' in by_method:
        for baseline in ('fixed:1.5','fixed:2','fixed:3'):
            if baseline not in by_method: continue
            common=sorted(set(by_method['trained']) & set(by_method[baseline]))
            pairs=[]
            for task in common:
                arow=by_method['trained'][task]['evaluations']['codetracer']['original']
                brow=by_method[baseline][task]['evaluations']['codetracer']['original']
                if type(arow['passed']) is bool and type(brow['passed']) is bool:
                    pairs.append(int(arow['passed'])-int(brow['passed']))
            rng=random.Random(42)
            boot=[sum(rng.choice(pairs) for _ in pairs)/len(pairs) for _ in range(1000)] if pairs else []
            result['paired_differences'][f'trained_minus_{baseline}']={
                'n':len(pairs),'pass_at_1_difference':sum(pairs)/len(pairs) if pairs else None,
                'bootstrap_ci95':[quantile(boot,.025),quantile(boot,.975)] if boot else None}
    target=out/'final_summary.json'
    target.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(target)


if __name__=='__main__': main()
