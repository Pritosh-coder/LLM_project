"""Rescore cached CodeTracer features under detector-only thresholds."""
import argparse
import json
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from code_watermarking.evaluation.sensitivity import auc, calibrate_clustered, rescore

SWITCHES = (.1, .3, .5, .7)
MINIMUMS = (5, 10, 15, 20)
ENTROPIES = (None, .01, .05, .10)


def load_records(folder):
    return [json.loads(p.read_text(encoding='utf-8')) for p in sorted(folder.glob('*.json'))]


def summarize(records, controls, config, threshold):
    scores = [rescore(r['features'], **config) for r in records]
    control_scores = [rescore(r['features'], **config) for r in controls]
    z = [x['z_score'] for x in scores]
    cz = [x['z_score'] for x in control_scores]
    graded = [r['passed'] for r in records]
    return {'n': len(records), 'graded': sum(type(x) is bool for x in graded),
            'functional_correctness': sum(x is True for x in graded) / len(graded) if graded and all(type(x) is bool for x in graded) else None,
            'coverage': sum(x is not None for x in z) / len(z) if z else None,
            'eligible_positions': [x['scored_tokens'] for x in scores],
            'mean_switch_probability': mean(f['switch_probability'] for r in records for f in r['features']) if any(r['features'] for r in records) else None,
            'green_fractions': [x['green_fraction'] for x in scores],
            'z_scores': z, 'control_z_scores': cz,
            'mean_z': mean(x for x in z if x is not None) if any(x is not None for x in z) else None,
            'median_z': median(x for x in z if x is not None) if any(x is not None for x in z) else None,
            'auroc_scorable': auc(cz, z), 'auroc_overall': auc(cz, z, overall=True),
            'detection_rate': sum(x is not None and threshold is not None and x > threshold for x in z) / len(z) if z else None,
            'joint_correct_detection': sum(p is True and x is not None and threshold is not None and x > threshold for p, x in zip(graded, z)) / len(z) if z and all(type(p) is bool for p in graded) else None,
            'observed_control_fpr': sum(x is not None and threshold is not None and x > threshold for x in cz) / len(cz) if cz else None}


def analyze(records, calibration):
    result = []
    for switch in SWITCHES:
        for minimum in MINIMUMS:
            for entropy in ENTROPIES:
                settings = dict(switch_threshold=switch, min_positions=minimum, entropy_threshold=entropy)
                for protocol in sorted({r['protocol'] for r in records}):
                    controls = [r['evaluations']['original'] | {'task_id': r['task_id']}
                                for r in calibration if r['protocol'] == protocol]
                    if not controls:
                        continue
                    cal_rows = [{'task_id': r['task_id'], 'z_score': rescore(r['features'], **settings)['z_score']} for r in controls]
                    cal = calibrate_clustered(cal_rows)
                    subset = [r for r in records if r['protocol'] == protocol]
                    for method in sorted({r['method'] for r in subset}):
                        arm = [r for r in subset if r['method'] == method]
                        for attack in ('original', 'ruff', 'black', 'comment_removal', 'variable_renaming'):
                            data = [r['evaluations'][attack] for r in arm if attack in r['evaluations']]
                            if not data:
                                continue
                            attack_controls = [r['evaluations'][attack] for r in subset
                                               if r['method'] == 'unwatermarked' and attack in r['evaluations']]
                            row = summarize(data, attack_controls or controls, settings, cal['threshold'])
                            result.append({'protocol': protocol, 'method': method, 'attack': attack,
                                           **settings, 'configuration_scope':'detector_only',
                                           'detector':'codetracer',
                                           'generator_entropy_change_requires_regeneration':True,
                                           'calibration': cal, **row})
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output-dir', type=Path, default=Path('outputs/phase2_kaggle'))
    a = p.parse_args()
    records = load_records(a.output_dir / 'records')
    calibration = load_records(a.output_dir / 'calibration')
    if not records or not calibration:
        raise SystemExit('Need diagnostic records and independent calibration controls')
    result = analyze(records, calibration)
    target = a.output_dir / 'detector_sensitivity.json'
    target.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(f'Saved {len(result)} detector-only configurations to {target}')


if __name__ == '__main__':
    main()
