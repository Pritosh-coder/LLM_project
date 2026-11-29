"""CPU-only integrity and provenance audit of the final Kaggle exports."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile


MODEL_REVISION = '6d857a7e2ea67aa49af9deb80bad1eb460246b9d'
DATA_REVISION = '4bb6404fdc6cacfda99d4ac4205087b89d32030c'
METHODS = {'unwatermarked', 'green_red', 'codetracer_latest', 'sweet_fixed:2',
           'sweet_initial', 'sweet_trained'}
FIGURES = {'grpo_reward_vs_updates', 'functional_correctness_training',
           'detection_robustness_components', 'policy_kl',
           'informative_group_fraction', 'strength_distribution_before_after',
           'adaptive_vs_fixed_sweet', 'raw_adjusted_roc',
           'detector_score_distributions', 'robustness_transformations',
           'final_method_comparison', 'final_correctness_intervals'}


def verify_zip(path):
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or archive.testzip() is not None:
            raise ValueError(f'Duplicate or corrupt archive members: {path}')
        manifest = json.loads(archive.read('export_manifest.json'))
        if set(names) != set(manifest) | {'export_manifest.json'}:
            raise ValueError(f'Export manifest member mismatch: {path}')
        for name, metadata in manifest.items():
            if name.startswith('/') or '..' in Path(name).parts or '\\' in name:
                raise ValueError(f'Unsafe archive path: {name}')
            raw = archive.read(name)
            if len(raw) != metadata['bytes'] or hashlib.sha256(raw).hexdigest() != metadata['sha256']:
                raise ValueError(f'Export manifest checksum mismatch: {name}')
    return len(manifest)


def exact_mcnemar(left, right):
    better = sum(left[key] and not right[key] for key in left)
    worse = sum(right[key] and not left[key] for key in left)
    n = better + worse
    p = min(1., 2 * sum(math.comb(n, k) for k in range(min(better, worse) + 1)) / 2**n) if n else 1.
    return {'trained_only_correct': better, 'fixed_only_correct': worse,
            'two_sided_exact_p': p}


def audit(results, checkpoints, previous=None):
    verified = {'results': verify_zip(results), 'checkpoints': verify_zip(checkpoints)}
    with ZipFile(results) as archive, ZipFile(checkpoints) as states:
        get = lambda name: json.loads(archive.read(name))
        cohort = get('benchmark/cohort.json')
        train = get('training/cohorts.json')
        selection = get('training/final_checkpoint_selection.json')
        model = get('workers/gpu0/manifests/model.json')
        dataset = get('manifests/dataset.json')
        if (model['model'], model['revision'], dataset['revision']) != (
            'infly/OpenCoder-1.5B-Instruct', MODEL_REVISION, DATA_REVISION):
            raise ValueError('Model or dataset revision mismatch')
        if cohort['planned_tasks'] != 40 or set(cohort['arms']) != METHODS:
            raise ValueError('Final matched cohort mismatch')
        ids = cohort['task_ids']
        if len(ids) != 40 or len(set(ids)) != 40:
            raise ValueError('Final cohort is not 40 distinct tasks')
        if set(ids) & set(sum((train[key] for key in ('pilot', 'main', 'ablation',
                                                    'selection', 'feasibility_task_ids')), [])):
            raise ValueError('Training/development and final test IDs overlap')
        previous_ids = []
        if previous:
            with ZipFile(previous) as prior:
                previous_ids = json.loads(prior.read('benchmark/cohort.json'))['task_ids']
            if set(ids) & set(previous_ids):
                raise ValueError('Final test overlaps the earlier benchmark cohort')
        selected = states.read('checkpoints/selected/state.pt')
        expected = json.loads(states.read('checkpoints/selected/state.sha.json'))['sha256']
        if hashlib.sha256(selected).hexdigest() != expected:
            raise ValueError('Selected checkpoint sidecar mismatch')
        import torch
        selected_state = torch.load(io.BytesIO(selected), map_location='cpu', weights_only=True)
        best_state = torch.load(io.BytesIO(states.read('checkpoints/main/best/state.pt')),
                                map_location='cpu', weights_only=True)
        if (selected_state['policy_sha256'] != best_state['policy_sha256'] or
            any(not torch.equal(value, best_state['model'][key])
                for key, value in selected_state['model'].items())):
            raise ValueError('Selected policy parameters differ from main-best')
        if selection != json.loads(states.read('training/final_checkpoint_selection.json')):
            raise ValueError('Selection provenance differs across exports')
        if selection['source'] != 'main_best' or selection['optimizer_updates'] != 12:
            raise ValueError('Unexpected selected checkpoint provenance')
        names = [name for name in archive.namelist() if name.startswith('benchmark/records/')]
        if len(names) != 240:
            raise ValueError('Expected 240 matched benchmark records')
        records = [get(name) for name in names]
        counts = {method: sum(row['method'] == method for row in records) for method in METHODS}
        if set(counts.values()) != {40}:
            raise ValueError('Benchmark arms are not matched')
        if any(row['task_id'] not in ids for row in records):
            raise ValueError('Benchmark record is outside the frozen cohort')
        if any(row.get('evaluation_policy_sha256') != selection['source_policy_sha256']
               for row in records if row['method'] == 'sweet_trained'):
            raise ValueError('Trained benchmark used a different policy')
        if not FIGURES.issubset({Path(name).stem for name in archive.namelist()
                                 if name.startswith('figures/') and name.endswith('.png')}):
            raise ValueError('One or more final figures are missing')
        transforms = 0
        ruff_black_same = True
        correctness = {method: {} for method in METHODS}
        for row in records:
            detector = next(iter(row['evaluations']))
            evaluation = row['evaluations'][detector]
            correctness[row['method']][row['task_id']] = bool(evaluation['original']['passed'])
            attacks = evaluation['attacks']
            transforms += sum(attack in attacks for attack in
                              ('ruff', 'black', 'comment_removal', 'variable_renaming'))
            ruff_black_same &= attacks['ruff']['source'] == attacks['black']['source']
        if transforms != 960:
            raise ValueError('Expected 960 transformation evaluations')
        rollout_names=[name for name in archive.namelist()
                       if name.startswith('training/rollouts/') and name.endswith('.npz')]
        if len(rollout_names)!=240:
            raise ValueError('Expected 240 completed training rollouts')
        status=get('stage_status.json')['stages']
        if any(status[name]['status']!='complete' for name in ('pilot','main','benchmark')):
            raise ValueError('Training or final benchmark stage is incomplete')
        if get('training/worker_performance.json')['worker_failures']:
            raise ValueError('Final export reports GPU worker failures')
        if len(get('training/pilot_metrics.json'))+len(get('training/main_metrics.json'))!=6:
            raise ValueError('Expected six completed training batches')
        rows = list(csv.DictReader(io.StringIO(archive.read('benchmark/robustness_results.csv').decode())))
        adjusted = {(row['method'], row['attack']): row for row in rows
                    if row['score'] == 'adjusted'}
        metrics = {}
        for method in sorted(METHODS):
            scores = [float(adjusted[(method, attack)]['overall_auroc']) for attack in
                      ('ruff', 'black', 'comment_removal', 'variable_renaming')]
            metrics[method] = {
                'functional_correctness': sum(correctness[method].values()) / 40,
                'clean_adjusted_auroc': float(adjusted[(method, 'original')]['overall_auroc']),
                'mean_attack_adjusted_auroc': sum(scores) / 4,
                'worst_attack_adjusted_auroc': min(scores),
            }
        return {'verified_members': verified, 'model_revision': model['revision'],
                'tokenizer_sha256': model['tokenizer_sha256'],
                'dataset_revision': dataset['revision'], 'cohort_task_ids': ids,
                'previous_benchmark_task_ids': previous_ids,
                'selection_policy_sha256': selection['source_policy_sha256'],
                'selected_state_sha256': expected,
                'benchmark_records': len(records), 'transformations': transforms,
                'ruff_black_identical_source': ruff_black_same,
                'training_rollouts': len(rollout_names),
                'figures_png': len(FIGURES), 'methods': metrics,
                'paired_correctness_vs_fixed2': exact_mcnemar(
                    correctness['sweet_trained'], correctness['sweet_fixed:2'])}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--checkpoints', type=Path, required=True)
    parser.add_argument('--previous-results', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = audit(args.results, args.checkpoints, args.previous_results)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))
