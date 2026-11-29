"""Prompt-clustered final metrics, paired comparisons and figure data."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import random
import statistics

from code_watermarking.evaluation.sensitivity import auc
from code_watermarking.phase3.evaluation import native_detector,wilson
from .io import atomic_json

ATTACKS=('original','ruff','black','comment_removal','variable_renaming')


def write_csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    columns=list(dict.fromkeys(key for row in rows for key in row))
    temporary=path.with_name(path.name+'.partial')
    with temporary.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    temporary.replace(path)


def clustered_ci(rows,statistic,*,replicates=400,seed=42):
    prompts=sorted({row['task_id'] for row in rows})
    if len(prompts)<2:return None
    grouped={task:[row for row in rows if row['task_id']==task] for task in prompts}
    rng=random.Random(seed);values=[]
    for _ in range(replicates):
        sample=[row for task in (rng.choice(prompts) for _ in prompts) for row in grouped[task]]
        value=statistic(sample)
        if value is not None and math.isfinite(value):values.append(value)
    if not values:return None
    values.sort()
    return [values[int(.025*(len(values)-1))],values[int(.975*(len(values)-1))]]


def scalar_score(record,attack,field):
    detector=native_detector(record['method'])
    entry=record['evaluations'][detector]
    item=entry['original'] if attack=='original' else entry['attacks'][attack]
    return item['score'][field]


def verdict(record,attack):
    detector=native_detector(record['method'])
    entry=record['evaluations'][detector]
    item=entry['original'] if attack=='original' else entry['attacks'][attack]
    return item['passed']


def detected(score,threshold):
    return score is not None and threshold is not None and score>threshold


def method_metrics(records,controls,thresholds):
    output=[]
    for method in sorted({r['method'] for r in records}):
        detector=native_detector(method)
        arm=[r for r in records if r['method']==method and (r['task_id'],r['seed']) in controls]
        if not arm:continue
        matching=[controls[(r['task_id'],r['seed'])] for r in arm]
        adjusted_threshold=thresholds.get(detector,{}).get('adjusted_evidence',{}).get('threshold')
        robust_per_record=[];functional_robustness=[]
        for record in arm:
            attacks=record['evaluations'][detector]['attacks']
            if any(str(attacks[name].get('transform_status') or '').startswith('failed:')
                   for name in ATTACKS[1:]):continue
            hits=[detected(attacks[name]['score']['adjusted_evidence'],adjusted_threshold)
                  for name in ATTACKS[1:]]
            robust_per_record.append((sum(hits)/len(hits),min(hits)))
            grades=[attacks[name]['passed'] for name in ATTACKS[1:]]
            if all(type(value) is bool for value in grades):
                functional_robustness.append((sum(grades)/len(grades),min(grades)))
        for attack in ATTACKS:
            def success(row):
                if attack=='original':return True
                item=row['evaluations'][detector]['attacks'][attack]
                control=controls[(row['task_id'],row['seed'])]['evaluations'][detector]['attacks'][attack]
                return not any(str(x.get('transform_status') or '').startswith('failed:')
                               for x in (item,control))
            active=[r for r in arm if success(r)]
            if not active:continue
            for field,label in (('raw_z','raw'),('adjusted_evidence','adjusted')):
                positive=[scalar_score(r,attack,field) for r in active]
                negative=[controls[(r['task_id'],r['seed'])]['evaluations'][detector]
                    ['original' if attack=='original' else 'attacks']
                    [attack]['score'][field] if attack!='original' else
                    controls[(r['task_id'],r['seed'])]['evaluations'][detector]['original']['score'][field]
                    for r in active]
                threshold=thresholds.get(detector,{}).get(field,{}).get('threshold')
                valid=[verdict(r,attack) for r in active]
                graded=[v for v in valid if type(v) is bool]
                tp=sum(detected(x,threshold) for x in positive)
                joint=sum(v is True and detected(x,threshold) for v,x in zip(valid,positive))
                auc_value=auc(negative,positive,overall=True)
                conditioned=auc(negative,positive,overall=False)
                paired=[{'task_id':r['task_id'],'positive':p,'negative':n} for r,p,n in zip(active,positive,negative)]
                ci=clustered_ci(paired,lambda sample:auc([x['negative'] for x in sample],
                                                         [x['positive'] for x in sample],overall=True))
                original_scores=[scalar_score(r,'original',field) for r in active]
                retained=sum(detected(post,threshold) and detected(before,threshold)
                             for post,before in zip(positive,original_scores))
                original_hits=sum(detected(x,threshold) for x in original_scores)
                correctness_rows=[{'task_id':r['task_id'],'passed':v} for r,v in zip(active,valid)
                                  if type(v) is bool]
                detection_rows=[{'task_id':r['task_id'],'hit':detected(x,threshold)}
                                for r,x in zip(active,positive)]
                correctness_ci=clustered_ci(correctness_rows,
                    lambda sample:sum(x['passed'] for x in sample)/len(sample)) if correctness_rows else None
                detection_ci=clustered_ci(detection_rows,
                    lambda sample:sum(x['hit'] for x in sample)/len(sample)) if threshold is not None else None
                output.append({'method':method,'attack':attack,'score':label,'n':len(active),
                    'n_attempted':len(arm),'failed_transformations':len(arm)-len(active),
                    'distinct_prompts':len({r['task_id'] for r in active}),
                    'transformation_success':len(active)/len(arm),
                    'grading_coverage':len(graded)/len(active),
                    'graded_count':len(graded),
                    'functional_correctness':sum(graded)/len(graded) if graded else None,
                    'functional_ci95':json.dumps(correctness_ci or wilson(sum(graded),len(graded))) if graded else None,
                    'detector_coverage':sum(x is not None for x in positive)/len(positive),
                    'mean_score':statistics.mean(x for x in positive if x is not None)
                        if any(x is not None for x in positive) else None,
                    'overall_auroc':auc_value,'coverage_conditioned_auroc':conditioned,
                    'auroc_ci95':json.dumps(ci),'threshold':threshold,
                    'detection_rate':tp/len(active) if threshold is not None else None,
                    'detection_ci95':json.dumps(detection_ci or wilson(tp,len(active))) if threshold is not None else None,
                    'joint_correct_detection':joint/len(graded) if threshold is not None and graded else None,
                    'detection_retention':retained/original_hits if threshold is not None and original_hits else None,
                    'mean_attack_detection':statistics.mean(x[0] for x in robust_per_record)
                        if threshold is not None and robust_per_record else None,
                    'worst_attack_detection':statistics.mean(x[1] for x in robust_per_record)
                        if threshold is not None and robust_per_record else None,
                    'mean_attack_functional_correctness':statistics.mean(x[0] for x in functional_robustness)
                        if functional_robustness else None,
                    'worst_attack_functional_correctness':statistics.mean(x[1] for x in functional_robustness)
                        if functional_robustness else None,
                    'observed_control_fpr':sum(detected(x,threshold) for x in negative)/len(negative)
                        if threshold is not None else None})
    return output


def paired_comparison(records,field,threshold=None):
    pairs={}
    for record in records:
        if record['method'] in ('sweet_trained','sweet_fixed:2'):
            pairs.setdefault((record['task_id'],record['seed']),{})[record['method']]=record
    rows=[]
    for (task,seed),pair in pairs.items():
        if len(pair)!=2:continue
        trained=pair['sweet_trained'];fixed=pair['sweet_fixed:2']
        a=scalar_score(trained,'original',field);b=scalar_score(fixed,'original',field)
        trained_verdict=verdict(trained,'original');fixed_verdict=verdict(fixed,'original')
        graded=type(trained_verdict) is bool and type(fixed_verdict) is bool
        rows.append({'task_id':task,'seed':seed,
            'correctness_difference':float(trained_verdict)-float(fixed_verdict) if graded else None,
            'detection_difference':int(detected(a,threshold))-int(detected(b,threshold)) if threshold is not None else None,
            'joint_difference':int(trained_verdict and detected(a,threshold))-
                int(fixed_verdict and detected(b,threshold)) if threshold is not None and graded else None,
            'adjusted_score_difference':a-b if a is not None and b is not None else None})
    summary={}
    for field_name in ('correctness_difference','detection_difference','joint_difference','adjusted_score_difference'):
        available=[r for r in rows if r[field_name] is not None]
        value=statistics.mean(r[field_name] for r in available) if available else None
        ci=clustered_ci(available,lambda sample:statistics.mean(r[field_name] for r in sample)) if available else None
        summary[field_name]={'estimate':value,'ci95':ci,
            'supports_positive_difference':ci is not None and ci[0]>0}
    return rows,summary


def analyze(out,threshold_result=None,*,development_only=False):
    out=Path(out)
    paths=sorted((out/'benchmark/records').glob('*.json'))
    records=[json.loads(path.read_text(encoding='utf-8')) for path in paths]
    controls={(r['task_id'],r['seed']):r for r in records if r['method']=='unwatermarked'}
    thresholds=(threshold_result or {}).get('thresholds',{})
    metrics=method_metrics(records,controls,thresholds) if records else []
    paired_rows,paired=paired_comparison(records,'adjusted_evidence',
        thresholds.get('sweet',{}).get('adjusted_evidence',{}).get('threshold'))
    paired_map={}
    for record in records:
        if record['method'] in ('sweet_trained','sweet_fixed:2'):
            paired_map.setdefault((record['task_id'],record['seed']),{})[record['method']]=record
    auc_pairs=[]
    for key,pair in paired_map.items():
        if len(pair)!=2 or key not in controls:continue
        control=controls[key]['evaluations']['sweet']['original']['score']
        auc_pairs.append({'task_id':key[0],
            'trained':pair['sweet_trained']['evaluations']['sweet']['original']['score'],
            'fixed':pair['sweet_fixed:2']['evaluations']['sweet']['original']['score'],
            'control':control})
    for field,label in (('raw_z','raw_auroc_difference'),
                        ('adjusted_evidence','adjusted_auroc_difference')):
        def difference(sample):
            control=[x['control'][field] for x in sample]
            return auc(control,[x['trained'][field] for x in sample],overall=True)-\
                   auc(control,[x['fixed'][field] for x in sample],overall=True)
        estimate=difference(auc_pairs) if auc_pairs else None
        ci=clustered_ci(auc_pairs,difference) if auc_pairs else None
        paired[label]={'estimate':estimate,'ci95':ci,
                       'supports_positive_difference':ci is not None and ci[0]>0}
    write_csv(out/'benchmark/final_benchmark.csv',[r for r in metrics if r['attack']=='original'])
    write_csv(out/'benchmark/robustness_results.csv',metrics)
    write_csv(out/'benchmark/paired_comparisons.csv',paired_rows)
    write_csv(out/'benchmark/confidence_intervals.csv',[
        {'method':r['method'],'attack':r['attack'],'score':r['score'],
         'functional_ci95':r['functional_ci95'],'auroc_ci95':r['auroc_ci95'],
         'detection_ci95':r['detection_ci95']} for r in metrics])
    result={'n_records':len(records),'n_distinct_test_prompts':len({r['task_id'] for r in records}),
        'methods':sorted({r['method'] for r in records}),
        'paired_adaptive_vs_fixed2':paired,
        'threshold_status':'independent' if threshold_result and threshold_result.get('calibration_count',0)>=300
            and threshold_result.get('validation_count',0)>=300 else 'provisional_or_unavailable',
        'exploratory_development_used_for_selection':True,'test_used_for_selection':False}
    atomic_json(out/'run_summary.json',result)
    return result,metrics,records
