"""Prompt-clustered feasibility summaries and conservative pilot gate."""
from __future__ import annotations

import math
import random
from statistics import mean,pvariance

from code_watermarking.evaluation.sensitivity import auc
from .reward import reward


def native_detector(method):
    if method=='green_red': return 'green_red'
    if method.startswith(('sweet_','ablation_')): return 'sweet'
    return 'codetracer'


def wilson(success,n):
    if n==0: return None
    z=1.959963984540054;p=success/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den
    radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0.,center-radius),min(1.,center+radius)]


def _bootstrap_auc(controls,positive,keys,*,field,replicates=400):
    prompts=sorted({task for task,_ in keys})
    if len(prompts)<2:return None
    rng=random.Random(42);values=[]
    indices={task:[i for i,(t,_) in enumerate(keys) if t==task] for task in prompts}
    for _ in range(replicates):
        sampled=[i for task in (rng.choice(prompts) for _ in prompts) for i in indices[task]]
        value=auc([controls[i].get(field) for i in sampled],
                  [positive[i].get(field) for i in sampled],overall=True)
        if value is not None:values.append(value)
    values.sort()
    return [values[int(.025*(len(values)-1))],values[int(.975*(len(values)-1))]] if values else None


def summarize(records,reward_cfg):
    controls={(r['task_id'],r['seed']):r for r in records if r['method']=='unwatermarked'}
    result={'methods':{},'matched_pairs':{},'adaptive_reward_groups':{},'feasibility_gate':{}}
    methods=sorted({r['method'] for r in records})
    for method in methods:
        detector=native_detector(method)
        arm=[r for r in records if r['method']==method and (r['task_id'],r['seed']) in controls]
        keys=[(r['task_id'],r['seed']) for r in arm]
        positive=[r['evaluations'][detector]['original']['score'] for r in arm]
        negative=[controls[key]['evaluations'][detector]['original']['score'] for key in keys]
        passed=[r['evaluations'][detector]['original']['passed'] for r in arm]
        raw=[x['raw_z'] for x in positive];adjusted=[x['adjusted_evidence'] for x in positive]
        result['methods'][method]={
            'detector':detector,'n':len(arm),'distinct_tasks':len({r['task_id'] for r in arm}),
            'grading_coverage':sum(type(x) is bool for x in passed)/len(passed) if passed else None,
            'functional_correctness':mean(passed) if passed and all(type(x) is bool for x in passed) else None,
            'functional_ci95':wilson(sum(x is True for x in passed),len(passed)) if passed and all(type(x) is bool for x in passed) else None,
            'raw_coverage':sum(x is not None for x in raw)/len(raw) if raw else None,
            'adjusted_coverage':sum(x is not None for x in adjusted)/len(adjusted) if adjusted else None,
            'mean_raw_z':mean(x for x in raw if x is not None) if any(x is not None for x in raw) else None,
            'mean_adjusted_evidence':mean(x['continuous_adjusted_evidence'] for x in positive if x['continuous_adjusted_evidence'] is not None) if any(x['continuous_adjusted_evidence'] is not None for x in positive) else None,
            'mean_green_fraction':mean(x['green_fraction'] for x in positive if x['green_fraction'] is not None) if any(x['green_fraction'] is not None for x in positive) else None,
            'mean_green_mass':mean(x['mean_green_probability_mass'] for x in positive if x['mean_green_probability_mass'] is not None) if any(x['mean_green_probability_mass'] is not None for x in positive) else None,
            'mean_green_cardinality':mean(x['mean_green_set_cardinality'] for x in positive if x['mean_green_set_cardinality'] is not None) if any(x['mean_green_set_cardinality'] is not None for x in positive) else None,
            'raw_auc_overall':auc([x['raw_z'] for x in negative],raw,overall=True),
            'adjusted_auc_overall':auc([x['continuous_adjusted_evidence'] for x in negative],
                                         [x['continuous_adjusted_evidence'] for x in positive],overall=True),
            'adjusted_auc_ci95':_bootstrap_auc(negative,positive,keys,field='continuous_adjusted_evidence') if arm else None,
            'mean_length':mean(r['generated_token_count'] for r in arm) if arm else None,
            'code_equal_to_unwatermarked':mean(r['source']==controls[key]['source'] for r,key in zip(arm,keys)) if arm else None,
            'post_attack':{}}
        for attack in ('ruff','black','comment_removal','variable_renaming'):
            attack_rows=[r['evaluations'][detector]['attacks'][attack]['score'] for r in arm]
            attack_controls=[controls[key]['evaluations'][detector]['attacks'][attack]['score'] for key in keys]
            result['methods'][method]['post_attack'][attack]={
                'adjusted_coverage':mean(x['adjusted_evidence'] is not None for x in attack_rows) if attack_rows else None,
                'mean_adjusted_evidence':mean(x['continuous_adjusted_evidence'] for x in attack_rows if x['continuous_adjusted_evidence'] is not None) if any(x['continuous_adjusted_evidence'] is not None for x in attack_rows) else None,
                'raw_auc_overall':auc([x['raw_z'] for x in attack_controls],
                                      [x['raw_z'] for x in attack_rows],overall=True),
                'adjusted_auc_overall':auc([x['continuous_adjusted_evidence'] for x in attack_controls],
                                           [x['continuous_adjusted_evidence'] for x in attack_rows],overall=True)}
    fixed_one={(r['task_id'],r['seed']):r for r in records if r['method']=='sweet_fixed:1'}
    for method in ('sweet_fixed:2','sweet_fixed:3','sweet_fixed:4'):
        arm=[r for r in records if r['method']==method and (r['task_id'],r['seed']) in fixed_one]
        result['matched_pairs'][f'{method}_vs_fixed1']={'n':len(arm),
            'code_changed_fraction':mean(r['source']!=fixed_one[(r['task_id'],r['seed'])]['source'] for r in arm) if arm else None,
            'tokens_changed_fraction':mean(r['token_ids']!=fixed_one[(r['task_id'],r['seed'])]['token_ids'] for r in arm) if arm else None}
    groups={}
    for r in records:
        if r['method']!='sweet_adaptive':continue
        ev=r['evaluations']['sweet']
        original={**ev['original']['score'],'passed':ev['original']['passed'],
                  'generated_token_count':r['generated_token_count']}
        attacks={name:{**row['score'],'passed':row['passed']}
                 for name,row in ev['attacks'].items()}
        if type(original['passed']) is not bool or any(type(x['passed']) is not bool for x in attacks.values()):continue
        components=reward(original,attacks,reward_cfg)
        groups.setdefault(r['task_id'],[]).append(components)
    variances=[pvariance(x['reward'] for x in group) for group in groups.values() if len(group)>1]
    watermark_informative=[pvariance(x['detectability'] for x in group)>1e-8
                           for group in groups.values() if len(group)>1]
    result['adaptive_reward_groups']={'groups_with_repeats':len(variances),
        'mean_within_task_reward_variance':mean(variances) if variances else None,
        'watermark_informative_fraction':mean(watermark_informative) if watermark_informative else None}
    strongest=max((result['methods'][x]['adjusted_auc_overall'] or 0 for x in ('sweet_fixed:3','sweet_fixed:4') if x in result['methods']),default=0)
    changed=max((result['matched_pairs'][x]['code_changed_fraction'] or 0 for x in ('sweet_fixed:3_vs_fixed1','sweet_fixed:4_vs_fixed1') if x in result['matched_pairs']),default=0)
    informative=result['adaptive_reward_groups']['watermark_informative_fraction'] or 0
    task_count=len({r['task_id'] for r in records if r['method']=='sweet_adaptive'})
    passed=task_count>=25 and strongest>=.6 and changed>=.1 and informative>=.2
    result['feasibility_gate']={'pilot_allowed_by_predefined_screen':passed,
        'criteria':{'distinct_adaptive_tasks_at_least_25':task_count>=25,
                    'fixed_sweet_adjusted_auc_at_least_0_6':strongest>=.6,
                    'strong_bias_changes_code_at_least_0_1':changed>=.1,
                    'informative_adaptive_groups_at_least_0_2':informative>=.2},
        'note':'Exploratory development screen; inspect CIs and grading before manually launching pilot.'}
    return result
