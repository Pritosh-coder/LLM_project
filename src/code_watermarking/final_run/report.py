"""Research tables, publication figures and evidence-limited narrative."""
from __future__ import annotations

import json
from pathlib import Path

from .analysis import write_csv,scalar_score
from .io import atomic_json,atomic_bytes


def _save(fig,root,name):
    fig.tight_layout()
    fig.savefig(root/f'{name}.png',dpi=220,bbox_inches='tight')
    fig.savefig(root/f'{name}.pdf',bbox_inches='tight')


def figures(out,metrics,records,training,ablations):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out);root=out/'figures';root.mkdir(parents=True,exist_ok=True)
    produced=[];skipped=[]
    plt.rcParams.update({'font.size':10,'figure.dpi':150,'axes.spines.top':False,
                         'axes.spines.right':False,'savefig.facecolor':'white'})
    def emit(name,draw,has_data):
        if not has_data:skipped.append(name);return
        fig,ax=plt.subplots(figsize=(6.2,4.1))
        draw(ax);_save(fig,root,name);plt.close(fig);produced.append(name)
    combined=training.get('pilot',[])+training.get('main',[])
    curves=(('grpo_reward_vs_updates','reward_mean','Mean reward'),
            ('functional_correctness_training','functional_correctness','Pass fraction'),
            ('detection_robustness_components',None,'Reward component'),
            ('policy_kl','reference_kl','Reference KL'),
            ('informative_group_fraction',None,'Informative group fraction'))
    for name,field,label in curves:
        def draw(ax,name=name,field=field,label=label):
            x=[r['optimizer_updates'] for r in combined]
            if name=='detection_robustness_components':
                for key in ('detection_reward','robustness_reward'):
                    ax.plot(x,[r.get(key) for r in combined],marker='.',label=key.replace('_',' '))
                ax.legend()
            elif name=='informative_group_fraction':
                ax.plot(x,[r['informative_groups']/max(1,r['groups']) for r in combined],marker='.')
            else:ax.plot(x,[r.get(field) for r in combined],marker='.')
            ax.set(xlabel='Optimizer updates',ylabel=label)
        emit(name,draw,bool(combined))
    strengths={method:[x['delta'] for r in records if r['method']==method for x in r.get('decisions',[])]
               for method in ('sweet_initial','sweet_trained')}
    emit('strength_distribution_before_after',lambda ax:(
        [ax.hist(values,bins=24,alpha=.5,density=True,label=method) for method,values in strengths.items() if values],
        ax.legend(),ax.set(xlabel='Sampled SWEET strength',ylabel='Density')),
        all(strengths.values()))
    originals=[r for r in metrics if r['attack']=='original' and r['score']=='adjusted']
    fixed=[r for r in originals if r['method'].startswith('sweet_fixed:')]
    emit('fixed_sweet_tradeoff',lambda ax:(
        [ax.scatter(r['overall_auroc'],r['functional_correctness'],s=70,label=r['method']) for r in fixed],
        ax.legend(),ax.set(xlabel='Adjusted AUROC',ylabel='Functional correctness')),
        len(fixed)>=2)
    compared=[r for r in originals if r['method'] in ('sweet_trained','sweet_fixed:2')]
    emit('adaptive_vs_fixed_sweet',lambda ax:(
        ax.bar([r['method'] for r in compared],[r['overall_auroc'] for r in compared]),
        ax.set(ylabel='Adjusted AUROC',ylim=(0,1))),len(compared)==2)
    controls={(r['task_id'],r['seed']):r for r in records if r['method']=='unwatermarked'}
    trained=[r for r in records if r['method']=='sweet_trained' and (r['task_id'],r['seed']) in controls]
    def roc(ax):
        for field,label in (('raw_z','Raw'),('adjusted_evidence','Adjusted')):
            pos=[scalar_score(r,'original',field) for r in trained]
            neg=[controls[(r['task_id'],r['seed'])]['evaluations']['sweet']['original']['score'][field]
                 for r in trained]
            observed=sorted({x for x in pos+neg if x is not None})
            points=[(sum(x is not None and x>t for x in neg)/len(neg),
                     sum(x is not None and x>t for x in pos)/len(pos)) for t in [float('-inf'),*observed,float('inf')]]
            ax.plot([p[0] for p in points],[p[1] for p in points],label=label)
        ax.plot([0,1],[0,1],ls='--',color='gray');ax.legend()
        ax.set(xlabel='False-positive rate',ylabel='True-positive rate')
    emit('raw_adjusted_roc',roc,bool(trained))
    def scores(ax):
        for method in ('unwatermarked','sweet_fixed:2','sweet_trained'):
            vals=[scalar_score(r,'original','adjusted_evidence') for r in records if r['method']==method]
            vals=[x for x in vals if x is not None]
            if vals:ax.hist(vals,bins=20,alpha=.45,label=method)
        ax.legend();ax.set(xlabel='Adjusted evidence',ylabel='Count')
    emit('detector_score_distributions',scores,bool(trained))
    robustness=[r for r in metrics if r['method'] in ('sweet_fixed:2','sweet_trained') and r['score']=='adjusted']
    emit('robustness_transformations',lambda ax:(
        [ax.plot([r['attack'] for r in robustness if r['method']==method],
                 [r['overall_auroc'] for r in robustness if r['method']==method],marker='o',label=method)
         for method in ('sweet_fixed:2','sweet_trained')],
        ax.tick_params(axis='x',rotation=30),ax.legend(),ax.set(ylabel='Adjusted AUROC')),
        len(robustness)>=10)
    ablation_rows=[{'variant':name,'reward':result.get('development_common_reward'),
                    'rollouts':result.get('rollouts'),'updates':result.get('optimizer_updates')}
                   for name,result in ablations.items() if result.get('status')=='complete'
                   and result.get('development_common_reward') is not None]
    emit('matched_budget_ablations',lambda ax:(
        ax.bar([r['variant'] for r in ablation_rows],[r['reward'] for r in ablation_rows]),
        ax.tick_params(axis='x',rotation=30),ax.set(ylabel='Common development reward')),
        len(ablation_rows)>=2)
    def method_comparison(ax):
        labels=[r['method'] for r in originals]
        values=[r['overall_auroc'] for r in originals]
        ax.barh(labels,values)
        for index,row in enumerate(originals):
            ci=json.loads(row['auroc_ci95']) if row['auroc_ci95'] else None
            if ci and row['overall_auroc'] is not None:
                ax.errorbar(row['overall_auroc'],index,
                    xerr=[[max(0.,row['overall_auroc']-ci[0])],
                          [max(0.,ci[1]-row['overall_auroc'])]],
                    fmt='none',ecolor='black',capsize=2)
        ax.set(xlabel='Adjusted AUROC with prompt-bootstrap 95% CI',xlim=(0,1))
    emit('final_method_comparison',method_comparison,bool(originals))
    # The remaining requested views use their own data when the benchmark exists.
    def correctness_intervals(ax):
        ax.barh([r['method'] for r in originals],[r['functional_correctness'] for r in originals])
        for index,row in enumerate(originals):
            ci=json.loads(row['functional_ci95']) if row['functional_ci95'] else None
            value=row['functional_correctness']
            if ci and value is not None:
                ax.errorbar(value,index,xerr=[[max(0.,value-ci[0])],[max(0.,ci[1]-value)]],
                            fmt='none',ecolor='black',capsize=2)
        ax.set(xlabel='Pass@1 with 95% CI',xlim=(0,1))
    emit('final_correctness_intervals',correctness_intervals,bool(originals))
    atomic_json(root/'figure_manifest.json',{'produced':produced,'skipped_for_missing_data':skipped})
    return produced,skipped


def tables_and_report(out,summary,metrics,training,ablations,calibration,stages):
    out=Path(out)
    for stage,name in (('pilot','pilot_metrics.jsonl'),('main','grpo_metrics.jsonl')):
        lines=''.join(json.dumps(row,allow_nan=False)+'\n' for row in training.get(stage,[]))
        atomic_bytes(out/'training'/name,lines.encode())
    component_rows=[];selection_rows=[]
    for stage,rows in training.items():
        for row in rows:
            component_rows.append({'stage':stage,'cursor':row['cursor'],
                'reward':row.get('reward_mean'),'correctness':row.get('functional_correctness'),
                'detectability':row.get('detection_reward'),'robustness':row.get('robustness_reward'),
                'reference_kl':row.get('reference_kl')})
        path=out/'training'/f'{stage}_selection.json'
        if path.exists():
            for row in json.loads(path.read_text(encoding='utf-8')):
                selection_rows.append({'stage':stage,**row,
                    'validation_task_ids':json.dumps(row['validation_task_ids'])})
    write_csv(out/'training/reward_components.csv',component_rows)
    write_csv(out/'training/checkpoint_selection.csv',selection_rows)
    write_csv(out/'ablations/ablation_metrics.csv',[
        {'variant':name,'status':result.get('status'),'rollouts':result.get('rollouts'),
         'optimizer_updates':result.get('optimizer_updates'),
         'mean_reward':result.get('mean_reward'),'development_common_reward':
             result.get('development_common_reward'),'initialization':result.get('initialization')}
        for name,result in ablations.items()])
    if calibration:
        score_rows=[];fpr_rows=[]
        for path in sorted((out/'calibration/records').glob('*.json')):
            record=json.loads(path.read_text(encoding='utf-8'))
            for detector,scores in record['scores'].items():
                for field in ('raw_z','adjusted_evidence'):
                    value=scores[field]
                    row={'split':'fpr_validation' if path.stem.startswith('fpr_validation_') else 'calibration',
                         'source_id':record['source_id'],'source_dataset':record['source_dataset'],
                         'prompt_sha256':record['prompt_sha256'],'detector':detector,
                         'score_type':field,'score':value,'scorable':value is not None}
                    # Source IDs and prompt hashes preserve exact cohort provenance.
                    if path.stem.startswith('fpr_validation_'):
                        threshold=calibration['thresholds'][detector][field]['threshold']
                        fpr_rows.append({**row,'threshold':threshold,
                            'false_positive':value is not None and threshold is not None and value>threshold})
                    else:score_rows.append(row)
        write_csv(out/'calibration/calibration_scores.csv',score_rows)
        write_csv(out/'calibration/false_positive_validation.csv',fpr_rows)
    original=[r for r in metrics if r['attack']=='original' and r['score']=='adjusted']
    resolved=out/'config_resolved.yaml'
    cohort_path=out/'training/cohorts.json'
    cohort=json.loads(cohort_path.read_text(encoding='utf-8')) if cohort_path.exists() else {}
    selected_path=out/'training/final_checkpoint_selection.json'
    selected=json.loads(selected_path.read_text(encoding='utf-8')) if selected_path.exists() else {}
    lines=['# Final experiment results','',
        '## Methodology','',
        'Frozen OpenCoder-1.5B with the pinned chat protocol, keyed half-vocabulary SWEET green sets, and entropy gating.',
        'Adaptive GRPO changes watermark strength only. Candidate code is graded by the isolated WASI worker;',
        'trusted host tests return verdicts. Detector scores use retokenized extracted source only.',
        'Generation entropy is prompt-inclusive while detection entropy is source-only; token-context alignment is recorded per generation.',
        'Matched methods share held-out prompts, seeds and decoding settings.',
        'Adjusted evidence is empirically calibrated; its normalization is not guaranteed standard normal.','',
        '## Training and datasets','',
        f"Selected checkpoint: {selected.get('source','unavailable')}; policy SHA-256: {selected.get('source_policy_sha256','unavailable')}.",
        f"Pilot task IDs: {cohort.get('pilot','unavailable')}; main task IDs: {cohort.get('main','unavailable')}.",
        f"Ablation task IDs: {cohort.get('ablation','unavailable')}; selection IDs: {cohort.get('selection','unavailable')}.",
        f"Development feasibility IDs: {cohort.get('feasibility_task_ids','unavailable')}.",
        f"Pilot optimizer updates: {sum(x.get('steps',0) for x in training.get('pilot',[]))}; "+
        f"main updates: {sum(x.get('steps',0) for x in training.get('main',[]))}.",
        'The resolved configuration is in `config_resolved.yaml`.' if resolved.exists() else
        'Resolved configuration unavailable in this partial or synthetic run.','',
        '## Held-out method comparison','',
        f"Held-out records: {summary['n_records']}; distinct MBPP test prompts: {summary['n_distinct_test_prompts']}.",
        f"Calibration status: {summary['threshold_status']}.",'',
        '| Method | Pass@1 | Adjusted AUROC | Detection rate |',
        '|---|---:|---:|---:|']
    def fmt(value):return f'{value:.3f}' if value is not None else 'N/A'
    for row in original:
        lines.append(f"| {row['method']} | {fmt(row['functional_correctness'])} | "+
                     f"{fmt(row['overall_auroc'])} | {fmt(row['detection_rate'])} |")
    lines+=['','## Paired adaptive versus fixed SWEET bias 2','']
    for name,result in summary['paired_adaptive_vs_fixed2'].items():
        lines.append(f"- {name}: {fmt(result['estimate'])}; prompt-bootstrap 95% CI {result['ci95']}.")
    lines+=['','## Matched-budget reward ablations','']
    for name,result in ablations.items():
        lines.append(f"- {name}: {result.get('status','unknown')}; "+
            f"{result.get('rollouts','N/A')} rollouts; common development reward "+
            f"{fmt(result.get('development_common_reward'))}.")
    if not ablations:lines.append('- No completed ablation measurements.')
    lines+=['','## Calibration and statistical limits','',
        f"Independent calibration controls: {calibration.get('calibration_count',0) if calibration else 0}; "+
        f"FPR validation controls: {calibration.get('validation_count',0) if calibration else 0}.",
        'AUROC and paired intervals resample distinct prompts, retaining all seeds of each sampled prompt.',
        'The experiment is exploratory if the independent cohorts have fewer than 300 distinct prompts each.','',
        '## Stage status and limitations','']
    for name,item in stages.items():lines.append(f"- {name}: {item.get('status','unknown')}.")
    lines+=['','No superiority claim is made unless the paired interval excludes zero.',
            'Unscorable outputs count as nondetections in overall metrics. Transformation failures are missing data.',
            'A partial stage is not a complete experiment. HumanEval and multilingual evaluation were not required.']
    atomic_bytes(out/'FINAL_RESULTS.md',('\n'.join(lines)+'\n').encode('utf-8'))
