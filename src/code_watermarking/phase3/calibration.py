"""Prompt-level empirical calibration and held-out false-positive validation."""
from __future__ import annotations

import math

from code_watermarking.evaluation.sensitivity import auc
from .evaluation import wilson


def fit_threshold(control_scores,target_fpr=.01):
    if not 0<target_fpr<1 or len(control_scores)<300:
        raise ValueError('At least 300 independent controls required for 1% FPR calibration')
    values=sorted((x for x in control_scores if x is not None),reverse=True)
    if not values:
        raise ValueError('No scorable controls')
    rank=min(math.floor(target_fpr*len(control_scores)),len(values)-1)
    threshold=values[rank]
    observed=sum(x>threshold for x in values)/len(control_scores)
    return {'threshold':threshold,'target_fpr':target_fpr,'n_prompts':len(control_scores),
            'scorable':len(values),'calibration_fpr':observed,
            'calibration_fpr_ci95':wilson(round(observed*len(control_scores)),len(control_scores)),
            'decision':'strict_gt'}


def validate_threshold(controls,positives,threshold):
    n=len(controls)
    if n<300 or len(positives)!=n:
        raise ValueError('Need matched held-out cohorts with at least 300 prompts')
    fp=sum(x is not None and x>threshold for x in controls)
    tp=sum(x is not None and x>threshold for x in positives)
    return {'n_prompts':n,'false_positives':fp,'true_positives':tp,
            'empirical_fpr':fp/n,'fpr_ci95':wilson(fp,n),
            'empirical_tpr':tp/n,'tpr_ci95':wilson(tp,n),
            'coverage_controls':sum(x is not None for x in controls)/n,
            'coverage_positives':sum(x is not None for x in positives)/n,
            'overall_auroc':auc(controls,positives,overall=True)}
