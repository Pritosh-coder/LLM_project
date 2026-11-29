"""Frozen calibration and coverage-aware evaluation; unscorable = abstention."""
import math
from statistics import mean,median


def calibrate(scores,target=.01):
    if not 0<target<1 or not scores: raise ValueError('Calibration controls required')
    if any(z is not None and not math.isfinite(z) for z in scores): raise ValueError('Invalid score')
    values=sorted((z for z in scores if z is not None),reverse=True)
    allowed=math.floor(target*len(scores))
    threshold=values[min(allowed,len(values)-1)] if values else None
    fp=sum(z>threshold for z in values) if threshold is not None else 0
    return dict(threshold=threshold,n=len(scores),scorable=len(values),calibration_fpr=fp/len(scores),underpowered=len(scores)<300,zero_fp_upper95=1-.05**(1/len(scores)),decision='strict_gt')


def summarize(rows,threshold):
    scores=[r['z_score'] for r in rows if r['z_score'] is not None]; passed=[r['passed'] for r in rows if type(r['passed']) is bool]
    positive=sum(z>threshold for z in scores) if threshold is not None else None
    joint=sum(r['passed'] is True and r['z_score'] is not None and r['z_score']>threshold for r in rows) if threshold is not None and len(passed)==len(rows) else None
    return dict(n=len(rows),coverage=len(scores)/len(rows) if rows else None,mean_z=mean(scores) if scores else None,median_z=median(scores) if scores else None,graded=len(passed),pass_at_1=sum(passed)/len(rows) if rows and len(passed)==len(rows) else None,pass_on_graded=sum(passed)/len(passed) if passed else None,detected_overall=positive/len(rows) if rows and positive is not None else None,detected_conditional=positive/len(scores) if scores and positive is not None else None,joint=joint/len(rows) if rows and joint is not None else None)


def auroc(controls,positives):
    from sklearn.metrics import roc_auc_score
    a=[z for z in controls if z is not None]; b=[z for z in positives if z is not None]
    return float(roc_auc_score([0]*len(a)+[1]*len(b),a+b)) if a and b else None
