"""Correctness-gated experimental SWEET rewards."""
from __future__ import annotations

import math

from .evidence import reliability


MODES={'raw','adjusted','reliable_adjusted','correctness','detect_only',
       'average','average_worst'}


def _evidence_credit(row,mode,cfg):
    n=row['scored_tokens']
    if mode in ('raw','correctness','detect_only','average','average_worst'):
        z=row['raw_z']
        return (1+math.tanh((z-2)/2))/2 if z is not None else 0.
    z=row['continuous_adjusted_evidence']
    if z is None or n<cfg.get('minimum_evidence',5):
        return 0.
    signal=max(0.,math.tanh(z/2))
    if mode=='adjusted':
        return min(1.,n/cfg.get('coverage_target',20))*signal
    return reliability(n,minimum=cfg.get('minimum_evidence',5),
                       tau=cfg.get('reliability_tau',20.))*signal


def reward(original,attacks,cfg):
    mode=cfg.get('mode','raw')
    if mode not in MODES:
        raise ValueError('Unknown SWEET reward mode')
    if type(original.get('passed')) is not bool:
        raise RuntimeError('Missing trusted original grading verdict')
    if any(type(row.get('passed')) is not bool for row in attacks.values()):
        raise RuntimeError('Missing trusted transformed grading verdict')
    correct=float(original['passed'])
    evidence_mode=(cfg.get('evidence_mode','raw') if mode in ('average','average_worst')
                   else 'raw' if mode in ('detect_only','correctness') else mode)
    if evidence_mode not in ('raw','adjusted','reliable_adjusted'):
        raise ValueError('Invalid evidence mode')
    d=0. if mode=='correctness' else _evidence_credit(original,evidence_mode,cfg)
    attack_credit={name:float(row['passed'])*_evidence_credit(row,evidence_mode,cfg)
                   for name,row in attacks.items()}
    values=list(attack_credit.values())
    avg=sum(values)/len(values) if values else 0.
    worst=min(values) if values else 0.
    lam=cfg.get('worst_weight',.3) if mode=='average_worst' else 0.
    if not 0<=lam<=1:
        raise ValueError('Invalid worst-case weight')
    robustness=(1-lam)*avg+lam*worst
    if mode in ('correctness','detect_only'):
        robustness=0.
    length=original.get('generated_token_count',0)
    cap=cfg.get('max_reward_tokens',192)
    if cap<=0:
        raise ValueError('Invalid reward length cap')
    excess=max(0.,length/cap-1.)
    length_penalty=min(cfg.get('max_length_penalty',.5),cfg.get('length_penalty',.05)*excess)
    if mode=='correctness':length_penalty=0.
    base=0. if mode=='detect_only' else 1.
    alpha=0. if mode=='correctness' else cfg.get('alpha',.25)
    beta=0. if mode in ('correctness','detect_only') else cfg.get('beta',.5)
    total=correct*max(0.,base+alpha*d+beta*robustness-length_penalty)
    return {'reward':total,'correctness':bool(original['passed']),
            'detectability':d,'robustness':robustness,'attack_rewards':attack_credit,
            'length_penalty':length_penalty,'reward_mode':mode}
