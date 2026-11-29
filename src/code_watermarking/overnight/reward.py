"""Reward modes. Unknown verdicts are never treated as failed candidate tests."""
from math import exp, isfinite, log, sqrt, tanh


def score(z):
    if z is None: return 0.
    if not isfinite(z): raise ValueError('Invalid detector score')
    return (1+tanh((z-2)/2))/2


def reward(original, attacks, cfg):
    c=original['passed']
    if type(c) is not bool: raise RuntimeError('Missing trusted functional verdict')
    mode=cfg.get('mode','full')
    n=original.get('scored_tokens', 0)
    evidence_z=original.get('z_score')
    if evidence_z is None and n > 0 and original.get('green_count') is not None:
        evidence_z=(2*original['green_count']-n)/sqrt(n)
    if mode == 'relative':
        control=original.get('matched_control_z')
        if control is None:
            raise ValueError('Relative reward requires a matched control score')
        evidence_z = evidence_z - control if evidence_z is not None else None
    if mode in ('continuous','coverage','reliability','relative'):
        reliability=n/(n+cfg.get('reliability_tau',20)) if n >= cfg.get('minimum_evidence',5) else 0.
        d=reliability*score(evidence_z)
    else:
        reliability=1. if original['z_score'] is not None else 0.
        d=score(original['z_score'])
    coverage=min(1., n/max(1,cfg.get('coverage_target',20)))
    values={}
    for name,row in attacks.items():
        if type(row['passed']) is not bool: raise RuntimeError('Missing transformed verdict')
        values[name]=float(row['passed'])*score(row['z_score'])
    if mode=='ruff': values={'ruff':values['ruff']}
    v=list(values.values()); avg=sum(v)/len(v) if v else 0.; worst=min(v) if v else 0.
    lam=0. if mode in ('average','ruff') else cfg.get('worst_weight',.3)
    if mode == 'hard_min':
        b=worst
    elif mode == 'soft_min' and v:
        temperature=cfg.get('soft_min_temperature',.1)
        if temperature <= 0: raise ValueError('Positive soft minimum temperature required')
        b=-temperature*log(sum(exp(-x/temperature) for x in v)/len(v))
    else:
        b=(1-lam)*avg+lam*worst
    base=0. if mode in ('legacy','detect_only') else 1.
    alpha=0. if mode=='correctness' else cfg['alpha']
    beta=0. if mode in ('correctness','detect_only','no_robustness') else cfg['beta']
    if mode not in ('full','legacy','detect_only','correctness','no_robustness','ruff','average',
                    'continuous','coverage','reliability','relative','hard_min','soft_min'):
        raise ValueError('Unknown reward mode')
    q=coverage if mode=='coverage' else 0.
    length=original.get('generated_token_count')
    baseline=original.get('matched_control_token_count')
    if length and baseline:
        excess=max(0., length/max(1,baseline)-cfg.get('max_length_multiplier',1.5))
    elif length and cfg.get('max_reward_tokens'):
        excess=max(0., length/cfg['max_reward_tokens']-1.)
    else:
        excess=0.
    penalty=min(cfg.get('max_length_penalty',.5), cfg.get('length_penalty',.1)*excess)
    total=float(c)*max(0.,base+alpha*d+beta*b+cfg.get('gamma',.1)*q-penalty)
    return {'reward':total,'correctness':c,'detectability':d,'robustness':b,
            'coverage_reward':q,'reliability':reliability,'continuous_z':evidence_z,
            'length_penalty':penalty,'attack_rewards':values}
