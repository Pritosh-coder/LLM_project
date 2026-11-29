"""Lightweight context-aware strength policy and logistic-normal GRPO math."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class SweetStrengthPolicy(nn.Linear):
    def __init__(self, hidden_size: int, *, device='cpu'):
        super().__init__(hidden_size+3,1,device=device,dtype=torch.float32)
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)


class PolicyContextError(ValueError):
    """A deterministic invalid trajectory feature, with small diagnostic metadata."""
    def __init__(self,condition,diagnostics):
        self.condition=condition
        self.diagnostics={**diagnostics,'condition':condition}
        super().__init__(f'Invalid policy context: {condition}')


def context_features(hidden, entropy, green_mass, position, max_positions, vocab_size,
                     *, diagnostics=None, expected_hidden_size=None):
    details=dict(diagnostics or {})
    details.update(hidden_shape=list(hidden.shape),context_dtype=str(hidden.dtype),
                   raw_entropy=float(entropy),raw_green_probability_mass=float(green_mass),
                   generation_position_feature=(position/max_positions if max_positions else None))
    values=hidden.float().flatten()
    def reject(condition):
        details.update(hidden_min=float(values.min()) if values.numel() else None,
                       hidden_max=float(values.max()) if values.numel() else None,
                       hidden_nan_count=int(torch.isnan(values).sum()),
                       hidden_inf_count=int(torch.isinf(values).sum()))
        raise PolicyContextError(condition,details)
    if hidden.ndim!=1 or not values.numel():reject('hidden_shape')
    if expected_hidden_size is not None and values.numel()!=expected_hidden_size:reject('hidden_width')
    if not bool(torch.isfinite(values).all()):reject('hidden_nonfinite')
    if max_positions<=0:reject('max_positions')
    if vocab_size<=1:reject('vocab_size')
    if not 0<=position<max_positions:reject('position')
    if not math.isfinite(entropy):reject('entropy_nonfinite')
    normalized=entropy/math.log(vocab_size)
    details['normalized_entropy']=normalized
    if entropy < -1e-6 or normalized>1+1e-6:reject('entropy_range')
    if not math.isfinite(green_mass):reject('green_mass_nonfinite')
    if green_mass < -1e-6 or green_mass>1+1e-6:reject('green_mass_range')
    mass=min(1.,max(0.,green_mass))
    details['corrected_green_probability_mass']=mass
    context=values.new_tensor((max(0.,min(1.,normalized)),mass,position/max_positions))
    return torch.cat((values,context))


def strength_from_latent(latent, bounds):
    low,high=bounds
    if not 0<=low<high:
        raise ValueError('Strength bounds must satisfy 0 <= low < high')
    return low+(high-low)*torch.sigmoid(latent)


def transformed_logp(latent, mean, bounds):
    """Log density of the actual bounded strength, using its latent action."""
    low,high=bounds
    if not 0<=low<high:
        raise ValueError('Invalid strength bounds')
    normal=-.5*((latent-mean).square()+math.log(2*math.pi))
    log_jacobian=math.log(high-low)+F.logsigmoid(latent)+F.logsigmoid(-latent)
    return normal-log_jacobian


def sample_action(policy, features, generator, bounds, *, diagnostics=None):
    mean=policy(features.float()).reshape(())
    if not torch.isfinite(mean):
        raise PolicyContextError('policy_mean_nonfinite',{
            **(diagnostics or {}),'policy_mean':float(mean)})
    latent=mean+torch.randn((),device=mean.device,generator=generator)
    strength=strength_from_latent(latent,bounds)
    logp=transformed_logp(latent,mean,bounds)
    if not all(bool(torch.isfinite(value)) for value in (latent,strength,logp)):
        raise PolicyContextError('policy_action_nonfinite',{
            **(diagnostics or {}),'policy_mean':float(mean),
            'sampled_latent':float(latent),'sampled_watermark_strength':float(strength)})
    return {'latent':float(latent),'mean':float(mean),'delta':float(strength),
            'old_logp':float(logp)}


def action_loss(policy, features, latents, old_logp, advantage, *,
                bounds, clip=.2, kl_coefficient=.05):
    means=policy(features.float()).flatten()
    current_logp=transformed_logp(latents,means,bounds)
    ratio=(current_logp-old_logp).exp()
    clipped=ratio.clamp(1-clip,1+clip)
    surrogate=-torch.minimum(ratio*advantage,clipped*advantage).mean()
    # KL is invariant under the fixed bijective sigmoid transform.
    reference_kl=.5*means.square().mean()
    return surrogate+kl_coefficient*reference_kl, reference_kl, ratio


def update(policy, optimizer, groups, cfg):
    """Completion-balanced GRPO; every stored action has a matching feature."""
    from code_watermarking.overnight.grpo import advantages
    device=next(policy.parameters()).device
    rows=[]; informative=0; rewards_all=[]
    for group in groups:
        rewards=[record['reward'] for record,features in group]
        rewards_all.extend(rewards)
        if np.std(rewards)<=1e-8:
            continue
        informative+=1
        for (record,features),adv in zip(group,advantages(rewards)):
            actions=record['decisions']
            if len(actions)!=len(features):
                raise ValueError('Action/feature mask mismatch')
            if not actions:
                continue
            rows.append((torch.as_tensor(features,device=device,dtype=torch.float32),
                         torch.tensor([x['latent'] for x in actions],device=device),
                         torch.tensor([x['old_logp'] for x in actions],device=device),float(adv)))
    reward_variance=[float(np.var([record['reward'] for record,_ in group])) for group in groups]
    actions=[action for group in groups for record,_ in group for action in record['decisions']]
    metrics={'groups':len(groups),'informative_groups':informative,
             'action_trajectories':len(rows),'reward_mean':float(np.mean(rewards_all)) if rewards_all else None,
             'reward_std':float(np.std(rewards_all)) if rewards_all else None,
             'within_group_reward_variance':float(np.mean(reward_variance)) if reward_variance else None,
             'policy_action_entropy':float(np.mean([-x['old_logp'] for x in actions])) if actions else None,
             'sampled_strength_mean':float(np.mean([x['delta'] for x in actions])) if actions else None,
             'sampled_strength_std':float(np.std([x['delta'] for x in actions])) if actions else None,
             'sampled_strength_variance':float(np.var([x['delta'] for x in actions])) if actions else None,
             'eligible_token_fraction':float(np.mean([len(record['decisions'])/max(1,record['generated_token_count'])
                 for group in groups for record,_ in group])) if groups else None,
             'actual_watermark_actions':len(actions),'steps':0}
    if not rows:
        return metrics
    # Before any optimizer step, the serialized features must reproduce the
    # behavior density from the exact synchronized policy snapshot.
    with torch.no_grad():
        for features,latents,old,_ in rows:
            calculated=transformed_logp(latents,policy(features).flatten(),
                                        tuple(cfg['strength_bounds']))
            if not torch.isfinite(calculated).all() or not torch.allclose(
                    calculated,old,atol=2e-5,rtol=2e-5):
                raise PolicyContextError('behavior_logp_mismatch',{
                    'max_abs_logp_error':float((calculated-old).abs().max()),
                    'context_dtype':str(features.dtype),
                    'policy_mean':float(policy(features[0]).reshape(())),
                    'sampled_latent':float(latents[0])})
    probe=rows[0][0][0].float()
    with torch.no_grad():
        probe_before=float(strength_from_latent(policy(probe).reshape(()),
                                                tuple(cfg['strength_bounds'])))
    before=[p.detach().clone() for p in policy.parameters()]
    for _ in range(cfg['updates']):
        optimizer.zero_grad(set_to_none=True)
        loss_sum=kl_sum=0.
        for features,latents,old,adv in rows:
            loss,kl,_=action_loss(policy,features,latents,old,adv,
                bounds=tuple(cfg['strength_bounds']),clip=cfg['clip'],kl_coefficient=cfg['kl'])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite GRPO loss')
            (loss/len(rows)).backward()
            loss_sum+=float(loss.detach());kl_sum+=float(kl.detach())
        norm=torch.nn.utils.clip_grad_norm_(policy.parameters(),cfg.get('grad_clip',1.),error_if_nonfinite=True)
        optimizer.step()
        metrics.update(steps=metrics['steps']+1,loss=loss_sum/len(rows),
                       reference_kl=kl_sum/len(rows),gradient_norm=float(norm))
    metrics['parameter_change']=float(sum((p.detach()-b).square().sum()
                                          for p,b in zip(policy.parameters(),before)).sqrt())
    with torch.no_grad():
        probe_after=float(strength_from_latent(policy(probe).reshape(()),
                                               tuple(cfg['strength_bounds'])))
    metrics['action_probe_before']=probe_before
    metrics['action_probe_after']=probe_after
    metrics['action_probe_change']=abs(probe_after-probe_before)
    return metrics
