"""Action-space GRPO with completion-balanced reduction and fixed Normal reference."""
import math
import numpy as np
import torch


def new_policy(width, device):
    policy=torch.nn.Linear(width,1,device=device,dtype=torch.float32)
    with torch.no_grad(): policy.weight.zero_(); policy.bias.zero_()
    return policy


def advantages(rewards):
    a=np.asarray(rewards,dtype=np.float64)
    if not np.isfinite(a).all(): raise ValueError('Nonfinite rewards')
    return (a-a.mean())/(a.std()+1e-8)


def action_loss(policy, features, latent, old_logp, adv, clip, beta):
    mu=policy(features.float()).flatten()
    logp=-.5*((latent-mu).square()+math.log(2*math.pi))
    ratio=(logp-old_logp).exp()
    clipped=ratio.clamp(1-clip,1+clip)
    loss=-torch.minimum(ratio*adv,clipped*adv).mean()+beta*.5*mu.square().mean()
    return loss, (ratio.detach()-1).abs().gt(clip).float().mean(), .5*mu.detach().square().mean()


def update(policy, optimizer, groups, cfg):
    device=next(policy.parameters()).device
    rows=[]; informative=0; all_rewards=[]
    for group in groups:
        rewards=[r['reward'] for r,h in group]; all_rewards.extend(rewards)
        adv=advantages(rewards)
        if np.std(rewards)<=1e-8: continue
        informative+=1
        for (row,hidden),a in zip(group,adv):
            acts=row['decisions']
            if not acts: continue
            if hidden.shape!=(len(acts),policy.in_features): raise ValueError('Invalid trace shape')
            rows.append((torch.as_tensor(hidden,device=device),torch.tensor([x['latent'] for x in acts],device=device),torch.tensor([x['old_logp'] for x in acts],device=device),float(a)))
    metrics=dict(groups=len(groups),informative_groups=informative,reward_mean=float(np.mean(all_rewards)),reward_std=float(np.std(all_rewards)),action_trajectories=len(rows),steps=0)
    if not rows: return metrics
    before=[p.detach().clone() for p in policy.parameters()]
    for _ in range(cfg['updates']):
        optimizer.zero_grad(set_to_none=True); loss_sum=clip_sum=kl_sum=0.
        for h,u,old,a in rows:
            loss,clip,kl=action_loss(policy,h,u,old,a,cfg['clip'],cfg['kl'])
            if not torch.isfinite(loss): raise ValueError('Nonfinite GRPO loss')
            (loss/len(rows)).backward(); loss_sum+=float(loss.detach()); clip_sum+=float(clip); kl_sum+=float(kl)
        norm=torch.nn.utils.clip_grad_norm_(policy.parameters(),cfg.get('grad_clip',1.0),error_if_nonfinite=True)
        optimizer.step(); metrics.update(loss=loss_sum/len(rows),clip_fraction=clip_sum/len(rows),reference_kl=kl_sum/len(rows),gradient_norm=float(norm),steps=metrics['steps']+1)
    metrics['parameter_change']=float(sum((p.detach()-b).square().sum() for p,b in zip(policy.parameters(),before)).sqrt())
    return metrics
