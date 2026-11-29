"""Experimental policies; the archived linear strength policy remains the default."""
import torch
from torch import nn
from torch.distributions import Bernoulli, Normal


class ContextStrengthPolicy(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(hidden_size+4,128),nn.Tanh(),nn.Linear(128,1))

    def forward(self, hidden, entropy, green_mass, switch_probability, position_fraction):
        context=torch.stack((entropy,green_mass,switch_probability,position_fraction),dim=-1)
        return self.net(torch.cat((hidden.float(),context.float()),dim=-1)).squeeze(-1)


class JointGateStrengthPolicy(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(hidden_size+4,128),nn.Tanh(),nn.Linear(128,2))

    def forward(self, hidden, entropy, green_mass, switch_probability, position_fraction):
        context=torch.stack((entropy,green_mass,switch_probability,position_fraction),dim=-1)
        output=self.net(torch.cat((hidden.float(),context.float()),dim=-1))
        return output[...,0],output[...,1]


def joint_log_probability(gate_logits, means, gates, latents, eligible_mask):
    """Log probability of the actual Bernoulli gate and active Normal strength."""
    gate_logp=Bernoulli(logits=gate_logits).log_prob(gates.float())
    strength_logp=Normal(means,torch.ones_like(means)).log_prob(latents)
    return eligible_mask.float()*(gate_logp+gates.float()*strength_logp)


def joint_reference_kl(gate_logits, means, reference_gate_logits, eligible_mask):
    """KL to Bernoulli reference and unit Normal with zero mean, on eligible positions."""
    current=Bernoulli(logits=gate_logits)
    reference=Bernoulli(logits=torch.full_like(gate_logits,reference_gate_logits))
    bernoulli_kl=torch.distributions.kl_divergence(current,reference)
    return eligible_mask.float()*(bernoulli_kl+current.probs*.5*means.square())


def build_policy(feature_count: int, hidden_size: int, variant='strength'):
    if variant=='strength':
        policy=nn.Linear(hidden_size,1)
        nn.init.zeros_(policy.weight);nn.init.zeros_(policy.bias)
        return policy
    if variant=='context': return ContextStrengthPolicy(hidden_size)
    if variant=='joint': return JointGateStrengthPolicy(hidden_size)
    raise ValueError('Unknown policy variant')
