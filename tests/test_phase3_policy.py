import math

import pytest
import torch

from code_watermarking.phase3.policy import (SweetStrengthPolicy,action_loss,
    context_features,sample_action,strength_from_latent,transformed_logp)


def test_actual_bounded_action_density_and_ratio():
    policy=SweetStrengthPolicy(2)
    features=context_features(torch.tensor([1.,2.]),1.,.5,1,10,10)
    action=sample_action(policy,features,torch.Generator().manual_seed(5),(0.,4.))
    assert 0<action['delta']<4
    assert action['old_logp']==pytest.approx(float(transformed_logp(
        torch.tensor(action['latent']),torch.tensor(action['mean']),(0.,4.))))
    loss,kl,ratio=action_loss(policy,features[None,:],
        torch.tensor([action['latent']]),torch.tensor([action['old_logp']]),1.,
        bounds=(0.,4.))
    assert ratio.item()==pytest.approx(1.,abs=1e-6)
    assert kl.item()==0
    loss.backward()
    assert policy.weight.grad is not None


def test_bounds_and_context_validation():
    assert strength_from_latent(torch.tensor(0.),(1.,3.)).item()==2
    with pytest.raises(ValueError):strength_from_latent(torch.tensor(0.),(3.,1.))
    with pytest.raises(ValueError):context_features(torch.zeros(2),1.,1.1,1,10,10)
