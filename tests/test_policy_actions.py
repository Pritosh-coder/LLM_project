import torch
from code_watermarking.models.policy_network import joint_log_probability,joint_reference_kl


def test_joint_action_log_prob_masks_inactive_strength():
    logits=torch.zeros(3);means=torch.zeros(3)
    gates=torch.tensor([0,1,1]);latents=torch.tensor([100.,0.,0.])
    mask=torch.tensor([1,1,0])
    value=joint_log_probability(logits,means,gates,latents,mask)
    assert torch.isclose(value[0],torch.tensor(-.69314718))
    assert value[2]==0
    assert joint_reference_kl(logits,means,0.,mask).sum()==0
