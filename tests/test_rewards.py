from code_watermarking.training.rewards import weighted_reward


def test_reward_weights():
    assert weighted_reward(1, 0.5, 0.5, weights=(1, 0.25, 0.25)) == 1.25
