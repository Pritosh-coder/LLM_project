import pytest

from code_watermarking.training.rewards import refactoring_robustness_reward, weighted_reward


def test_reward_weights():
    assert weighted_reward(1, 0.5, 0.5, weights=(1, 0.25, 0.25)) == 1.25


def test_robustness_reward_increases_with_post_transform_score():
    kwargs = dict(original_tests_passed=True, transformed_tests_passed=True, target_z=2.0)
    low, middle, high = [refactoring_robustness_reward(z, **kwargs) for z in (0, 2, 4)]
    assert 0 < low < middle == 0.5 < high < 1


@pytest.mark.parametrize("original, transformed, z", [(False, True, 4), (True, False, 4),
                                                     (True, True, None)])
def test_robustness_reward_requires_correctness_and_scored_output(original, transformed, z):
    assert refactoring_robustness_reward(
        z, original_tests_passed=original, transformed_tests_passed=transformed, target_z=2
    ) == 0


def test_robustness_reward_rejects_invalid_scale():
    with pytest.raises(ValueError, match="positive finite scale"):
        refactoring_robustness_reward(
            2.0, original_tests_passed=True, transformed_tests_passed=True, target_z=2, scale=0
        )
