import pytest
from code_watermarking.phase3.reward import reward


def score(passed=True,z=2.,n=20,length=100):
    return {'passed':passed,'raw_z':z,'continuous_adjusted_evidence':z,
            'scored_tokens':n,'generated_token_count':length}


def test_correctness_gate_and_infrastructure_missingness():
    cfg={'mode':'reliable_adjusted'}
    assert reward(score(False),{},cfg)['reward']==0
    with pytest.raises(RuntimeError):reward(score(None),{},cfg)
    with pytest.raises(RuntimeError):reward(score(),{'ruff':score(None)},cfg)


def test_adjusted_short_credit_and_length_penalty():
    cfg={'mode':'adjusted','minimum_evidence':5,'coverage_target':20,
         'max_reward_tokens':100,'length_penalty':.1}
    assert reward(score(n=4),{},cfg)['detectability']==0
    assert reward(score(length=200),{},cfg)['reward']<reward(score(length=100),{},cfg)['reward']


def test_average_worst_penalizes_one_failed_attack():
    attacks={'ruff':score(),'black':score(False)}
    base={'mode':'average','evidence_mode':'reliable_adjusted'}
    worst={'mode':'average_worst','evidence_mode':'reliable_adjusted','worst_weight':.5}
    assert reward(score(),attacks,worst)['robustness']<reward(score(),attacks,base)['robustness']


def test_named_detection_mode_cannot_be_overridden_by_aggregation_setting():
    original=score(z=4.)
    original['continuous_adjusted_evidence']=-4.
    result=reward(original,{}, {'mode':'detect_only','evidence_mode':'reliable_adjusted'})
    assert result['detectability']>.5


def test_correctness_only_ablation_is_exact_binary_correctness():
    assert reward(score(length=10000),{}, {'mode':'correctness'})['reward']==1.
    assert reward(score(False,length=10000),{}, {'mode':'correctness'})['reward']==0.
