import pytest
from code_watermarking.overnight.reward import reward


def row(passed=True,n=8,green=7):
    return {'passed':passed,'z_score':None,'scored_tokens':n,'green_count':green}


def test_dense_reward_gated_and_reliable():
    cfg={'mode':'continuous','alpha':.25,'beta':0,'worst_weight':0}
    good=reward(row(),{},cfg)
    assert 1<good['reward']<1.25
    assert reward(row(False),{},cfg)['reward']==0
    assert reward(row(n=2,green=2),{},cfg)['detectability']==0


def test_coverage_saturates_and_grader_failures_raise():
    cfg={'mode':'coverage','alpha':0,'beta':0,'gamma':.1,'coverage_target':20}
    assert reward(row(n=20),{},cfg)['coverage_reward']==1
    assert reward(row(n=200),{},cfg)['coverage_reward']==1
    with pytest.raises(RuntimeError): reward({'passed':None,'z_score':0}, {},cfg)


def test_length_penalty_and_soft_min_are_bounded():
    cfg={'mode':'coverage','alpha':0,'beta':0,'gamma':.1,'coverage_target':20,
         'max_reward_tokens':10,'length_penalty':.1,'max_length_penalty':.5}
    short=reward({**row(n=20),'generated_token_count':10},{},cfg)
    long=reward({**row(n=20),'generated_token_count':20},{},cfg)
    assert long['reward']<short['reward']
    attacks={'a':{'passed':True,'z_score':5},'b':{'passed':False,'z_score':5}}
    soft=reward({'passed':True,'z_score':5},attacks,
                {'mode':'soft_min','alpha':0,'beta':1,'soft_min_temperature':.1})
    assert 0 <= soft['robustness'] <= 1
