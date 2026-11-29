import math

import pytest

from code_watermarking.phase3.evidence import distinct_trigrams,summarize_evidence,reliability


def test_adjusted_evidence_accounts_for_high_natural_green_mass():
    features=[{'green':True,'green_probability_mass':.9,'green_set_cardinality':5} for _ in range(10)]
    result=summarize_evidence(features,min_positions=5)
    assert result['green_fraction']==1
    assert result['mean_green_set_cardinality']==5
    assert result['mean_green_probability_mass']==pytest.approx(.9)
    assert result['evidence_sum']==pytest.approx(1.)
    assert result['continuous_adjusted_evidence']==pytest.approx(1/math.sqrt(.9))
    assert result['raw_z']>result['adjusted_evidence']


def test_zero_variance_and_short_spans_fail_closed():
    zero=summarize_evidence([{'green':True,'green_probability_mass':1.,
                             'green_set_cardinality':5} for _ in range(10)])
    assert zero['adjusted_evidence'] is None
    assert reliability(4,minimum=5)==0
    assert reliability(20,minimum=5,tau=20)==.5
    with pytest.raises(ValueError):
        summarize_evidence([{'green':True,'green_probability_mass':1.1,'green_set_cardinality':5}])


def test_distinct_trigrams_remove_exact_repeats():
    grams=list(distinct_trigrams([1,2,3,1,2,3]))
    assert len(grams)==3


def test_source_features_use_previous_position_distribution(monkeypatch):
    import torch
    from types import SimpleNamespace
    from code_watermarking.phase3 import evidence

    class Tokenizer:
        def __call__(self,text,add_special_tokens=False):
            return {'input_ids':[1,2,3,4]}
        def decode(self,ids,**kwargs):
            return 'example source'

    class Model:
        def __call__(self,**kwargs):
            logits=torch.zeros((1,4,5))
            logits[0,1,3]=3.
            logits[0,2,4]=3.
            return SimpleNamespace(logits=logits)

    monkeypatch.setattr(evidence,'green_tokens',lambda context,vocab_size,**kwargs:{3})
    result=evidence.source_features('example source',Tokenizer(),Model(),'cpu',
                                    mode='green_red',key=b'key')
    assert result['status']=='ok'
    assert [row['position'] for row in result['features']]==[2,3]
    assert result['features'][0]['green_probability_mass']>result['features'][1]['green_probability_mass']
