import pytest
from code_watermarking.evaluation.sensitivity import auc, calibrate_clustered, rescore


def test_rescore_separates_coverage_from_continuous_evidence():
    features=[{'switch_probability':.8,'green':True,'entropy':.06} for _ in range(7)]
    score=rescore(features,switch_threshold=.5,min_positions=10,entropy_threshold=.05)
    assert score['scored_tokens']==7 and score['z_score'] is None
    assert score['continuous_z']>0
    assert rescore(features,switch_threshold=.5,min_positions=5,entropy_threshold=.1)['scored_tokens']==0


def test_calibration_rejects_duplicate_prompt_controls():
    with pytest.raises(ValueError):
        calibrate_clustered([{'task_id':1,'z_score':1},{'task_id':1,'z_score':2}])
    assert auc([None,0],[None,2],overall=True)==.625
