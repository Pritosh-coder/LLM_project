from code_watermarking.final_run.analysis import clustered_ci,paired_comparison
from code_watermarking.final_run.calibration import threshold_from_controls
from code_watermarking.final_run.data import assert_disjoint
import pytest


def test_provisional_threshold_is_labeled():
    provisional=threshold_from_controls([float(i) for i in range(100)],.01)
    assert not provisional['verified_control_count']
    verified=threshold_from_controls([float(i) for i in range(300)],.01)
    assert verified['verified_control_count']


def test_prompt_cluster_bootstrap_resamples_all_seeds_together():
    rows=[{'task_id':task,'value':float(task)} for task in range(5) for _ in range(2)]
    ci=clustered_ci(rows,lambda sample:sum(x['value'] for x in sample)/len(sample),replicates=100)
    assert ci[0]<=2<=ci[1]


def test_keyed_green_set_is_reproducible_for_generator_and_detector_context():
    from code_watermarking.watermark.green_red import green_tokens
    from code_watermarking.overnight.generate import KEY
    context=(11,22)
    generated=green_tokens(context,100,key=KEY,fraction=.5)
    detected=green_tokens(tuple(context),100,key=KEY,fraction=.5)
    assert generated==detected and len(generated)==50


def test_near_duplicate_split_is_rejected():
    first={'task_id':1,'text':'Implement a function that adds three positive integer values.',
           'entry':'f'}
    second={'task_id':2,'text':'Implement a function that adds three positive integer values!',
            'entry':'g'}
    with pytest.raises(ValueError):assert_disjoint({'train':[first],'selection':[second]})
