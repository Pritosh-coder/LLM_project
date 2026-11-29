import pytest
from code_watermarking.phase3.cohorts import prompt_digest,verify_independent


def test_cross_cohort_prompt_overlap_rejected():
    row={'text':'Add x and y','entry':'f'}
    digest=prompt_digest(row)
    cal=([row],{('a','r','1')},{digest})
    val=([row],{('b','r','2')},{digest})
    with pytest.raises(ValueError):verify_independent(cal,val)
