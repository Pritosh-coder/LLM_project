import pytest
from code_watermarking.phase3.calibration import fit_threshold,validate_threshold


def test_two_independent_300_prompt_cohorts():
    fitted=fit_threshold([float(x) for x in range(300)])
    assert fitted['n_prompts']==300
    assert fitted['calibration_fpr']<=.01
    verified=validate_threshold([0.]*300,[400.]*300,fitted['threshold'])
    assert verified['empirical_fpr']==0 and verified['empirical_tpr']==1
    assert verified['fpr_ci95'][1]>0
    with pytest.raises(ValueError):fit_threshold([0.]*30)
