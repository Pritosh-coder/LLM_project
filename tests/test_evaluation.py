import pytest

from code_watermarking.evaluation.functional_correctness import evaluate_correctness
from code_watermarking.evaluation.robustness_metrics import compare_scores
from code_watermarking.evaluation.syntax_validation import is_valid_python


def test_syntax():
    assert is_valid_python("x = 1")
    assert not is_valid_python("x =")


def test_generated_execution_fails_closed():
    with pytest.raises(NotImplementedError, match="execution is disabled"):
        evaluate_correctness("raise SystemExit", "", language="python")


def test_robustness_keeps_no_scores_distinct_from_failed_transforms():
    result = compare_scores(
        [2.0, None, 3.0, 4.0], [1.0, 2.0, None, None],
        transformation_failed=[False, False, True, False],
    )
    assert result["n"] == 4
    assert result["n_failed"] == 1
    assert result["n_before_scorable"] == 3
    assert result["n_after_scorable"] == 2
    assert result["n_paired"] == 1
    assert result["mean_paired_drop"] == 1.0
    assert result["bootstrap_95_ci"] == (1.0, 1.0)


def test_robustness_bootstrap_is_seeded_and_paired():
    before = [4.0, 1.0, 8.0]
    after = [2.0, 2.0, 4.0]
    first = compare_scores(before, after, seed=5)
    assert first == compare_scores(before, after, seed=5)
    assert first["mean_paired_drop"] == pytest.approx(5 / 3)
    low, high = first["bootstrap_95_ci"]
    assert low <= first["mean_paired_drop"] <= high


def test_robustness_returns_no_metrics_for_no_paired_scores():
    result = compare_scores([None], [1.0])
    assert result["n_failed"] is None
    assert result["n_paired"] == 0
    assert result["mean_paired_drop"] is None


def test_robustness_rejects_misaligned_scores():
    with pytest.raises(ValueError, match="same length"):
        compare_scores([0.5], [])
