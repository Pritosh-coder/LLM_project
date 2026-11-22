import pytest

from code_watermarking.detection.auroc import auroc
from code_watermarking.detection.z_score import z_score


def test_binomial_score():
    assert z_score(6, 8, 0.5) == pytest.approx(2**0.5)


def test_empty_span():
    with pytest.raises(ValueError):
        z_score(0, 0, 0.5)


def test_auroc_with_tied_scores():
    assert auroc([0, 1], [0.5, 0.5]) == 0.5
