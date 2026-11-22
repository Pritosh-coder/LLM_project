from math import log

import pytest

from code_watermarking.watermark.entropy import shannon_entropy


def test_uniform_entropy():
    assert shannon_entropy([0.5, 0.5]) == pytest.approx(log(2))


def test_reject_unnormalized_entropy():
    with pytest.raises(ValueError):
        shannon_entropy([0.5, 0.3])
