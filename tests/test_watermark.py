from math import log

import pytest

from code_watermarking.watermark.entropy import shannon_entropy
from code_watermarking.watermark.generation import entropy_gated_green_tokens
from code_watermarking.watermark.green_red import green_tokens


def test_uniform_entropy():
    assert shannon_entropy([0.5, 0.5]) == pytest.approx(log(2))


def test_reject_unnormalized_entropy():
    with pytest.raises(ValueError):
        shannon_entropy([0.5, 0.3])


def test_green_list_is_repeatable_and_has_fixed_size():
    first = green_tokens((1, 2), 41, key=b"test", fraction=0.5)
    assert len(first) == 20
    assert first <= set(range(41))
    assert first == green_tokens((1, 2), 41, key=b"test", fraction=0.5)


def test_green_list_depends_on_key_and_ordered_context():
    first = green_tokens((1, 2), 64, key=b"test", fraction=0.5)
    assert first != green_tokens((2, 1), 64, key=b"test", fraction=0.5)
    assert first != green_tokens((1, 2), 64, key=b"other", fraction=0.5)


@pytest.mark.parametrize(
    ("context", "size", "key", "fraction"),
    [
        ((), 8, b"test", 0.5),
        ((8,), 8, b"test", 0.5),
        ((1,), 8, b"", 0.5),
        ((1,), 1, b"test", 0.5),
        ((1,), 8, b"test", 0.01),
        ((1,), 8, b"test", float("nan")),
    ],
)
def test_green_list_rejects_invalid_parameters(context, size, key, fraction):
    with pytest.raises(ValueError):
        green_tokens(context, size, key=key, fraction=fraction)


def test_entropy_gate_selects_green_ids_at_uniform_logits():
    settings = dict(key=b"test", fraction=0.5, entropy_threshold=1.0)
    selected = entropy_gated_green_tokens((1,), [1000.0] * 4, **settings)
    assert selected == green_tokens((1,), 4, key=b"test", fraction=0.5)


def test_entropy_gate_skips_low_entropy_and_masked_positions():
    settings = dict(key=b"test", fraction=0.5, entropy_threshold=0.1)
    assert not entropy_gated_green_tokens((1,), [1000.0, 0.0, 0.0, 0.0], **settings)
    assert not entropy_gated_green_tokens((1,), [0.0, -float("inf")], **settings)


def test_null_threshold_keeps_green_red_enabled():
    selected = entropy_gated_green_tokens(
        (1,), [1000.0, 0.0, 0.0, 0.0], key=b"test", fraction=0.5, entropy_threshold=None
    )
    assert selected == green_tokens((1,), 4, key=b"test", fraction=0.5)


def test_entropy_gate_rejects_all_masked_logits():
    with pytest.raises(ValueError, match="finite logit"):
        entropy_gated_green_tokens(
            (1,), [-float("inf")] * 4, key=b"test", fraction=0.5, entropy_threshold=0.5
        )
