import pytest

from code_watermarking.detection.auroc import auroc
from code_watermarking.detection.detector import detect
from code_watermarking.watermark.green_red import green_tokens
from code_watermarking.detection.z_score import z_score


def test_binomial_score():
    assert z_score(6, 8, 0.5) == pytest.approx(2**0.5)


def test_empty_span():
    with pytest.raises(ValueError):
        z_score(0, 0, 0.5)


def test_auroc_with_tied_scores():
    assert auroc([0, 1], [0.5, 0.5]) == 0.5


def test_green_red_deduplicates_and_uses_effective_green_fraction():
    key = b"test"
    green_id = min(green_tokens((0,), 7, key=key, fraction=0.5) - {0})
    result = detect(
        "completion",
        {"context_width": 1, "green_fraction": 0.5},
        tokenize=lambda _: [0, green_id, 0, green_id],
        key=key,
        vocab_size=7,
        min_scored_tokens=1,
    )
    other_is_green = 0 in green_tokens((green_id,), 7, key=key, fraction=0.5)
    assert result["scored_tokens"] == 2
    assert result["green_count"] == 1 + other_is_green
    assert result["z_score"] == pytest.approx(z_score(1 + other_is_green, 2, 3 / 7))


def test_sweet_filters_entropy_and_withholds_a_short_span_score():
    result = detect(
        "completion",
        {"context_width": 1, "green_fraction": 0.5, "entropy_threshold": 0.5},
        tokenize=lambda _: [1, 2, 3, 4],
        key=b"test",
        vocab_size=8,
        entropies=[None, 0.5, 0.25, 1.0],
    )
    assert result["scored_tokens"] == 1
    assert result["z_score"] is None


@pytest.mark.parametrize("entropies", [None, [None], [None, float("nan")]])
def test_sweet_rejects_invalid_entropy_traces(entropies):
    with pytest.raises(ValueError, match="entropy"):
        detect(
            "completion",
            {"context_width": 1, "green_fraction": 0.5, "entropy_threshold": 0.5},
            tokenize=lambda _: [1, 2],
            key=b"test",
            vocab_size=8,
            entropies=entropies,
        )
