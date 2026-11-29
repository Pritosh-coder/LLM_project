import math
import random
import statistics

import pytest
from sklearn.metrics import roc_auc_score

from code_watermarking.detection.detector import detect
from code_watermarking.detection.ewd import detect_ewd, spike_entropy_weight
from code_watermarking.evaluation.statistics import (
    auroc_bootstrap,
    exact_mcnemar,
    null_diagnostics,
    paired_bootstrap,
    wilson_interval,
)
from code_watermarking.evaluation.watermark_metrics import (
    calibrate_threshold,
    evaluate_detection,
)
from code_watermarking.watermark.green_red import green_tokens

V, KEY = 500, b"k"


def _sample(rng, n, delta):
    ids = [rng.randrange(V)]
    p_green = math.exp(delta) / (math.exp(delta) + 1)
    for _ in range(n - 1):
        green = green_tokens((ids[-1],), V, key=KEY, fraction=0.5)
        pool = sorted(green) if rng.random() < p_green else sorted(set(range(V)) - green)
        ids.append(rng.choice(pool))
    return ids


def _ewd(ids, entropies, **kw):
    return detect_ewd(
        ids, entropies, context_width=1, green_fraction=0.5, key=KEY, vocab_size=V, **kw
    )


# --- EWD -------------------------------------------------------------------

def test_ewd_with_equal_weights_equals_green_red():
    ids = _sample(random.Random(1), 120, 2.0)
    plain = detect("", {"context_width": 1, "green_fraction": 0.5},
                   tokenize=lambda _: ids, key=KEY, vocab_size=V)
    weighted = _ewd(ids, [None] + [1.0] * (len(ids) - 1))
    assert weighted["scored_tokens"] == plain["scored_tokens"]
    assert weighted["z_score"] == pytest.approx(plain["z_score"])


def test_ewd_null_is_standard_normal():
    rng = random.Random(0)
    zs = []
    for _ in range(400):
        ids = [rng.randrange(V) for _ in range(150)]
        ent = [None] + [rng.expovariate(1.0) for _ in range(149)]
        zs.append(_ewd(ids, ent)["z_score"])
    assert abs(statistics.mean(zs)) < 0.12
    assert 0.88 < statistics.pstdev(zs) < 1.12


def test_ewd_increases_with_bias_strength():
    rng = random.Random(2)
    means = []
    for delta in (0.0, 1.0, 2.0, 3.0):
        zs = [_ewd(ids, [None] + [1.0] * 79)["z_score"]
              for ids in (_sample(rng, 80, delta) for _ in range(25))]
        means.append(statistics.mean(zs))
    assert means == sorted(means)


def test_ewd_downweights_low_entropy_tokens():
    # All-red tokens at zero entropy must not lower the score of a green span.
    rng = random.Random(3)
    ids = _sample(rng, 60, 10.0)  # essentially all green
    high = _ewd(ids, [None] + [1.0] * 59, min_scored_tokens=1)["z_score"]
    assert high > 6
    zero_weight = _ewd(ids, [None] + [0.0] * 59, min_scored_tokens=1)
    assert zero_weight["z_score"] is None


def test_ewd_rejects_misaligned_trace():
    with pytest.raises(ValueError):
        _ewd([1, 2, 3], [None, 1.0])


def test_spike_entropy_bounds():
    assert spike_entropy_weight([1.0], 2.0) == pytest.approx(1 / 3)
    assert spike_entropy_weight([0.25] * 4, 0.0) == pytest.approx(1.0)


# --- detection metrics -----------------------------------------------------

def test_perfect_and_random_separation():
    perfect = evaluate_detection([1, 1, 0, 0], [9.0, 8.0, 0.1, -1.0], threshold=1.0)
    assert perfect["auroc"] == 1.0
    assert perfect["tpr_at_threshold"] == 1.0 and perfect["fpr_at_threshold"] == 0.0
    same = evaluate_detection([1, 0] * 50, [0.0] * 100)
    assert same["auroc"] == 0.5


def test_auroc_matches_sklearn_and_ranks_abstentions_lowest():
    rng = random.Random(4)
    labels = [1] * 300 + [0] * 300
    scores = [rng.gauss(1, 1) for _ in range(300)] + [rng.gauss(0, 1) for _ in range(300)]
    assert evaluate_detection(labels, scores)["auroc"] == pytest.approx(
        roc_auc_score(labels, scores)
    )
    with_none = evaluate_detection([1, 1, 0, 0], [3.0, None, 1.0, None])
    assert with_none["coverage_positive"] == 0.5
    assert with_none["auroc_scorable_only"] == 1.0


def test_calibrated_threshold_controls_fpr_on_fresh_negatives():
    rng = random.Random(5)
    val = [rng.gauss(0, 1) for _ in range(5000)]
    cut = calibrate_threshold(val, 0.01)
    assert cut["achieved_fpr"] <= 0.01 and cut["stable"]
    test = [rng.gauss(0, 1) for _ in range(20000)]
    assert sum(z > cut["threshold"] for z in test) / len(test) < 0.015
    assert cut["threshold"] == pytest.approx(2.326, abs=0.1)


def test_small_calibration_set_is_flagged_unstable():
    cut = calibrate_threshold([0.1 * i for i in range(36)], 0.05)
    assert not cut["stable"]
    assert cut["min_negatives_recommended"] == 20


# --- statistics ------------------------------------------------------------

def test_mcnemar_matches_reported_pilot_values():
    # HumanEval/53-92 OpenCoder: 5 only-control, 2 only-CodeTracer -> p = 0.453
    a = [True] * 5 + [False] * 2 + [True] * 20 + [False] * 13
    b = [False] * 5 + [True] * 2 + [True] * 20 + [False] * 13
    assert exact_mcnemar(a, b)["p_value"] == pytest.approx(0.453, abs=1e-3)
    # Qwen Green-Red: 8 vs 2 -> p = 0.109
    a = [True] * 8 + [False] * 2
    b = [False] * 8 + [True] * 2
    assert exact_mcnemar(a, b)["p_value"] == pytest.approx(0.109, abs=1e-3)


def test_wilson_interval_known_values():
    low, high = wilson_interval(0, 10)
    assert low == 0.0 and high == pytest.approx(0.2775, abs=1e-4)
    low, high = wilson_interval(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-3) and high == pytest.approx(0.7634, abs=1e-3)


def test_paired_bootstrap_covers_true_mean():
    rng = random.Random(6)
    hits = 0
    for trial in range(200):
        diffs = [rng.gauss(0.5, 1) for _ in range(40)]
        low, high = paired_bootstrap(diffs, samples=1000, seed=trial)["ci95"]
        hits += low <= 0.5 <= high
    assert 0.88 <= hits / 200 <= 0.99


def test_auroc_bootstrap_interval_contains_point():
    rng = random.Random(7)
    pos = [rng.gauss(1, 1) for _ in range(50)]
    neg = [rng.gauss(0, 1) for _ in range(50)]
    out = auroc_bootstrap(pos, neg, samples=300)
    assert out["ci95"][0] <= out["auroc"] <= out["ci95"][1]


def test_null_diagnostics_flags_shifted_null():
    rng = random.Random(8)
    assert null_diagnostics([rng.gauss(0, 1) for _ in range(500)])["looks_standard_normal"]
    assert not null_diagnostics([rng.gauss(2.5, 1.5) for _ in range(36)])["looks_standard_normal"]
