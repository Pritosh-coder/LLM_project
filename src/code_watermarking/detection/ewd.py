"""Entropy-weighted detection (EWD) for Green-Red watermarks.

Reference: Lu et al., "An Entropy-based Text Watermarking Detection Method",
ACL 2024 (arXiv:2403.13485). EWD changes only detection. Each scored token
gets a nonnegative weight that grows with the generator's entropy at that
position, so low-entropy (near-deterministic) code tokens count less instead
of being dropped by a hard SWEET gate.

With green indicators ``g_i`` and weights ``w_i``, under the null each ``g_i``
is Bernoulli(gamma) independently of ``w_i``, so

    z = (sum w_i g_i - gamma * sum w_i) / sqrt(gamma * (1 - gamma) * sum w_i**2)

is approximately standard normal. With equal weights this reduces exactly to
the Green-Red z-score. The paper derives its weights from spike entropy; pass
any monotone ``weight`` callable to reproduce a specific variant. The default
uses the raw entropy in nats.

AI-assisted contribution (mentor tooling); cite as such in the report.
"""

from collections.abc import Callable, Sequence
from math import isfinite, sqrt
from typing import TypedDict

from code_watermarking.watermark.green_red import green_tokens


class EWDScore(TypedDict):
    scored_tokens: int
    weighted_green: float
    total_weight: float
    z_score: float | None


def spike_entropy_weight(probabilities: Sequence[float], modulus: float) -> float:
    """Spike entropy S(p, m) = sum_k p_k / (1 + m p_k) from Kirchenbauer et al. (2023)."""
    if modulus < 0:
        raise ValueError("modulus must be nonnegative")
    return sum(p / (1 + modulus * p) for p in probabilities)


def detect_ewd(
    token_ids: Sequence[int],
    entropies: Sequence[float | None],
    *,
    context_width: int,
    green_fraction: float,
    key: bytes,
    vocab_size: int,
    weight: Callable[[float], float] = lambda entropy: entropy,
    min_scored_tokens: int = 20,
    deduplicate: bool = True,
) -> EWDScore:
    """Score a token sequence with entropy-weighted green counts.

    ``entropies`` must be aligned with ``token_ids`` (None during warm-up), as
    produced by ``recompute_entropy_trace``. Deduplication keeps the first
    occurrence of each (context, token) pair, matching ``detect``.
    """
    if len(entropies) != len(token_ids):
        raise ValueError("EWD requires a token-aligned entropy trace")
    if type(context_width) is not int or context_width < 1:
        raise ValueError("context_width must be a positive integer")
    count = int(green_fraction * vocab_size)
    if not 0 < count < vocab_size:
        raise ValueError("green_fraction must leave at least one token in each list")
    gamma = count / vocab_size

    seen: set[tuple[tuple[int, ...], int]] = set()
    cache: dict[tuple[int, ...], frozenset[int]] = {}
    weighted_green = total = squares = 0.0
    scored = 0
    for index in range(context_width, len(token_ids)):
        entropy = entropies[index]
        if entropy is None or not isfinite(entropy) or entropy < 0:
            raise ValueError(f"Invalid entropy at token position {index}")
        context = tuple(token_ids[index - context_width : index])
        token = token_ids[index]
        if deduplicate:
            if (context, token) in seen:
                continue
            seen.add((context, token))
        w = weight(entropy)
        if not isfinite(w) or w < 0:
            raise ValueError("weight must return a finite nonnegative value")
        if context not in cache:
            cache[context] = green_tokens(context, vocab_size, key=key, fraction=green_fraction)
        scored += 1
        total += w
        squares += w * w
        if token in cache[context]:
            weighted_green += w

    z = None
    if scored >= min_scored_tokens and squares > 0:
        z = (weighted_green - gamma * total) / sqrt(gamma * (1 - gamma) * squares)
    return {
        "scored_tokens": scored,
        "weighted_green": weighted_green,
        "total_weight": total,
        "z_score": z,
    }
