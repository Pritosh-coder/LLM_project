"""Score Green-Red and entropy-gated code completions."""

from collections.abc import Callable, Sequence
from math import isfinite
from typing import TypedDict

from code_watermarking.detection.z_score import z_score
from code_watermarking.watermark.green_red import green_tokens


class DetectionScore(TypedDict):
    green_count: int
    scored_tokens: int
    z_score: float | None


def detect(
    code: str,
    config: dict,
    *,
    tokenize: Callable[[str], Sequence[int]],
    key: bytes,
    vocab_size: int,
    entropies: Sequence[float | None] | None = None,
    min_scored_tokens: int = 20,
) -> DetectionScore:
    """Score completion text using a pinned tokenizer without special tokens.

    Use the generator's logit vocabulary size and key. Plain Green-Red
    needs no model or original prompt. When entropy gating is configured,
    supply pre-bias entropies in nats for the input being scored. Entropies
    must be aligned to token positions, with None allowed during warm-up.
    Refactored text requires its own trace, even if its token count is unchanged.
    """
    width = config["context_width"]
    fraction = config["green_fraction"]
    threshold = config.get("entropy_threshold")
    if type(width) is not int or width < 1:
        raise ValueError("context_width must be a positive integer")
    if type(min_scored_tokens) is not int or min_scored_tokens < 1:
        raise ValueError("min_scored_tokens must be a positive integer")
    if type(vocab_size) is not int or not 2 <= vocab_size < 2**64:
        raise ValueError("vocab_size must be an integer in [2, 2**64)")
    if not isinstance(key, bytes) or not key:
        raise ValueError("key must be nonempty bytes")
    if not 0 < fraction < 1 or not 0 < int(fraction * vocab_size) < vocab_size:
        raise ValueError("green_fraction must leave at least one token in each list")

    ids = list(tokenize(code))
    if any(type(token) is not int or not 0 <= token < vocab_size for token in ids):
        raise ValueError("Tokenizer returned IDs outside the configured vocabulary")
    if threshold is not None:
        if not isfinite(threshold) or threshold < 0:
            raise ValueError("entropy_threshold must be finite and nonnegative")
        if entropies is None or len(entropies) != len(ids):
            raise ValueError("SWEET detection requires a token-aligned entropy trace")

    candidates: dict[tuple[int, ...], set[int]] = {}
    for index in range(width, len(ids)):
        if threshold is not None and entropies is not None:
            entropy = entropies[index]
            if entropy is None or not isfinite(entropy) or entropy < 0:
                raise ValueError(f"Invalid entropy at token position {index}")
            if entropy <= threshold:
                continue
        context = tuple(ids[index - width : index])
        candidates.setdefault(context, set()).add(ids[index])

    scored = sum(len(tokens) for tokens in candidates.values())
    green = sum(
        len(tokens & green_tokens(context, vocab_size, key=key, fraction=fraction))
        for context, tokens in candidates.items()
    )
    probability = int(fraction * vocab_size) / vocab_size
    return {
        "green_count": green,
        "scored_tokens": scored,
        "z_score": z_score(green, scored, probability) if scored >= min_scored_tokens else None,
    }
