"""Deterministic keyed green-list selection for code watermarking."""

import hmac
from random import Random
from struct import pack


def green_tokens(
    context: tuple[int, ...], vocab_size: int, *, key: bytes, fraction: float
) -> frozenset[int]:
    """Select a deterministic subset from contiguous tokenizer IDs.

    Use the same nonempty preceding context, key, vocabulary size, fraction,
    and Python runtime in generation and detection. The effective null
    probability is the green-list size divided by the vocabulary size.
    """
    if type(vocab_size) is not int or not 2 <= vocab_size < 2**64:
        raise ValueError("vocab_size must be an integer in [2, 2**64)")
    if not isinstance(key, bytes) or not key:
        raise ValueError("key must be nonempty bytes")
    if not 0 < fraction < 1:
        raise ValueError("fraction must be in (0, 1)")
    if not context or any(type(token) is not int or not 0 <= token < vocab_size for token in context):
        raise ValueError("context must contain valid token IDs")

    count = int(fraction * vocab_size)
    if not 0 < count < vocab_size:
        raise ValueError("fraction must leave at least one token in each list")

    # Fixed-width encoding preserves token boundaries and context order.
    message = b"code-watermarking/green-list/v1\0" + pack(">Q", vocab_size)
    message += b"".join(pack(">Q", token) for token in context)
    seed = int.from_bytes(hmac.digest(key, message, "sha256"), "big")
    return frozenset(Random(seed).sample(range(vocab_size), count))
