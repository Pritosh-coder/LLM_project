"""Entropy-gated logit bias for code generation."""

from collections.abc import Sequence
from math import exp, isfinite

from code_watermarking.watermark.entropy import shannon_entropy
from code_watermarking.watermark.green_red import green_tokens


def entropy_gated_green_tokens(
    context: tuple[int, ...],
    logits: Sequence[float],
    *,
    key: bytes,
    fraction: float,
    entropy_threshold: float | None,
) -> frozenset[int]:
    """Return IDs to boost, or an empty set when the next token is ineligible.

    Entropy is computed in nats from the unbiased scores supplied to this
    helper. Negative infinity represents a masked token. A null threshold
    disables entropy gating for the Green-Red comparison.
    """
    if entropy_threshold is not None:
        if not isfinite(entropy_threshold) or entropy_threshold < 0:
            raise ValueError("entropy_threshold must be finite and nonnegative")
        if not logits or any(not isfinite(score) and score != -float("inf") for score in logits):
            raise ValueError("Expected finite logits or negative-infinity masks")
        peak = max(logits)
        if peak == -float("inf"):
            raise ValueError("At least one token must have a finite logit")
        weights = [exp(score - peak) for score in logits]
        total = sum(weights)
        if shannon_entropy([weight / total for weight in weights]) <= entropy_threshold:
            return frozenset()
    return green_tokens(context, len(logits), key=key, fraction=fraction)


class EntropyGatedLogitsProcessor:
    """Hugging Face-compatible processor for a padded, decoder-only batch.

    Set prompt_width to the padded input width before decoding. The first
    context_width generated tokens are unmodified, so the green-list seed uses
    only the generated completion. Put this first in the custom processor list
    so the entropy reflects the incoming scores before watermark bias. This
    reference implementation transfers scores to the CPU when gating is active.
    """

    def __init__(
        self,
        *,
        prompt_width: int,
        context_width: int,
        key: bytes,
        fraction: float,
        logit_bias: float,
        entropy_threshold: float | None,
    ) -> None:
        if prompt_width < 0 or context_width < 1:
            raise ValueError("Expected nonnegative prompt_width and positive context_width")
        if not isfinite(logit_bias) or logit_bias <= 0:
            raise ValueError("logit_bias must be finite and positive")
        self.prompt_width = prompt_width
        self.context_width = context_width
        self.key = key
        self.fraction = fraction
        self.logit_bias = logit_bias
        self.entropy_threshold = entropy_threshold

    def __call__(self, input_ids, scores):
        """Return scores with positive bias on eligible green IDs."""
        if input_ids.shape[1] < self.prompt_width + self.context_width:
            return scores

        contexts = input_ids[:, -self.context_width :].tolist()
        if self.entropy_threshold is None:
            selections = [
                green_tokens(tuple(context), scores.shape[1], key=self.key, fraction=self.fraction)
                for context in contexts
            ]
        else:
            selections = [
                entropy_gated_green_tokens(
                    tuple(context),
                    logits,
                    key=self.key,
                    fraction=self.fraction,
                    entropy_threshold=self.entropy_threshold,
                )
                for context, logits in zip(contexts, scores.tolist(), strict=True)
            ]

        output = scores.clone()
        for row, selected in enumerate(selections):
            if selected:
                output[row, list(selected)] += self.logit_bias
        return output


def generate(prompt: str, config: dict) -> None:
    """TODO: Load the generation model and record the scored completion metadata."""
    raise NotImplementedError("generation is planned")
