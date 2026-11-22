"""Entropy-gated logit bias for code generation."""

from collections.abc import Sequence
from math import exp, isfinite
from typing import TypedDict

from code_watermarking.models.model_loader import load_model

from code_watermarking.watermark.entropy import shannon_entropy
from code_watermarking.watermark.green_red import green_tokens
from code_watermarking.watermark.stopping import HumanEvalStoppingCriteria, trim_humaneval_tail


def logit_entropy(logits: Sequence[float]) -> float:
    """Compute entropy in nats from finite logits and optional masked logits."""
    if not logits or any(not isfinite(score) and score != -float("inf") for score in logits):
        raise ValueError("Expected finite logits or negative-infinity masks")
    peak = max(logits)
    if peak == -float("inf"):
        raise ValueError("At least one token must have a finite logit")
    weights = [exp(score - peak) for score in logits]
    total = sum(weights)
    return shannon_entropy([weight / total for weight in weights])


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
        if logit_entropy(logits) <= entropy_threshold:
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
        record_entropy: bool = False,
    ) -> None:
        if prompt_width < 0 or context_width < 1:
            raise ValueError("Expected nonnegative prompt_width and positive context_width")
        if not isfinite(logit_bias) or logit_bias < 0:
            raise ValueError("logit_bias must be finite and nonnegative")
        if entropy_threshold is not None and (
            not isfinite(entropy_threshold) or entropy_threshold < 0
        ):
            raise ValueError("entropy_threshold must be finite and nonnegative")
        self.prompt_width = prompt_width
        self.context_width = context_width
        self.key = key
        self.fraction = fraction
        self.logit_bias = logit_bias
        self.entropy_threshold = entropy_threshold
        self.entropies: list[float | None] | None = [] if record_entropy else None
        self.vocab_size: int | None = None

    def __call__(self, input_ids, scores):
        """Return scores with positive bias on eligible green IDs."""
        self.vocab_size = scores.shape[1]
        warmup = input_ids.shape[1] < self.prompt_width + self.context_width
        if self.entropies is not None:
            if scores.shape[0] != 1:
                raise ValueError("Entropy trace capture requires one sequence")
            self.entropies.append(None if warmup else logit_entropy(scores[0].tolist()))

        if warmup or not self.logit_bias:
            return scores

        contexts = input_ids[:, -self.context_width :].tolist()
        if self.entropy_threshold is None:
            eligible_rows = range(len(contexts))
        else:
            values = self.entropies[-1:] if self.entropies is not None else (
                logit_entropy(logits) for logits in scores.tolist()
            )
            eligible_rows = [
                row for row, value in enumerate(values)
                if value is not None and value > self.entropy_threshold
            ]

        output = scores.clone()
        for row in eligible_rows:
            selected = green_tokens(
                tuple(contexts[row]), scores.shape[1], key=self.key, fraction=self.fraction
            )
            output[row, list(selected)] += self.logit_bias
        return output


class GenerationResult(TypedDict):
    code: str
    token_ids: list[int]
    entropies: list[float | None]
    vocab_size: int
    method: str
    model_id: str
    model_revision: str
    seed: int
    context_width: int
    green_fraction: float
    entropy_threshold: float | None


def generate(
    prompt: str,
    config: dict,
    *,
    model_config: dict,
    watermark_config: dict,
    method: str,
    key: bytes = b"",
    device: str = "cpu",
    stop_at_humaneval_boundary: bool = False,
) -> GenerationResult:
    """Generate one completion and record its token-aligned pre-bias trace."""
    if not prompt.strip():
        raise ValueError("prompt must be nonempty")
    if method not in {"unwatermarked", "green_red", "sweet"}:
        raise ValueError("Expected unwatermarked, green_red, or sweet")
    if method != "unwatermarked" and not key:
        raise ValueError("A nonempty watermark key is required")
    threshold = watermark_config.get("entropy_threshold") if method == "sweet" else None
    if method == "sweet" and threshold is None:
        raise ValueError("Set entropy_threshold for SWEET generation")
    bias = watermark_config["logit_bias"] if method != "unwatermarked" else 0.0
    if method != "unwatermarked" and bias <= 0:
        raise ValueError("Watermarked generation requires a positive logit_bias")
    temperature = config["temperature"]
    if not isfinite(temperature) or temperature <= 0:
        raise ValueError("Sampling temperature must be finite and positive")

    from transformers import LogitsProcessorList, set_seed

    model_id = model_config["model_id"]
    revision = model_config["revision"]
    model, tokenizer = load_model(
        model_id, revision=revision, dtype=model_config.get("dtype", "auto"), device=device
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_width = inputs["input_ids"].shape[1]
    processor = EntropyGatedLogitsProcessor(
        prompt_width=prompt_width,
        context_width=watermark_config["context_width"],
        key=key,
        fraction=watermark_config["green_fraction"],
        logit_bias=bias,
        entropy_threshold=threshold,
        record_entropy=True,
    )
    def decode(tokens: list[int]) -> str:
        return tokenizer.decode(
            tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )

    stopping = {}
    if stop_at_humaneval_boundary:
        from transformers import StoppingCriteriaList

        stopping["stopping_criteria"] = StoppingCriteriaList(
            [HumanEvalStoppingCriteria(prompt_width, decode)]
        )
    set_seed(config["seed"])
    sequences = model.generate(
        **inputs,
        logits_processor=LogitsProcessorList([processor]),
        max_new_tokens=config["max_new_tokens"],
        do_sample=True,
        temperature=temperature,
        top_k=0,
        top_p=1.0,
        num_beams=1,
        num_return_sequences=1,
        pad_token_id=tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        return_dict_in_generate=False,
        **stopping,
    )
    tokens = sequences[0, prompt_width:].tolist()
    entropies = processor.entropies
    if entropies is None or len(entropies) != len(tokens) or processor.vocab_size is None:
        raise RuntimeError("Generation returned tokens without a matching entropy trace")
    if tokens and tokens[-1] == tokenizer.eos_token_id:
        tokens.pop()
        entropies.pop()
    if stop_at_humaneval_boundary:
        tokens = trim_humaneval_tail(tokens, decode)
        entropies = entropies[:len(tokens)]
    return {
        "code": decode(tokens),
        "token_ids": tokens,
        "entropies": entropies,
        "vocab_size": processor.vocab_size,
        "method": method,
        "model_id": model_id,
        "model_revision": revision,
        "seed": config["seed"],
        "context_width": processor.context_width,
        "green_fraction": processor.fraction,
        "entropy_threshold": threshold,
    }
