"""Replay causal next-token entropy for a fixed completion."""

from collections.abc import Sequence

from code_watermarking.watermark.generation import logit_entropy


def recompute_entropy_trace(
    model,
    prompt_ids: Sequence[int],
    completion_ids: Sequence[int],
    *,
    context_width: int,
    device: str = "cpu",
    cached: bool = False,
) -> tuple[list[float | None], int]:
    """Teacher-force the completion and return its raw-logit entropy trace.

    The logit row immediately before each completion token predicts that token.
    Match generation by marking completion warm-up positions as None.
    """
    if not prompt_ids:
        raise ValueError("Entropy replay requires a nonempty prompt")
    if type(context_width) is not int or context_width < 1:
        raise ValueError("context_width must be a positive integer")

    import torch

    if cached:
        trace: list[float | None] = []
        with torch.inference_mode():
            inputs = torch.tensor([list(prompt_ids)], device=device)
            output = model(input_ids=inputs, use_cache=True, return_dict=True)
            for index, token in enumerate(completion_ids):
                trace.append(
                    None if index < context_width else logit_entropy(output.logits[0, -1].tolist())
                )
                if index + 1 < len(completion_ids):
                    if output.past_key_values is None:
                        raise ValueError("Model did not return a KV cache")
                    output = model(
                        input_ids=torch.tensor([[token]], device=device),
                        past_key_values=output.past_key_values,
                        use_cache=True,
                        return_dict=True,
                    )
            return trace, output.logits.shape[-1]

    ids = list(prompt_ids) + list(completion_ids)
    with torch.inference_mode():
        # The last completion token is a target, so it need not be forwarded.
        inputs = torch.tensor([ids[:-1] if completion_ids else ids], device=device)
        logits = model(input_ids=inputs, use_cache=False, return_dict=True).logits
        vocab_size = logits.shape[-1]
        warmup = min(context_width, len(completion_ids))
        trace = [None] * warmup
        first = len(prompt_ids) + warmup - 1
        last = len(ids) - 1
        for position in range(first, last):
            trace.append(logit_entropy(logits[0, position].tolist()))
    return trace, vocab_size
