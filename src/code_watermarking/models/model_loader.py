"""Load a pinned causal language model and tokenizer on an explicit device."""

import re


def load_model(model_id: str, *, revision: str, dtype: str = "auto", device: str = "cpu"):
    """Load pinned artifacts with remote code disabled and SafeTensors required."""
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("Model revision must be a full Hugging Face commit SHA")
    if dtype not in {"auto", "float32", "float16", "bfloat16"}:
        raise ValueError("Unsupported model dtype")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=False,
        use_safetensors=True,
        torch_dtype=dtype if dtype == "auto" else getattr(torch, dtype),
    )
    return model.to(device).eval(), tokenizer
