"""Load a pinned causal language model and tokenizer on an explicit device."""

import re

_OPENCODER_TOKENIZER = (
    "infly/OpenCoder-1.5B-Instruct",
    "6d857a7e2ea67aa49af9deb80bad1eb460246b9d",
)


def load_model(model_id: str, *, revision: str, dtype: str = "auto", device: str = "cpu"):
    """Load pinned artifacts with SafeTensors weights and a pinned tokenizer exception."""
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("Model revision must be a full Hugging Face commit SHA")
    if dtype not in {"auto", "float32", "float16", "bfloat16"}:
        raise ValueError("Unsupported model dtype")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # This inspected revision declares INFLMTokenizer rather than a built-in tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, revision=revision, trust_remote_code=(model_id, revision) == _OPENCODER_TOKENIZER
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=False,
        use_safetensors=True,
        torch_dtype=dtype if dtype == "auto" else getattr(torch, dtype),
    )
    return model.to(device).eval(), tokenizer
