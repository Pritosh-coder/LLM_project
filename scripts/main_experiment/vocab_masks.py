"""Token-type masks over the vocabulary for attack-aware watermark placement.

Each token ID is classified from its decoded text:
  whitespace   - only whitespace (Ruff reflows it)
  syntax       - Python keywords, operators and delimiters (STONE's "syntax tokens")
  identifier   - identifier-like pieces that are not keywords or builtins
                 (variable renaming rewrites these)
  other        - literals, builtins, mixed pieces

Masks (True = eligible for watermarking and scoring):
  nonsyntax  - STONE-style: not whitespace, not syntax
  invariant  - attack-invariant: not whitespace, not identifier

AI-assisted contribution; cite as such.
"""

from __future__ import annotations

import builtins
import keyword
import re
from pathlib import Path

import numpy as np

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_KEYWORDS = set(keyword.kwlist) | set(keyword.softkwlist)
_BUILTINS = set(dir(builtins))
_PUNCT = set("()[]{}:;,.=+-*/%<>!&|^~@")


def classify(piece: str) -> str:
    text = piece.strip()
    if not text:
        return "whitespace"
    if text in _KEYWORDS or all(ch in _PUNCT for ch in text):
        return "syntax"
    if _IDENT.fullmatch(text) and text not in _BUILTINS:
        return "identifier"
    return "other"


def build_masks(tokenizer, vocab_size: int, cache: Path | None = None) -> dict[str, np.ndarray]:
    if cache is not None and cache.exists():
        data = np.load(cache)
        return {name: data[name] for name in data.files}
    kinds = np.empty(vocab_size, dtype="<U10")
    for token_id in range(vocab_size):
        try:
            piece = tokenizer.decode([token_id], skip_special_tokens=False,
                                     clean_up_tokenization_spaces=False)
        except Exception:
            piece = ""
        kinds[token_id] = classify(piece) if token_id < len(tokenizer) else "whitespace"
    masks = {
        "nonsyntax": (kinds != "whitespace") & (kinds != "syntax"),
        "invariant": (kinds != "whitespace") & (kinds != "identifier"),
        "all": np.ones(vocab_size, dtype=bool),
    }
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **masks)
    return masks
