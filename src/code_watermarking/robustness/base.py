"""Common contract for every robustness transformation.

A transformation is a function ``(code: str, config: dict) -> str`` that:

* returns the transformed source text, never None;
* raises ``TransformationError`` when it cannot transform the input (for
  example the input does not parse, or the formatter rejects it);
* is deterministic for a fixed ``config["seed"]``;
* does not execute the input code.

The caller records failures as ``TransformedSample(status="failed")`` so that
failure counts appear in the results instead of disappearing.
"""

from __future__ import annotations

from typing import Callable

Transformation = Callable[[str, dict], str]


class TransformationError(Exception):
    """Raised when a transformation cannot be applied to a sample."""


def identity(code: str, config: dict) -> str:
    """Return the code unchanged; the 'before' column of every paired comparison."""
    return code


def get_transformations() -> dict[str, Transformation]:
    """Map config names (``configs/robustness.yaml``) to transformation functions."""
    from code_watermarking.robustness.comment_removal import strip_comments_and_docstrings
    from code_watermarking.robustness.formatting import format_code
    from code_watermarking.robustness.llm_refactoring import refactor
    from code_watermarking.robustness.variable_renaming import rename_identifiers

    return {
        "identity": identity,
        "black": lambda code, config: format_code(code, tool="black"),
        "ruff": lambda code, config: format_code(code, tool="ruff"),
        "comment_removal": lambda code, config: strip_comments_and_docstrings(code),
        "variable_renaming": lambda code, config: rename_identifiers(
            code, seed=config.get("seed", 0)
        ),
        "llm_refactoring": refactor,
    }
