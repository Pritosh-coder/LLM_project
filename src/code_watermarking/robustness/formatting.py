"""Format source text without executing it."""

import subprocess
import sys

from code_watermarking.robustness.base import TransformationError


def format_code(code: str, *, tool: str) -> str:
    """Apply Ruff with project configuration disabled."""
    if tool == "black":
        raise NotImplementedError("Black formatting is planned")
    if tool != "ruff":
        raise ValueError(f"Unknown formatter: {tool}")

    try:
        result = subprocess.run(
            [sys.executable, "-m", "ruff", "format", "--isolated", "-"],
            input=code,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
        )
    except subprocess.TimeoutExpired as error:
        raise TransformationError("Ruff formatting timed out") from error
    if result.returncode != 0:
        raise TransformationError(f"Ruff rejected the input: {result.stderr.strip()}")
    return result.stdout


def format_function_body(completion: str) -> str:
    """Format an indented HumanEval completion while keeping its prompt fixed."""
    wrapper = "def _completion():\n"
    formatted = format_code(wrapper + completion, tool="ruff")
    return formatted.removeprefix(wrapper)
