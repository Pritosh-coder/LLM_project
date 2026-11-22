"""Functional correctness entry point."""

from typing import NoReturn

from code_watermarking.utils.code_execution import execute_code


def evaluate_correctness(source: str, tests: str, *, language: str) -> NoReturn:
    """Delegate evaluation to the isolated code execution boundary."""
    execute_code(source, tests, language=language)
