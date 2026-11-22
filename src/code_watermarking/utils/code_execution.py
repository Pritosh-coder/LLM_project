"""Fail-closed boundary for generated code execution."""

from typing import NoReturn


def execute_code(source: str, tests: str, *, language: str) -> NoReturn:
    """TODO: Connect to a vetted, isolated and resource-limited execution backend."""
    raise NotImplementedError("Generated code execution is disabled")
