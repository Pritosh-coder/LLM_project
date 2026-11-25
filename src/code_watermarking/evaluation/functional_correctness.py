"""Functional correctness through an explicitly configured sandbox backend."""
from code_watermarking.utils.code_execution import execute_code


def evaluate_correctness(
    source: str, tests: str, *, language: str,
    execution_backend: str | None = None, image_path: str | None = None,
    trusted_source: bool = False,
) -> dict:
    """Return the isolated execution result for the candidate and trusted tests."""
    return execute_code(
        source, tests, language=language,
        execution_backend=execution_backend, image_path=image_path,
        trusted_source=trusted_source,
    )
