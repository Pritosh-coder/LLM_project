"""Apply pinned Black or Ruff formatting to source text.

TODO (robustness owner):
1. ``tool == "black"``: call ``black.format_str(code, mode=black.Mode())``.
   Catch ``black.InvalidInput`` and re-raise as ``TransformationError``.
2. ``tool == "ruff"``: run ``ruff format -`` with ``subprocess.run(input=code,
   capture_output=True, text=True, check=False)``; a non-zero return code is a
   ``TransformationError`` carrying ``stderr``.
3. Any other tool name -> ``ValueError``.
4. Record the formatter version (``black.__version__`` / ``ruff --version``) in
   the run manifest; formatter output changes between releases.

Test idea: ``format_code("x=1", tool="black") == "x = 1\\n"`` and formatting is
idempotent (formatting twice equals formatting once).
"""

from code_watermarking.robustness.base import TransformationError  # noqa: F401


def format_code(code: str, *, tool: str) -> str:
    """Return ``code`` formatted by ``tool`` ("black" or "ruff")."""
    raise NotImplementedError("formatting is planned")
