"""Implement token-aware comment removal and AST-aware docstring removal.

TODO (robustness owner):
1. Comments: iterate ``tokenize.generate_tokens(io.StringIO(code).readline)``
   and delete every ``COMMENT`` token span. Do not use regex: ``#`` inside a
   string literal is not a comment. Drop lines that become empty.
2. Docstrings: ``ast.parse`` the result; for the module and each
   ``FunctionDef`` / ``AsyncFunctionDef`` / ``ClassDef``, the first statement is
   a docstring if it is ``ast.Expr`` wrapping a ``str`` ``ast.Constant``.
   Remove its source span (``lineno`` .. ``end_lineno``). If it was the only
   statement in the body, replace it with ``pass`` so the code still parses.
3. Edit the original text by position rather than calling ``ast.unparse``:
   unparse also reformats the code, which would mix two transformations.
4. Raise ``TransformationError`` if the input does not parse, and check the
   output with ``is_valid_python`` before returning.

Test ideas: ``s = "# not a comment"`` is unchanged; a function whose body is
only a docstring becomes ``pass``.
"""

from code_watermarking.robustness.base import TransformationError  # noqa: F401


def strip_comments_and_docstrings(code: str) -> str:
    """Return ``code`` without ``#`` comments and docstrings."""
    raise NotImplementedError("comment_removal is planned")
