"""Token-aware removal of Python comments and docstrings without execution."""

from __future__ import annotations

import ast
import io
import tokenize
from dataclasses import dataclass

from code_watermarking.robustness.base import TransformationError


@dataclass(frozen=True)
class _Edit:
    start: int
    end: int
    replacement: str


def _line_offsets(source: str) -> tuple[list[str], list[int]]:
    lines = source.splitlines(keepends=True)
    if not lines:
        lines = [""]
    offsets: list[int] = []
    position = 0
    for line in lines:
        offsets.append(position)
        position += len(line)
    return lines, offsets


def _character_column(line: str, byte_column: int) -> int:
    """Convert an AST UTF-8 byte column to a Python string column."""
    encoded = line.encode("utf-8")
    if byte_column < 0 or byte_column > len(encoded):
        raise TransformationError("AST column is outside the source line")
    try:
        return len(encoded[:byte_column].decode("utf-8"))
    except UnicodeDecodeError as error:
        raise TransformationError("AST column splits a UTF-8 character") from error


def _absolute_ast_position(
    lines: list[str], offsets: list[int], line_number: int, byte_column: int
) -> int:
    if line_number < 1 or line_number > len(lines):
        raise TransformationError("AST line is outside the source")
    return offsets[line_number - 1] + _character_column(lines[line_number - 1], byte_column)


def _absolute_token_position(
    lines: list[str], offsets: list[int], position: tuple[int, int]
) -> int:
    line_number, column = position
    if line_number < 1 or line_number > len(lines):
        raise TransformationError("Token line is outside the source")
    if column < 0 or column > len(lines[line_number - 1]):
        raise TransformationError("Token column is outside the source line")
    return offsets[line_number - 1] + column


def _docstring_expression(node: ast.AST) -> ast.Expr | None:
    body = getattr(node, "body", None)
    if not body or not isinstance(body[0], ast.Expr):
        return None
    value = body[0].value
    return body[0] if isinstance(value, ast.Constant) and isinstance(value.value, str) else None


def _docstring_edits(tree: ast.AST, source: str, lines: list[str], offsets: list[int]) -> list[_Edit]:
    edits: list[_Edit] = []
    scope_types = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    for node in ast.walk(tree):
        if not isinstance(node, scope_types):
            continue
        expression = _docstring_expression(node)
        if expression is None or expression.end_lineno is None or expression.end_col_offset is None:
            continue
        start = _absolute_ast_position(lines, offsets, expression.lineno, expression.col_offset)
        end = _absolute_ast_position(
            lines, offsets, expression.end_lineno, expression.end_col_offset
        )
        body = getattr(node, "body")
        replacement = "pass" if len(body) == 1 else ""

        # Removing one statement from a semicolon-separated line must also
        # remove one adjacent separator so the remaining source still parses.
        if expression.lineno == expression.end_lineno and not replacement:
            line_start = offsets[expression.lineno - 1]
            line_end = line_start + len(lines[expression.lineno - 1])
            after = source[end:line_end]
            before = source[line_start:start]
            if after.lstrip(" \t").startswith(";"):
                whitespace = len(after) - len(after.lstrip(" \t"))
                end += whitespace + 1
                while end < line_end and source[end] in " \t":
                    end += 1
            elif before.rstrip(" \t").endswith(";"):
                separator = line_start + len(before.rstrip(" \t")) - 1
                start = separator
        edits.append(_Edit(start, end, replacement))
    return edits


def _comment_edits(source: str, lines: list[str], offsets: list[int]) -> list[_Edit]:
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        return [
            _Edit(
                _absolute_token_position(lines, offsets, token.start),
                _absolute_token_position(lines, offsets, token.end),
                "",
            )
            for token in tokens
            if token.type == tokenize.COMMENT
        ]
    except (IndentationError, tokenize.TokenError) as error:
        raise TransformationError(f"Python tokenization failed: {error}") from error


def _apply_edits(source: str, edits: list[_Edit]) -> str:
    result = source
    previous_start = len(source) + 1
    for edit in sorted(edits, key=lambda item: (item.start, item.end), reverse=True):
        if edit.start < 0 or edit.end < edit.start or edit.end > len(source):
            raise TransformationError("Invalid source edit")
        if edit.end > previous_start:
            raise TransformationError("Overlapping source edits")
        result = result[: edit.start] + edit.replacement + result[edit.end :]
        previous_start = edit.start
    return result


def strip_comments_and_docstrings(code: str) -> str:
    """Return valid Python with comments and scope docstrings removed.

    String literals that are not docstrings are preserved. The transformation
    edits source spans rather than unparsing the AST, so unrelated formatting
    is retained. Input code is never executed.
    """
    try:
        tree = ast.parse(code, type_comments=True)
    except SyntaxError as error:
        raise TransformationError(f"Input is not valid Python: {error.msg}") from error

    lines, offsets = _line_offsets(code)
    edits = _docstring_edits(tree, code, lines, offsets)
    edits.extend(_comment_edits(code, lines, offsets))
    transformed = _apply_edits(code, edits)

    try:
        ast.parse(transformed, type_comments=True)
    except SyntaxError as error:
        raise TransformationError(f"Transformation produced invalid Python: {error.msg}") from error
    return transformed


def strip_comments(code: str) -> str:
    """Remove comments while preserving docstrings for the historical attack."""
    try:
        ast.parse(code, type_comments=True)
    except SyntaxError as error:
        raise TransformationError(f"Input is not valid Python: {error.msg}") from error
    lines, offsets = _line_offsets(code)
    transformed = _apply_edits(code, _comment_edits(code, lines, offsets))
    ast.parse(transformed, type_comments=True)
    return transformed
