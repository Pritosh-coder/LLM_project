"""Conservative source-preserving renaming of Python function-local variables."""

from __future__ import annotations

import ast
import random
from dataclasses import dataclass

from code_watermarking.robustness.base import TransformationError

_DYNAMIC_NAMESPACE_CALLS = {"eval", "exec", "locals", "vars"}
_NESTED_SCOPE_TYPES = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Lambda,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


@dataclass(frozen=True)
class _Edit:
    start: int
    end: int
    replacement: str


class _BodyAnalysis(ast.NodeVisitor):
    """Collect names in one function body while rejecting complex scopes."""

    def __init__(self) -> None:
        self.names: list[ast.Name] = []
        self.assigned: set[str] = set()
        self.excluded: set[str] = set()
        self.unsafe = False

    def visit_Name(self, node: ast.Name) -> None:
        self.names.append(node)
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.assigned.add(node.id)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in _DYNAMIC_NAMESPACE_CALLS:
            self.unsafe = True
        self.generic_visit(node)

    def visit_Global(self, node: ast.Global) -> None:
        self.excluded.update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.excluded.update(node.names)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.excluded.add(alias.asname or alias.name.split(".", 1)[0])

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            self.excluded.add(alias.asname or alias.name)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self.excluded.add(node.name)
        self.generic_visit(node)

    def _reject_nested_scope(self, node: ast.AST) -> None:
        self.unsafe = True

    visit_FunctionDef = _reject_nested_scope
    visit_AsyncFunctionDef = _reject_nested_scope
    visit_ClassDef = _reject_nested_scope
    visit_Lambda = _reject_nested_scope
    visit_ListComp = _reject_nested_scope
    visit_SetComp = _reject_nested_scope
    visit_DictComp = _reject_nested_scope
    visit_GeneratorExp = _reject_nested_scope


def _line_data(source: str) -> tuple[list[str], list[int]]:
    lines = source.splitlines(keepends=True)
    if not lines:
        lines = [""]
    offsets: list[int] = []
    total = 0
    for line in lines:
        offsets.append(total)
        total += len(line)
    return lines, offsets


def _character_column(line: str, byte_column: int) -> int:
    encoded = line.encode("utf-8")
    if byte_column < 0 or byte_column > len(encoded):
        raise TransformationError("AST column is outside the source line")
    try:
        return len(encoded[:byte_column].decode("utf-8"))
    except UnicodeDecodeError as error:
        raise TransformationError("AST column splits a UTF-8 character") from error


def _position(
    lines: list[str], offsets: list[int], line_number: int, byte_column: int
) -> int:
    if line_number < 1 or line_number > len(lines):
        raise TransformationError("AST line is outside the source")
    return offsets[line_number - 1] + _character_column(lines[line_number - 1], byte_column)


def _parameter_names(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    arguments = node.args
    return {
        argument.arg
        for argument in (
            *arguments.posonlyargs,
            *arguments.args,
            *arguments.kwonlyargs,
            *([arguments.vararg] if arguments.vararg else []),
            *([arguments.kwarg] if arguments.kwarg else []),
        )
    }


def _all_identifiers(tree: ast.AST) -> set[str]:
    identifiers = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            identifiers.add(node.name)
        if isinstance(node, ast.arg):
            identifiers.add(node.arg)
        if isinstance(node, ast.alias):
            identifiers.add(node.asname or node.name.split(".", 1)[0])
    return identifiers


def _function_edits(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    lines: list[str],
    offsets: list[int],
    used: set[str],
    rng: random.Random,
) -> list[_Edit]:
    analysis = _BodyAnalysis()
    for statement in node.body:
        analysis.visit(statement)
    if analysis.unsafe:
        return []

    candidates = sorted(
        name
        for name in analysis.assigned
        if name not in _parameter_names(node)
        and name not in analysis.excluded
        and not (name.startswith("__") and name.endswith("__"))
    )
    rng.shuffle(candidates)
    replacements: dict[str, str] = {}
    next_index = 0
    for name in candidates:
        while f"v{next_index}" in used:
            next_index += 1
        replacement = f"v{next_index}"
        next_index += 1
        replacements[name] = replacement
        used.add(replacement)

    edits: list[_Edit] = []
    for name_node in analysis.names:
        replacement = replacements.get(name_node.id)
        if replacement is None or name_node.end_col_offset is None:
            continue
        start = _position(lines, offsets, name_node.lineno, name_node.col_offset)
        end = _position(
            lines, offsets, name_node.end_lineno or name_node.lineno, name_node.end_col_offset
        )
        edits.append(_Edit(start, end, replacement))
    return edits


def rename_identifiers(code: str, *, seed: int) -> str:
    """Rename variables in simple function scopes deterministically.

    Parameters, imports, exception bindings, global/nonlocal names, attributes,
    and dunder names are never renamed. Functions using dynamic namespace
    inspection or containing nested/comprehension scopes are conservatively
    left unchanged. The input is parsed but never executed.
    """
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    try:
        tree = ast.parse(code, type_comments=True)
    except SyntaxError as error:
        raise TransformationError(f"Input is not valid Python: {error.msg}") from error

    lines, offsets = _line_data(code)
    used = _all_identifiers(tree)
    rng = random.Random(seed)
    edits: list[_Edit] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            edits.extend(
                _function_edits(node, lines=lines, offsets=offsets, used=used, rng=rng)
            )

    transformed = code
    previous_start = len(code) + 1
    for edit in sorted(edits, key=lambda item: (item.start, item.end), reverse=True):
        if edit.end > previous_start:
            raise TransformationError("Overlapping identifier edits")
        transformed = transformed[: edit.start] + edit.replacement + transformed[edit.end :]
        previous_start = edit.start

    try:
        ast.parse(transformed, type_comments=True)
    except SyntaxError as error:
        raise TransformationError(f"Transformation produced invalid Python: {error.msg}") from error
    return transformed
