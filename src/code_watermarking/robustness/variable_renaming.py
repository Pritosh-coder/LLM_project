"""Rename local identifiers without changing scope or bindings.

TODO (robustness owner). The project brief asks for "foo -> v1" style renaming
of local variables. Behaviour must not change, so be conservative:

1. Only rename names bound inside a function body (assignment targets, ``for``
   / ``with`` targets, ``except ... as e``, walrus). Do NOT rename parameters
   (tests may call ``f(x=1)``), globals, ``nonlocal`` / ``global`` names,
   imported names, nested function/class names, or attributes (``obj.attr``).
2. Skip any function that calls ``locals``, ``vars``, ``eval`` or ``exec``.
3. Rename consistently in nested functions/comprehensions that read the name,
   but not where they rebind it (shadowing). The standard ``symtable`` module
   tells you which names are local/free in each scope; use it to check.
4. New names (``v0``, ``v1``, ...) must not collide with any existing name in
   the module. Use ``random.Random(seed)`` to choose the order.
5. Edit by source position (``Name.lineno`` / ``col_offset``; note col_offset
   is a UTF-8 *byte* offset), not ``ast.unparse``, so formatting and comments
   stay the same.

Test idea: rename a few MBPP reference solutions, then run the original and
renamed versions on the same inputs and assert identical outputs.
"""

from code_watermarking.robustness.base import TransformationError  # noqa: F401


def rename_identifiers(code: str, *, seed: int) -> str:
    """Return ``code`` with function-local variables renamed deterministically."""
    raise NotImplementedError("variable_renaming is planned")
