"""Static Python syntax validation via AST parsing."""

import ast


def is_valid_python(source: str) -> bool:
    """Check whether source parses as Python without executing it."""
    try:
        ast.parse(source)
    except (SyntaxError, ValueError):
        return False
    return True
