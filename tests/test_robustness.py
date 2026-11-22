import ast

import pytest

from code_watermarking.robustness.base import TransformationError
from code_watermarking.robustness.comment_removal import strip_comments_and_docstrings
from code_watermarking.robustness.variable_renaming import rename_identifiers


def test_renaming_reports_pending_implementation():
    with pytest.raises(NotImplementedError):
        rename_identifiers("x = 1", seed=42)


def test_comment_removal_preserves_hash_inside_string():
    source = 'value = "# not a comment"  # remove me\n'
    transformed = strip_comments_and_docstrings(source)

    assert '"# not a comment"' in transformed
    assert "# remove me" not in transformed
    ast.parse(transformed)


def test_removes_scope_docstrings_and_preserves_other_strings():
    source = (
        '"""module docs"""\n'
        'label = "keep me"\n'
        "class Example:\n"
        '    """class docs"""\n'
        "    def method(self):\n"
        '        """method docs"""\n'
        '        return "result"\n'
    )

    transformed = strip_comments_and_docstrings(source)

    assert "module docs" not in transformed
    assert "class docs" not in transformed
    assert "method docs" not in transformed
    assert '"keep me"' in transformed
    assert '"result"' in transformed
    tree = ast.parse(transformed)
    assert ast.get_docstring(tree) is None
    assert ast.get_docstring(tree.body[1]) is None
    assert ast.get_docstring(tree.body[1].body[0]) is None


def test_only_docstring_body_becomes_pass():
    transformed = strip_comments_and_docstrings('def empty():\n    """docs"""\n')

    assert "pass" in transformed
    ast.parse(transformed)


def test_semicolon_separated_docstring_remains_valid():
    transformed = strip_comments_and_docstrings('"""docs"""; value = 1\n')

    assert "docs" not in transformed
    assert "value = 1" in transformed
    ast.parse(transformed)


def test_non_ascii_before_docstring_uses_utf8_ast_offsets():
    source = 'def example():\n    label = "λ"; """not a docstring"""\n    return label  # σχόλιο\n'
    transformed = strip_comments_and_docstrings(source)

    assert '"""not a docstring"""' in transformed
    assert "σχόλιο" not in transformed
    ast.parse(transformed)


def test_invalid_python_fails_closed():
    with pytest.raises(TransformationError, match="valid Python"):
        strip_comments_and_docstrings("def broken(:\n")
