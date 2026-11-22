import ast

import pytest

from code_watermarking.robustness.base import TransformationError
from code_watermarking.robustness.comment_removal import strip_comments_and_docstrings
from code_watermarking.robustness.variable_renaming import rename_identifiers


def test_renames_simple_function_locals_but_not_parameters():
    source = (
        "def add_items(left, right):\n"
        "    total = left + right  # keep formatting\n"
        "    result = total * 2\n"
        "    return result\n"
    )

    transformed = rename_identifiers(source, seed=42)

    assert "left" in transformed and "right" in transformed
    assert "total" not in transformed
    assert "result" not in transformed
    assert "# keep formatting" in transformed
    assert "v0" in transformed and "v1" in transformed
    ast.parse(transformed)


def test_renaming_is_deterministic_for_seed():
    source = "def f(x):\n    first = x + 1\n    second = first * 2\n    return second\n"

    assert rename_identifiers(source, seed=7) == rename_identifiers(source, seed=7)


@pytest.mark.parametrize("name", ["locals", "vars", "eval", "exec"])
def test_dynamic_namespace_functions_are_left_unchanged(name):
    source = f"def f():\n    value = 1\n    {name}()\n    return value\n"

    assert rename_identifiers(source, seed=1) == source


def test_function_with_comprehension_is_left_unchanged():
    source = "def f(items):\n    total = sum(x for x in items)\n    return total\n"

    assert rename_identifiers(source, seed=1) == source


def test_module_bindings_and_attributes_are_not_renamed():
    source = (
        "module_value = 1\n"
        "def f(obj):\n"
        "    local = obj.attribute + module_value\n"
        "    return local\n"
    )

    transformed = rename_identifiers(source, seed=2)

    assert "module_value = 1" in transformed
    assert "obj.attribute" in transformed
    assert "local" not in transformed
    ast.parse(transformed)


def test_non_ascii_prefix_uses_utf8_ast_offsets():
    source = 'def f():\n    label = "λ"; value = label\n    return value\n'

    transformed = rename_identifiers(source, seed=3)

    assert '"λ"' in transformed
    assert "label" not in transformed
    assert "value" not in transformed
    ast.parse(transformed)


def test_renaming_invalid_python_fails_closed():
    with pytest.raises(TransformationError, match="valid Python"):
        rename_identifiers("def broken(:\n", seed=0)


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
