import pytest

from code_watermarking.evaluation.functional_correctness import evaluate_correctness
from code_watermarking.evaluation.syntax_validation import is_valid_python


def test_syntax():
    assert is_valid_python("x = 1")
    assert not is_valid_python("x =")


def test_generated_execution_fails_closed():
    with pytest.raises(NotImplementedError, match="execution is disabled"):
        evaluate_correctness("raise SystemExit", "", language="python")
