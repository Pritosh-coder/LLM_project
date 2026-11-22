import pytest

from code_watermarking.watermark.stopping import (
    HumanEvalStoppingCriteria,
    humaneval_tail_offset,
    trim_humaneval_tail,
)


@pytest.mark.parametrize("tail", ["# Test cases\n", "print(f())", "def other():", "```"])
def test_finds_module_level_tail(tail):
    body = "    if True:\n        return 1\n\n"
    assert humaneval_tail_offset(body + tail) == len(body)


@pytest.mark.parametrize(
    "body",
    [
        "    x = (\n1\n)\n    return x",
        '    x = """first\ncolumn zero\n"""\n    return x',
        '    x = """unfinished\ncolumn zero',
        "    # an indented comment\n    return 1\n",
    ],
)
def test_keeps_code_and_multiline_expressions_in_function(body):
    assert humaneval_tail_offset(body) is None


def test_trim_discards_token_that_overlaps_boundary():
    pieces = {1: "    return 1", 2: "\n#", 3: " extra"}
    def decode(tokens):
        return "".join(pieces[token] for token in tokens)

    assert trim_humaneval_tail([1, 2, 3], decode) == [1]


def test_stopping_criteria_ignores_prompt_tokens():
    import numpy as np

    def decode(tokens):
        return "".join(chr(token) for token in tokens)

    prefix = "prompt"
    stop = HumanEvalStoppingCriteria(len(prefix), decode)
    assert not stop(np.array([[ord(c) for c in prefix + "    return 1\n"]]), None)
    assert stop(np.array([[ord(c) for c in prefix + "    return 1\n#"]]), None)
