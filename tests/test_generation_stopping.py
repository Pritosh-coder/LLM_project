from code_watermarking.overnight.generation_protocol import complete_fence, fenced_solution


def test_stops_only_after_closed_valid_fence():
    prefix='```python\ndef square(x):\n    return x * x\n'
    assert not complete_fence(prefix,'square')
    assert complete_fence(prefix+'```\nExplanation follows','square')
    assert fenced_solution(prefix+'```\nExplanation follows','square')=='def square(x):\n    return x * x\n'


def test_wrong_function_and_incomplete_code_do_not_stop():
    assert not complete_fence('```python\ndef other(x): return x\n```','square')
    assert not complete_fence('```python\ndef square(x):\n    return (\n```','square')
