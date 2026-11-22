import sys
from contextlib import nullcontext
from math import log
from types import SimpleNamespace

import numpy as np
import pytest

from code_watermarking.robustness.formatting import format_function_body
from code_watermarking.watermark.entropy_trace import recompute_entropy_trace


def test_replay_uses_previous_logit_row_and_excludes_warmup(monkeypatch):
    torch = SimpleNamespace(
        inference_mode=nullcontext, tensor=lambda values, device: np.array(values)
    )
    monkeypatch.setitem(sys.modules, "torch", torch)

    def model(*, input_ids, use_cache, return_dict):
        assert input_ids.tolist() == [[1, 2, 3, 0]]
        assert not use_cache and return_dict
        logits = np.zeros((1, 4, 4))
        logits[0, 2, :] = [0, -1000, -1000, -1000]
        return SimpleNamespace(logits=logits)

    trace, size = recompute_entropy_trace(model, [1, 2], [3, 0, 1], context_width=1)
    assert trace[0] is None
    assert trace[1:] == pytest.approx([0, log(4)])
    assert size == 4


def test_ruff_formats_only_the_completion_body():
    assert format_function_body("    x=1\n    return x\n") == "    x = 1\n    return x\n"
