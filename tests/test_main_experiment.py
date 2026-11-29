import random
import statistics
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "main_experiment"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from common import green_mask, split_tasks  # noqa: E402
from vocab_masks import classify  # noqa: E402

from code_watermarking.utils.macos_sandbox import humaneval_program, run_python_check  # noqa: E402
from code_watermarking.watermark.green_red import green_tokens  # noqa: E402


def test_green_mask_equals_green_tokens():
    from common import GAMMA, KEY
    mask = green_mask((7,), 1000)
    assert set(np.flatnonzero(mask)) == set(green_tokens((7,), 1000, key=KEY, fraction=GAMMA))


def test_split_is_fixed_disjoint_and_complete():
    ids = [f"HumanEval/{i}" for i in range(164)]
    val, test = split_tasks(ids)
    assert len(val) == 32 and len(test) == 132
    assert not set(val) & set(test) and set(val) | set(test) == set(ids)
    assert split_tasks(list(reversed(ids))) == (val, test)


@pytest.mark.parametrize("piece,kind", [
    ("    ", "whitespace"), ("\n", "whitespace"), (" return", "syntax"), ("def", "syntax"),
    ("(", "syntax"), (" ==", "syntax"), ("):", "syntax"), (" numbers", "identifier"),
    ("_total", "identifier"), (" len", "other"), (" sorted", "other"), ("123", "other"),
    ('"abc', "other"),
])
def test_token_classification(piece, kind):
    assert classify(piece) == kind


def _score(**kw):
    import score
    return score.general_score(**kw)


@pytest.mark.parametrize("unigram", [False, True])
def test_generalized_null_is_standard_normal(unigram):
    rng = random.Random(0)
    vocab = 3000
    eligible = np.zeros(vocab, dtype=bool)
    eligible[: vocab // 2] = True
    zs = []
    for _ in range(300):
        ids = [rng.randrange(vocab) for _ in range(200)]
        trace = [None] + [rng.expovariate(1.0) for _ in range(199)]
        zs.append(_score(ids=ids, trace=trace, vocab_size=vocab, unigram=unigram,
                         eligible=eligible, gate=0.5, min_tokens=10))
    assert abs(statistics.mean(zs)) < 0.15
    assert 0.85 < statistics.pstdev(zs) < 1.15


def test_unigram_score_is_invariant_to_context_changes():
    import score
    vocab = 2000
    fixed = green_mask(score.UNIGRAM_CONTEXT, vocab)
    green = list(np.flatnonzero(fixed))[:40]
    red = list(np.flatnonzero(~fixed))[:40]
    ids = [red[0]] + [t for pair in zip(green, red[1:]) for t in pair]
    shuffled = ids[:1] + random.Random(1).sample(ids[1:], len(ids) - 1)
    kw = dict(vocab_size=vocab, unigram=True, eligible=None, gate=None, min_tokens=1)
    a = _score(ids=ids, trace=[None] + [1.0] * (len(ids) - 1), **kw)
    b = _score(ids=shuffled, trace=[None] + [1.0] * (len(ids) - 1), **kw)
    assert a == pytest.approx(b)


def test_sandbox_grades_humaneval_style_program():
    prompt = "def add(a, b):\n"
    tests = "def check(candidate):\n    assert candidate(2, 3) == 5\n"
    assert run_python_check(humaneval_program(prompt, "    return a + b\n", tests, "add"))["passed"]
    assert not run_python_check(humaneval_program(prompt, "    return a - b\n", tests, "add"))[
        "passed"]


def test_sandbox_blocks_network_files_and_infinite_loops():
    assert not run_python_check(
        "import socket; socket.create_connection(('1.1.1.1', 80), timeout=2)")["passed"]
    assert not run_python_check("open('/tmp/wm_sandbox_probe', 'w').write('x')")["passed"]
    assert not Path("/tmp/wm_sandbox_probe").exists()
    assert run_python_check("while True: pass", timeout=3, cpu_seconds=1)["status"] in {
        "cpu_limit", "timeout", "killed"}
    assert not run_python_check("import sys; sys.exit(0)")["passed"]
    assert not run_python_check("import subprocess; subprocess.run(['true'])")["passed"]


# --- Second model / MBPP / LLM-paraphrase extensions -------------------------------


def test_green_mask_packed_cache_is_exact():
    from common import GAMMA, KEY
    green_mask.cache_clear()
    first = green_mask((11,), 5000).copy()
    green_mask.cache_clear()  # force the bit-packed path
    second = green_mask((11,), 5000)
    assert np.array_equal(first, second)
    assert set(np.flatnonzero(second)) == set(green_tokens((11,), 5000, key=KEY, fraction=GAMMA))


MBPP_ROW = {
    "task_id": 7,
    "text": "Write a function to add two numbers.",
    "code": "import math\ndef helper(x):\n  return x\ndef add_nums(a, b):\n  return helper(a) + b",
    "test_list": ["assert add_nums(1, 2) == 3", "assert add_nums(0, 0) == 0"],
    "test_setup_code": "",
}


def test_mbpp_row_builds_a_gradable_humaneval_task():
    from common import mbpp_row
    row = mbpp_row(MBPP_ROW)
    assert row["task_id"] == "Mbpp/7" and row["entry_point"] == "add_nums"
    assert row["prompt"].startswith("import math\n")  # helpers and imports stay in the prompt
    assert "def add_nums(a, b):\n" in row["prompt"] and ">>> assert add_nums(1, 2) == 3" in row["prompt"]
    assert row["canonical_solution"] == "    return helper(a) + b\n"  # re-indented by ruff
    program = humaneval_program(row["prompt"], row["canonical_solution"], row["test"],
                                row["entry_point"])
    assert run_python_check(program)["passed"]
    stub = humaneval_program(row["prompt"], "    return None\n", row["test"], row["entry_point"])
    assert not run_python_check(stub)["passed"]


def test_mbpp_row_rejects_ambiguous_entry_points():
    from common import mbpp_row
    assert mbpp_row({**MBPP_ROW, "test_list": ["assert helper(add_nums(1, 2)) == 3"]}) is None


def test_tail_offset_stops_at_fence_or_module_level():
    from common import tail_offset
    assert tail_offset("    return 1\n```\nExplanation") == len("    return 1\n")
    assert tail_offset("    return 1\n\nprint(f())\n") == len("    return 1\n\n")
    assert tail_offset("    x = 1\n    return x") is None


def test_trim_tail_keeps_whole_tokens_before_the_fence():
    from common import trim_tail
    pieces = ["    return", " 1", "\n", "```", "\nmore"]
    tokens = list(range(len(pieces)))
    decode = lambda ids: "".join(pieces[i] for i in ids)  # noqa: E731
    assert decode(trim_tail(tokens, decode)) == "    return 1\n"


def test_batch_processor_matches_single_row_processor():
    import torch
    from generate import BatchWatermarkProcessor, WatermarkProcessor
    torch.manual_seed(0)
    vocab, batch, width = 4000, 3, 5
    ids = torch.randint(0, vocab, (batch, width + 2))
    scores = torch.randn(batch, vocab) * 3
    for threshold, unigram in [(None, False), (0.6, False), (0.6, True)]:
        batched = BatchWatermarkProcessor(width, batch, 2.0, threshold, unigram=unigram)
        out = batched(ids, scores.clone())
        for row in range(batch):
            single = WatermarkProcessor(width, 2.0, threshold, unigram=unigram)
            assert torch.equal(single(ids[row : row + 1], scores[row : row + 1].clone())[0],
                               out[row])
            assert abs(single.entropies[0] - batched.entropies[row][0]) < 1e-9


def test_fast_entropy_matches_reference():
    import torch
    from generate import fast_entropy
    from code_watermarking.watermark.generation import logit_entropy
    logits = torch.randn(5000) * 4
    logits[:10] = -float("inf")
    assert abs(fast_entropy(logits) - logit_entropy(logits.tolist())) < 1e-9


def test_paraphrase_extract_body_moves_imports_and_helpers_inside():
    from paraphrase import extract_body
    answer = ("Here you go:\n```python\nimport math\n\ndef _sq(v):\n    return v * v\n\n"
              "def norm(a, b):\n    \"\"\"Doc.\"\"\"\n    total = _sq(a) + _sq(b)\n"
              "    return math.sqrt(total)\n\nprint(norm(3, 4))\n```")
    body = extract_body(answer, "norm")
    namespace = {}
    exec("def norm(a, b):\n" + body, namespace)  # noqa: S102 - test-only, fixed input
    assert namespace["norm"](3, 4) == 5.0
    assert "print(" not in body and '"""Doc."""' not in body
    assert extract_body("no code here", "norm") is None
    assert extract_body("```python\ndef other():\n    pass\n```", "norm") is None
