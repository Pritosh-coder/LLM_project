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
