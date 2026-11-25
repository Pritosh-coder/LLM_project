"""Run trusted HumanEval checks against a candidate call proxy."""

from collections.abc import Callable
from typing import Any

from code_watermarking.utils.humaneval_transport import isolated_candidate


def grade_humaneval(
    check: Callable[[Callable[..., Any]], None],
    call_candidate: Callable[..., Any],
) -> bool:
    """Return a verdict from trusted assertions and validated worker replies.

    The caller supplies a transport that executes the candidate outside this
    process and raises on missing, malformed, or timed-out replies.
    """
    calls = 0
    worker_failed = False

    def proxy(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls, worker_failed
        calls += 1
        try:
            return call_candidate(*args, **kwargs)
        except Exception:
            worker_failed = True
            raise

    try:
        check(proxy)
    except Exception:
        return False
    return calls > 0 and not worker_failed


def evaluate_humaneval(
    source: str, tests: str, entry_point: str, *, image_path: str, trusted_prompt: str = "",
) -> bool:
    """Run a trusted benchmark harness with an isolated Python candidate.

    Tests and the optional prompt execute on the grader and must come from a
    trusted benchmark. Pass candidate code only in source, which goes to the worker.
    """
    if not __debug__:
        raise RuntimeError("HumanEval requires Python assertions to be enabled")

    namespace = {"__name__": "__trusted_tests__"}
    if trusted_prompt:
        exec(compile(trusted_prompt, "<trusted HumanEval prompt>", "exec"), namespace)
    exec(compile(tests, "<trusted HumanEval tests>", "exec"), namespace)
    check = namespace.get("check")
    if not callable(check):
        raise ValueError("HumanEval tests must define check(candidate)")

    def run_check(proxy):
        # Official tests can call the entry point by its global name as well as by argument.
        namespace[entry_point] = proxy
        check(proxy)

    with isolated_candidate(source, entry_point, image_path=image_path) as candidate:
        return grade_humaneval(run_check, candidate)
