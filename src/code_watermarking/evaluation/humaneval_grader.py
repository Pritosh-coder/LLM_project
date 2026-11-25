"""Run trusted HumanEval checks against a candidate call proxy."""

from collections.abc import Callable
from typing import Any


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
