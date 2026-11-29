"""Local macOS execution backend for HumanEval/MBPP-style checks.

Defense in depth for *benchmark* candidates (not a tamper-proof jail):
* ``sandbox-exec`` profile: no network, no file writes outside /dev.
* Fresh isolated interpreter (``-I``) in an empty temporary working directory.
* rlimits: CPU seconds, no file creation, open files, and no new processes.
* Wall-clock timeout with process-group kill.
* Direct exit calls (``sys.exit``/``os._exit``) count as failure.

Mirrors the status vocabulary of ``code_execution.execute_code``.
AI-assisted contribution (mentor tooling); cite as such in the report.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile

_PROFILE = """(version 1)
(allow default)
(deny network*)
(deny process-fork)
(deny file-write*)
(allow file-write* (literal "/dev/null") (literal "/dev/stdout") (literal "/dev/stderr"))
"""

_BOOT = r"""
import json, os, posix, resource, sys
_trusted_exit = os._exit
program = json.load(sys.stdin)
def _reject(*args, **kwargs):
    raise RuntimeError("Candidate attempted to terminate the test process")
os._exit = posix._exit = sys.exit = _reject
for kind, cap in [(resource.RLIMIT_CPU, %(cpu)d), (resource.RLIMIT_FSIZE, 0),
                  (resource.RLIMIT_CORE, 0), (resource.RLIMIT_NOFILE, 64),
                  (resource.RLIMIT_NPROC, 0)]:
    try:
        resource.setrlimit(kind, (cap, cap))
    except (ValueError, OSError):
        pass
try:
    exec(compile(program, "<case>", "exec"), {"__name__": "__main__"})
except BaseException:
    _trusted_exit(41)
_trusted_exit(40)
"""


def run_python_check(program: str, *, timeout: float = 10.0, cpu_seconds: int = 8) -> dict:
    """Run ``program`` (candidate + trusted tests) and return a verdict.

    Exit 40 = all assertions passed, 41 = exception or failed assertion.
    """
    if sys.platform != "darwin":
        raise RuntimeError("macOS sandbox backend requires macOS")
    with tempfile.TemporaryDirectory(prefix="wm_case_") as workdir:
        command = [
            "/usr/bin/sandbox-exec", "-p", _PROFILE,
            sys.executable, "-I", "-B", "-c", _BOOT % {"cpu": cpu_seconds},
        ]
        env = {"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "HOME": workdir}
        process = subprocess.Popen(
            command, cwd=workdir, env=env, stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, start_new_session=True,
        )
        try:
            _, stderr = process.communicate(json.dumps(program).encode(), timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            return {"passed": False, "status": "timeout", "stderr": ""}
    status = {40: "pass", 41: "fail", -signal.SIGKILL: "killed",
              -signal.SIGXCPU: "cpu_limit"}.get(process.returncode, "error")
    return {
        "passed": status == "pass",
        "status": status,
        "stderr": "" if status in {"pass", "fail"} else stderr.decode(errors="replace")[-500:],
    }


def humaneval_program(prompt: str, completion: str, tests: str, entry_point: str) -> str:
    """Standard HumanEval check program: prompt + completion + tests + check()."""
    return f"{prompt}{completion}\n\n{tests}\n\ncheck({entry_point})\n"
