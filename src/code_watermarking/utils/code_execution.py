"""Opt-in, resource-limited Apptainer execution for Python experiments.

The Python exit guards cover direct exit calls. Same-interpreter execution is
not a tamper-proof grader for adversarial candidates. See docs/apptainer.md.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

_BOOT = "\nimport os, sys, posix\n_trusted_exit = os._exit\ndef _reject_candidate_exit(*args, **kwargs):\n    raise RuntimeError(\"Candidate attempted to terminate the test process\")\nos._exit = _reject_candidate_exit\nposix._exit = _reject_candidate_exit\nsys.exit = _reject_candidate_exit\n\nimport json, os, resource, sys\nprogram = json.load(sys.stdin)\nfor kind, cap in [(resource.RLIMIT_AS, 256*1024**2), (resource.RLIMIT_NPROC, 0),\n                  (resource.RLIMIT_CPU, 4), (resource.RLIMIT_FSIZE, 0),\n                  (resource.RLIMIT_CORE, 0), (resource.RLIMIT_NOFILE, 32)]:\n    resource.setrlimit(kind, (cap, cap))\nif os.geteuid() == 0:\n    raise RuntimeError(\"Refusing root execution\")\ntry:\n    exec(compile(program, '<case>', 'exec'), {'__name__':'__main__'})\nexcept BaseException:\n    _trusted_exit(41)\n_trusted_exit(40)\n"
_SUPERVISOR = "\nimport subprocess\nimport sys\n\ntry:\n    child = subprocess.run(\n        [sys.executable, \"-IB\", \"-c\", sys.argv[1]],\n        stdin=sys.stdin.buffer, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,\n        timeout=12,\n    )\nexcept subprocess.TimeoutExpired:\n    status = \"timeout\"\nelse:\n    status = {40: \"pass\", 41: \"fail\", -9: \"killed\", -24: \"cpu_limit\"}.get(child.returncode)\n    if status is None:\n        sys.exit(\"Unexpected child exit {}\".format(child.returncode))\nprint(\"CASE_RESULT \" + status, flush=True)\n"


def execute_code(
    source: str, tests: str, *, language: str,
    execution_backend: str | None = None, image_path: str | None = None,
    trusted_source: bool = False,
) -> dict:
    """Return passed, status and stderr after isolated test execution.

    Select Apptainer only for trusted reference programs and supply a vetted SIF image.
    Other backends fail closed. Run inside a PBS compute allocation.
    Candidate code is interpreted only inside the container.
    """
    if execution_backend is None:
        raise NotImplementedError("Generated code execution is disabled")
    if execution_backend != "apptainer":
        raise ValueError("Unsupported execution backend")
    if trusted_source is not True:
        raise PermissionError("Apptainer backend is restricted to trusted reference programs")
    if language != "python":
        raise ValueError("Apptainer backend currently supports Python")
    if not isinstance(source, str) or not isinstance(tests, str):
        raise TypeError("source and tests must be strings")
    if not tests.strip():
        raise ValueError("Nonempty trusted tests are required")
    command = apptainer_python_command(image_path, '-c', _SUPERVISOR, _BOOT)
    try:
        result = subprocess.run(
            command, cwd="/", input=json.dumps(source + "\n\n" + tests).encode(),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=70,
        )
    except subprocess.TimeoutExpired:
        return {"passed": False, "status": "error", "stderr": "Container launcher timed out"}
    lines = result.stdout.decode(errors="replace").splitlines()
    statuses = {"pass", "fail", "timeout", "killed", "cpu_limit"}
    if result.returncode == 0 and len(lines) == 1:
        status = lines[0].removeprefix("CASE_RESULT ")
        if lines[0].startswith("CASE_RESULT ") and status in statuses:
            return {"passed": status == "pass", "status": status, "stderr": ""}
    return {
        "passed": False, "status": "error",
        "stderr": result.stderr.decode(errors="replace")[-1500:]
                  or "Container returned an invalid result",
    }


def apptainer_python_command(image_path: str | None, *python_args: str) -> list[str]:
    """Build the restricted Python invocation for a vetted PBS image."""
    if not sys.platform.startswith("linux") or not os.environ.get("PBS_JOBID"):
        raise RuntimeError("Run inside a Linux PBS compute allocation")
    if image_path is None:
        raise ValueError("A vetted SIF image path is required")
    image = Path(image_path).resolve(strict=True)
    if not image.is_file():
        raise ValueError("SIF image must be a regular file")
    apptainer = shutil.which("apptainer")
    timeout = shutil.which("timeout")
    if apptainer is None or timeout is None:
        raise RuntimeError("Apptainer and GNU timeout must be available")
    return [
        timeout, "-k", "3s", "60s", apptainer, "exec", "--pwd", "/",
        "--containall", "--cleanenv", "--no-home", "--no-mount",
        "hostfs,bind-paths,cwd", "--net", "--network", "none",
        str(image), "/usr/local/bin/python3", "-IB", "-c", *python_args,
    ]
