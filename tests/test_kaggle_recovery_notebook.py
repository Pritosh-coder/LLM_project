import json
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import time

import pytest

from code_watermarking.final_run.scheduler import Budget

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from assemble_kaggle_recovery import REQUIRED_RECOVERY


def cells():
    guide = (ROOT / "KAGGLE_RECOVERY.md").read_text(encoding="utf-8")
    notebook = json.loads((ROOT / "Kaggle_Final_Recovery.ipynb").read_text(encoding="utf-8"))
    documented = re.findall(r"~~~python\n(.*?)\n~~~", guide, re.S)
    executable = ["".join(cell["source"]).rstrip("\n") for cell in notebook["cells"]]
    assert documented == executable
    assert len(executable) == 3
    return executable


def test_notebook_has_three_matching_executable_cells():
    first, second, third = cells()
    compile(first, "cell1", "exec")
    compile(second.replace("%pip install", "# pip install"), "cell2", "exec")
    compile(third, "cell3", "exec")
    assert "GPU_PREFLIGHT_PASSED = False" in first
    assert "GPU_PREFLIGHT_PASSED = True" in second
    assert "wasi_backend.find_verified_runtime" in second
    assert "probe_wasi_grader.py" in second


def test_final_cell_requires_fresh_gpu_preflight(tmp_path):
    third = cells()[2]
    with pytest.raises(AssertionError, match="Run Cell 2"):
        exec(third, {"GPU_PREFLIGHT_PASSED": False, "work": tmp_path})


def test_six_hour_cell_counts_preflight_elapsed_time(tmp_path, monkeypatch):
    third = cells()[2]
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs:
                        (calls.append(args) or type("Result", (), {"returncode": 0})()))
    context = {"GPU_PREFLIGHT_PASSED": True, "GPU_PREFLIGHT_MODE": "dual",
               "work": tmp_path, "repo": tmp_path / "source",
               "archive": tmp_path / "checkpoints.zip",
               "feasibility": tmp_path / "phase3.zip",
               "session_started": time.monotonic() - 300}
    exec(third, context)
    command = calls[0]
    assert command[command.index("--hours") + 1] == "6.0"
    assert float(command[command.index("--preelapsed-seconds") + 1]) >= 300
    budget = Budget(360, {"preflight": 15, "pilot": 25, "main": 210,
                          "ablations": 50, "calibration": 30, "benchmark": 120,
                          "report": 30}, consumed=300, hard_minutes=390)
    assert budget.remaining() <= 360 * 60 - 300


def test_cell1_assembles_extracted_recovery_and_resets_gate(tmp_path):
    inputs = tmp_path / "input"
    work = tmp_path / "working"
    roots = {
        "base": inputs / "datasets/team/source",
        "phase2": inputs / "datasets/team/llm-phase2",
        "phase3": inputs / "datasets/team/llm-phase3",
        "recovery": inputs / "datasets/team/final-recovery",
    }
    for role, marker in (
        ("base", "scripts/grpo_mbpp_rollouts.py"),
        ("phase2", "src/code_watermarking/overnight/__init__.py"),
        ("phase3", "src/code_watermarking/phase3/__init__.py"),
    ):
        path = roots[role] / marker
        path.parent.mkdir(parents=True)
        path.write_text(role)
    values = {name: name.encode() for name in REQUIRED_RECOVERY}
    values["scripts/assemble_kaggle_recovery.py"] = (
        ROOT / "scripts/assemble_kaggle_recovery.py").read_bytes()
    values["src/code_watermarking/phase3/__init__.py"] = b"final phase3"
    manifest = {name: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
                for name, raw in values.items()}
    for name, raw in values.items():
        path = roots["recovery"] / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    (roots["recovery"] / "implementation_manifest.json").write_text(json.dumps(manifest))
    for name in ("watermark_checkpoints.zip", "phase3_results.zip"):
        path = inputs / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
    context = {"KAGGLE_INPUT_ROOT": inputs, "KAGGLE_WORK_ROOT": work,
               "session_started": 123.0, "GPU_PREFLIGHT_PASSED": True}
    exec(cells()[0], context)
    assert context["session_started"] == 123.0
    assert context["GPU_PREFLIGHT_PASSED"] is False
    assert context["assembled"]["sources"]["phase3"] == str(roots["phase3"])
    assert (context["repo"] / "src/code_watermarking/phase3/__init__.py").read_bytes() == b"final phase3"
