import json
from pathlib import Path
import sys
from zipfile import ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from restore_final_run import restore
from code_watermarking.final_run.export import make_zip
from code_watermarking.final_run.pipeline import compatible_run_hash, fingerprint
from code_watermarking.final_run.scheduler import Budget


def test_verified_partial_archives_restore_idempotently_and_preserve_records(tmp_path):
    source = tmp_path / "source"
    (source / "benchmark/records").mkdir(parents=True)
    (source / "checkpoints/pilot/latest").mkdir(parents=True)
    (source / "benchmark/records/7_0_sweet_fixed_2.json").write_text("{}")
    (source / "checkpoints/pilot/latest/state.pt").write_bytes(b"checkpoint")
    (source / "stage_status.json").write_text(json.dumps({"stages": {
        "pilot": {"status": "complete", "optimizer_updates": 2},
        "main": {"status": "skipped"}}}))
    results = make_zip(source, tmp_path / "results.zip",
                       [source / "stage_status.json",
                        source / "benchmark/records/7_0_sweet_fixed_2.json"])
    checkpoint = make_zip(source, tmp_path / "checkpoints.zip",
                          [source / "checkpoints/pilot/latest/state.pt"])
    output = tmp_path / "restored"
    for _ in range(2):
        state = restore((results["path"], checkpoint["path"]), output)
        assert state["training_locked"] and state["benchmark_records"] == 1
        assert state["stages"]["pilot"]["optimizer_updates"] == 2
    (output / "checkpoints/pilot/latest/state.pt").write_bytes(b"different")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        restore((results["path"], checkpoint["path"]), output)


def test_archive_manifest_rejects_unlisted_member(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "safe.txt").write_text("safe")
    archive = tmp_path / "result.zip"
    make_zip(source, archive, [source / "safe.txt"])
    with ZipFile(archive, "a") as handle:
        handle.writestr("extra.txt", "unverified")
    with pytest.raises(ValueError, match="member list"):
        restore((archive,), tmp_path / "restored")


def test_scientific_fingerprint_is_independent_of_session_hours():
    cfg = {"pilot": {"tasks": 20}}
    source = {"model": {"revision": "r", "tokenizer_sha256": "t"},
              "manifest": {"checkpoint": "hash"}}
    feasible = {"summary_sha256": "f"}
    assert fingerprint(cfg, source, feasible) == fingerprint(cfg, source, feasible)
    assert fingerprint(cfg, source, feasible) != fingerprint(cfg, source, feasible, 7.5)
    old = fingerprint(cfg, source, feasible, 7.5)
    assert compatible_run_hash(cfg, source, feasible, old) == old
    assert compatible_run_hash(cfg, source, feasible) == fingerprint(cfg, source, feasible)
    with pytest.raises(ValueError, match="scientific configuration changed"):
        compatible_run_hash({**cfg, "seed": 99}, source, feasible, old)


def test_resume_session_time_does_not_consume_prior_budget():
    now = [0.]
    budget = Budget(360, {"pilot": 25, "benchmark": 120, "report": 30},
                    clock=lambda: now[0], consumed=300, hard_minutes=390)
    budget.begin("pilot")
    assert budget.remaining() == 360 * 60 - 300
    now[0] = 60
    assert budget.stage_remaining("pilot") == 24 * 60
