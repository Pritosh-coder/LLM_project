import hashlib
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from assemble_kaggle_recovery import (
    REQUIRED_RECOVERY, assemble, select_source, verified_recovery,
)


def create_inputs(root, *, extracted_recovery=True):
    inputs = root / "input"
    base = inputs / "datasets/team/source"
    phase2 = inputs / "datasets/team/llm-watermark-phase2"
    phase3 = inputs / "datasets/team/llm-phase3"
    recovery = inputs / "datasets/team/final-recovery"
    for directory, marker in (
        (base, "scripts/grpo_mbpp_rollouts.py"),
        (phase2, "src/code_watermarking/overnight/__init__.py"),
        (phase3, "src/code_watermarking/phase3/__init__.py"),
    ):
        target = directory / marker
        target.parent.mkdir(parents=True)
        target.write_text("source")
        (directory / "precedence.txt").write_text(directory.name)
        (directory / "phase_precedence.txt").write_text(directory.name)
    values = {name: name.encode() for name in REQUIRED_RECOVERY}
    values["precedence.txt"] = b"final recovery"
    values["src/code_watermarking/phase3/__init__.py"] = b"final phase3"
    manifest = {name: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
                for name, raw in values.items()}
    if extracted_recovery:
        for name, raw in values.items():
            target = recovery / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        (recovery / "implementation_manifest.json").write_text(json.dumps(manifest))
        source = recovery
    else:
        source = recovery / "final_implementation_recovery.zip"
        source.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(source, "w") as archive:
            for name, raw in values.items():
                archive.writestr(name, raw)
            archive.writestr("implementation_manifest.json", json.dumps(manifest))
    return inputs, recovery, source


@pytest.mark.parametrize("extracted", [True, False])
def test_extracted_or_zip_recovery_overlays_in_order(tmp_path, extracted):
    inputs, recovery, source = create_inputs(tmp_path, extracted_recovery=extracted)
    result = assemble(inputs, tmp_path / "working")
    repo = result["repo"]
    assert repo.joinpath("precedence.txt").read_bytes() == b"final recovery"
    assert repo.joinpath("phase_precedence.txt").read_text() == "llm-phase3"
    assert repo.joinpath("src/code_watermarking/phase3/__init__.py").read_bytes() == b"final phase3"
    assert result["sources"]["recovery"] == str(source)
    assert "final-recovery" not in result["sources"]["phase3"]
    assert result["verified_recovery_files"] == len(REQUIRED_RECOVERY) + 2
    assert assemble(inputs, tmp_path / "working")["repo"] == repo


def test_duplicate_phase3_dataset_is_rejected_without_selecting_recovery(tmp_path):
    inputs, _, _ = create_inputs(tmp_path)
    duplicate = inputs / "datasets/team/another-phase3"
    marker = duplicate / "src/code_watermarking/phase3/__init__.py"
    marker.parent.mkdir(parents=True)
    marker.write_text("duplicate")
    with pytest.raises(ValueError, match="Ambiguous extracted phase3"):
        select_source(inputs, "phase3")
    selected = inputs / "datasets/team/llm-phase3"
    assert select_source(inputs, "phase3", override=selected) == selected.resolve()


def test_extracted_training_fix_is_not_mistaken_for_phase3(tmp_path):
    inputs, recovery, _ = create_inputs(tmp_path)
    renamed = recovery.with_name('adaptive-grpo-training-fix')
    recovery.rename(renamed)
    assert select_source(inputs,'phase3').name=='llm-phase3'
    assert select_source(inputs,'phase2').name=='llm-watermark-phase2'
    assert select_source(inputs,'recovery')==renamed.resolve()
    assert assemble(inputs,tmp_path/'working')['sources']['recovery']==str(renamed.resolve())


def test_extracted_recovery_manifest_is_verified_before_overlay(tmp_path):
    inputs, _, recovery = create_inputs(tmp_path)
    (recovery / "src/code_watermarking/final_run/workers.py").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Recovery file hash mismatch"):
        verified_recovery(recovery)
    with pytest.raises(ValueError, match="Recovery file hash mismatch"):
        assemble(inputs, tmp_path / "working")


def test_base_phase2_and_phase3_zip_overlays(tmp_path):
    inputs, _, _ = create_inputs(tmp_path)
    root = inputs / "datasets/team"
    for directory_name, archive_name in (
        ("source", "LLM_project-main.zip"),
        ("llm-watermark-phase2", "phase2_implementation.zip"),
        ("llm-phase3", "phase3_implementation.zip"),
    ):
        directory = root / directory_name
        archive_path = root / (directory_name + "-archive") / archive_name
        archive_path.parent.mkdir(parents=True)
        with ZipFile(archive_path, "w") as archive:
            for file in directory.rglob("*"):
                if file.is_file():
                    archive.writestr(file.relative_to(directory).as_posix(), file.read_bytes())
        shutil.rmtree(directory)
    result = assemble(inputs, tmp_path / "working")
    assert (result["repo"] / "phase_precedence.txt").read_text() == "llm-phase3"
    assert result["sources"]["phase2"].endswith("phase2_implementation.zip")
