import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from code_watermarking.utils.artifacts import (
    archive_experiment,
    verify_experiment_archive,
)


def test_archive_round_trip_with_hash_manifest(tmp_path: Path):
    source = tmp_path / "run"
    source.mkdir()
    (source / "summary.json").write_text('{"ok": true}\n', encoding="utf-8")
    nested = source / "records"
    nested.mkdir()
    (nested / "results.jsonl").write_text('{"task": 1}\n', encoding="utf-8")
    destination = tmp_path / "run.zip"

    manifest = archive_experiment(source, destination)
    verified = verify_experiment_archive(destination)

    assert verified == manifest
    assert manifest["file_count"] == 2
    assert [entry["path"] for entry in manifest["files"]] == [
        "records/results.jsonl",
        "summary.json",
    ]
    assert all(len(entry["sha256"]) == 64 for entry in manifest["files"])


def test_archive_refuses_to_overwrite(tmp_path: Path):
    source = tmp_path / "run"
    source.mkdir()
    (source / "result.txt").write_text("result", encoding="utf-8")
    destination = tmp_path / "run.zip"
    destination.write_bytes(b"existing")

    with pytest.raises(FileExistsError):
        archive_experiment(source, destination)

    assert destination.read_bytes() == b"existing"


def test_archive_rejects_destination_inside_source(tmp_path: Path):
    source = tmp_path / "run"
    source.mkdir()
    (source / "result.txt").write_text("result", encoding="utf-8")

    with pytest.raises(ValueError, match="outside"):
        archive_experiment(source, source / "archive.zip")


def test_archive_rejects_empty_directory(tmp_path: Path):
    source = tmp_path / "empty"
    source.mkdir()

    with pytest.raises(ValueError, match="no files"):
        archive_experiment(source, tmp_path / "empty.zip")


def test_verifier_detects_modified_payload(tmp_path: Path):
    archive_path = tmp_path / "tampered.zip"
    manifest = {
        "format_version": 1,
        "source_directory": "run",
        "file_count": 1,
        "files": [
            {
                "path": "summary.json",
                "size_bytes": 4,
                "sha256": "0" * 64,
            }
        ],
    }
    with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("summary.json", "data")
        archive.writestr("artifact_manifest.json", json.dumps(manifest))

    with pytest.raises(ValueError, match="SHA-256"):
        verify_experiment_archive(archive_path)
