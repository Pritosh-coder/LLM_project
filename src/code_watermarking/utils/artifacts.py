"""Create verifiable ZIP archives for experiment outputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

_MANIFEST_NAME = "artifact_manifest.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def archive_experiment(source: Path, destination: Path) -> dict:
    """Archive an experiment directory and embed file sizes and SHA-256 hashes.

    The destination must be outside the source directory. Existing archives are
    not overwritten. Files are ordered by relative POSIX path for reproducible
    manifests.
    """
    source = source.resolve()
    destination = destination.resolve()
    if not source.is_dir():
        raise ValueError(f"Experiment directory does not exist: {source}")
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing archive: {destination}")
    if destination.suffix.lower() != ".zip":
        raise ValueError("Destination must end in .zip")
    if source == destination or source in destination.parents:
        raise ValueError("Destination archive must be outside the experiment directory")

    files = sorted(
        (path for path in source.rglob("*") if path.is_file()),
        key=lambda path: path.relative_to(source).as_posix(),
    )
    if not files:
        raise ValueError("Experiment directory contains no files")

    entries = [
        {
            "path": path.relative_to(source).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in files
    ]
    manifest = {
        "format_version": 1,
        "source_directory": source.name,
        "file_count": len(entries),
        "files": entries,
    }

    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with ZipFile(destination, "x", compression=ZIP_DEFLATED) as archive:
            for path, entry in zip(files, entries, strict=True):
                archive.write(path, entry["path"])
            archive.writestr(
                _MANIFEST_NAME,
                json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
            )
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return manifest


def verify_experiment_archive(archive_path: Path) -> dict:
    """Verify an archive against its embedded manifest and return the manifest."""
    archive_path = archive_path.resolve()
    with ZipFile(archive_path, "r") as archive:
        names = archive.namelist()
        if names.count(_MANIFEST_NAME) != 1:
            raise ValueError("Archive must contain exactly one artifact manifest")
        manifest = json.loads(archive.read(_MANIFEST_NAME))
        entries = manifest.get("files")
        if not isinstance(entries, list):
            raise ValueError("Artifact manifest has no file list")
        expected_names = [entry["path"] for entry in entries]
        payload_names = [name for name in names if name != _MANIFEST_NAME]
        if payload_names != expected_names:
            raise ValueError("Archive contents do not match the manifest")
        for entry in entries:
            data = archive.read(entry["path"])
            if len(data) != entry["size_bytes"]:
                raise ValueError(f"Size mismatch for {entry['path']}")
            if hashlib.sha256(data).hexdigest() != entry["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {entry['path']}")
        if manifest.get("file_count") != len(entries):
            raise ValueError("Manifest file count is inconsistent")
    return manifest
