"""Assemble Kaggle source overlays with explicit roles and verified recovery files."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
from zipfile import ZipFile


MARKERS = {
    "base": "scripts/grpo_mbpp_rollouts.py",
    "phase2": "src/code_watermarking/overnight/__init__.py",
    "phase3": "src/code_watermarking/phase3/__init__.py",
    "recovery": "implementation_manifest.json",
}
ZIP_NAMES = {
    "base": ("LLM_project-main.zip", "LLM_project_Kaggle.zip"),
    "phase2": ("phase2_implementation.zip",),
    "phase3": ("phase3_implementation.zip",),
    "recovery": ("final_implementation_recovery.zip", "adaptive_grpo_training_fix.zip"),
}
REQUIRED_RECOVERY = {
    "scripts/assemble_kaggle_recovery.py",
    "scripts/gpu_worker_preflight.py",
    "scripts/probe_wasi_grader.py",
    "scripts/run_final_experiments.py",
    "src/code_watermarking/final_run/workers.py",
    "src/code_watermarking/overnight/wasi_backend.py",
    "KAGGLE_RECOVERY.md",
    "Kaggle_Final_Recovery.ipynb",
}
SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache", "outputs", ".ipynb_checkpoints"}


def _safe(name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or "\\" in name:
        raise ValueError(f"Unsafe source member: {name}")
    return path


def _dataset_name(path, inputs):
    relative = Path(path).resolve().relative_to(Path(inputs).resolve())
    parts = [part.lower().replace("_", "-") for part in relative.parts]
    return parts


def _role_path(path, role, inputs):
    parts = _dataset_name(path, inputs)
    label = " ".join(parts)
    overlay = any(name in label for name in ("final-recovery", "adaptive-grpo-training-fix"))
    if role == "base":
        return not any(word in label for word in ("phase2", "phase3")) and not overlay
    if role == "phase2":
        return "phase2" in label and not overlay
    if role == "phase3":
        return "phase3" in label and not overlay
    return overlay or "recovery" in label


def _roots_for_marker(inputs, marker):
    marker_path = Path(marker)
    for found in Path(inputs).rglob(marker_path.name):
        if found.is_file() and found.parts[-len(marker_path.parts):] == marker_path.parts:
            yield found.parents[len(marker_path.parts)-1]


def _check_source(path, role):
    path = Path(path).resolve()
    if path.is_dir():
        if not (path / MARKERS[role]).is_file():
            raise ValueError(f"{role} source missing {MARKERS[role]}: {path}")
    elif path.is_file():
        with ZipFile(path) as z:
            names = set(z.namelist())
            if role == "base":
                if not any(name.endswith(MARKERS[role]) for name in names):
                    raise ValueError(f"Base ZIP missing {MARKERS[role]}")
            elif MARKERS[role] not in names:
                raise ValueError(f"{role} ZIP missing {MARKERS[role]}")
    else:
        raise FileNotFoundError(path)
    return path


def select_source(inputs, role, override=None):
    """Prefer one extracted role dataset, then one role ZIP; reject ambiguity."""
    if role not in MARKERS:
        raise ValueError(f"Unknown source role: {role}")
    if override is not None:
        return _check_source(override, role)
    inputs = Path(inputs).resolve()
    roots = {root.resolve() for root in _roots_for_marker(inputs, MARKERS[role])
             if _role_path(root, role, inputs)}
    if len(roots) > 1:
        raise ValueError(f"Ambiguous extracted {role} sources: {sorted(map(str, roots))}")
    if roots:
        return _check_source(next(iter(roots)), role)
    zips = {path.resolve() for name in ZIP_NAMES[role] for path in inputs.rglob(name)
            if _role_path(path, role, inputs)}
    if len(zips) != 1:
        raise ValueError(f"Expected one {role} input, found {sorted(map(str, zips))}")
    return _check_source(next(iter(zips)), role)


def _zip_members(path):
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate source ZIP members: {path}")
        for info in archive.infolist():
            _safe(info.filename)
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f"Source ZIP symlink rejected: {info.filename}")
        return {name: archive.read(name) for name in names if not name.endswith("/")}


def _directory_members(path):
    result = {}
    for file in Path(path).rglob("*"):
        if not file.is_file() or any(part in SKIP_DIRS for part in file.relative_to(path).parts):
            continue
        if file.is_symlink():
            raise ValueError(f"Source symlink rejected: {file}")
        name = file.relative_to(path).as_posix()
        _safe(name)
        result[name] = file.read_bytes()
    return result


def members(source):
    return _directory_members(source) if Path(source).is_dir() else _zip_members(source)


def _write_members(values, target):
    target = Path(target).resolve()
    target.mkdir(parents=True, exist_ok=True)
    for name, raw in values.items():
        destination = target.joinpath(*_safe(name).parts)
        if not destination.resolve().is_relative_to(target):
            raise ValueError(f"Source escapes destination: {name}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)


def verified_recovery(source):
    values = members(source)
    if "implementation_manifest.json" not in values:
        raise ValueError("Recovery implementation manifest missing")
    manifest = json.loads(values["implementation_manifest.json"])
    if not REQUIRED_RECOVERY.issubset(manifest):
        raise ValueError(f"Recovery files missing: {sorted(REQUIRED_RECOVERY-set(manifest))}")
    if Path(source).is_file() and set(values) != set(manifest) | {"implementation_manifest.json"}:
        raise ValueError("Recovery ZIP members differ from manifest")
    verified = {}
    for name, meta in manifest.items():
        _safe(name)
        raw = values.get(name)
        if raw is None or len(raw) != meta["bytes"] or hashlib.sha256(raw).hexdigest() != meta["sha256"]:
            raise ValueError(f"Recovery file hash mismatch: {name}")
        verified[name] = raw
    return verified, manifest


def assemble(inputs, work, *, overrides=None):
    """Overlay base, Phase 2, Phase 3, then verified final recovery."""
    overrides = overrides or {}
    sources = {role: select_source(inputs, role, overrides.get(role))
               for role in ("base", "phase2", "phase3", "recovery")}
    work = Path(work).resolve()
    repo = work / "LLM_project-main"
    base_files = members(sources["base"])
    if sources["base"].is_file():
        prefixes = {name[:-len(MARKERS["base"])] for name in base_files
                    if name.endswith(MARKERS["base"])}
        if len(prefixes) != 1:
            raise ValueError("Ambiguous base ZIP root")
        prefix = next(iter(prefixes))
        base_files = {name[len(prefix):]: raw for name, raw in base_files.items()
                      if name.startswith(prefix)}
    _write_members(base_files, repo)
    for role in ("phase2", "phase3"):
        _write_members(members(sources[role]), repo)
    recovery, manifest = verified_recovery(sources["recovery"])
    _write_members(recovery, repo)
    if not (repo / MARKERS["base"]).is_file() or not (repo / MARKERS["phase2"]).is_file() or not (
            repo / MARKERS["phase3"]).is_file():
        raise ValueError("Assembled source is incomplete")
    for name, meta in manifest.items():
        path = repo.joinpath(*_safe(name).parts)
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError(f"Assembled recovery mismatch: {name}")
    return {"repo": repo, "sources": {role: str(path) for role, path in sources.items()},
            "verified_recovery_files": len(manifest)}


def discover_artifact(inputs, zip_name, marker, override=None):
    if override is not None:
        selected = Path(override).resolve()
    else:
        zips = list(Path(inputs).rglob(zip_name))
        roots = [path.parent for path in Path(inputs).rglob(marker)]
        choices = zips if zips else roots
        if len(choices) != 1:
            raise ValueError(f"Expected one {zip_name} or {marker}; found {choices}")
        selected = choices[0].resolve()
    if not selected.exists():
        raise FileNotFoundError(selected)
    return selected
