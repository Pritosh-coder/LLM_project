"""Verify and restore a failed final run without replacing existing records."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
from zipfile import ZipFile


def restore(archives, output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    counts = {}
    for location in archives:
        with ZipFile(location) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError(f"Duplicate archive members: {location}")
            manifest = json.loads(archive.read("export_manifest.json"))
            if set(names) != set(manifest) | {"export_manifest.json"}:
                raise ValueError(f"Archive member list differs from manifest: {location}")
            for name, meta in manifest.items():
                member = PurePosixPath(name)
                if member.is_absolute() or ".." in member.parts or "\\" in name:
                    raise ValueError(f"Unsafe archive path: {name}")
                info = archive.getinfo(name)
                if stat.S_ISLNK(info.external_attr >> 16):
                    raise ValueError(f"Archive symlink rejected: {name}")
                raw = archive.read(name)
                if len(raw) != meta["bytes"] or hashlib.sha256(raw).hexdigest() != meta["sha256"]:
                    raise ValueError(f"Archive hash mismatch: {name}")
                target = output.joinpath(*member.parts)
                if not target.resolve().is_relative_to(output):
                    raise ValueError(f"Archive escapes output: {name}")
                if target.exists():
                    if target.read_bytes() != raw:
                        raise ValueError(f"Refusing to overwrite differing run artifact: {target}")
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                temp = target.with_name(target.name + ".partial")
                temp.write_bytes(raw)
                temp.replace(target)
            counts[Path(location).name] = len(manifest)
    status_path = output / "stage_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    summary = {
        "verified_members": counts,
        "stages": status.get("stages", {}),
        "benchmark_records": len(list((output / "benchmark/records").glob("*.json"))),
        "pilot_rollouts": len(list((output / "training/rollouts/pilot").rglob("*.npz"))),
        "main_rollouts": len(list((output / "training/rollouts/main").rglob("*.npz"))),
        "training_locked": any((output / "benchmark/records").glob("*.json")),
    }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(restore((args.results, args.checkpoints), args.output), indent=2))


if __name__ == "__main__":
    main()
