"""Stream-verify the overnight archive and safely compare the small GRPO states."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import pickletools
import struct
import zipfile

DEFAULT_ARCHIVE = Path.home() / 'Downloads' / 'watermark_checkpoints.zip'


class _Slice(io.RawIOBase):
    def __init__(self, file, offset, length):
        self.file, self.offset, self.length, self.position = file, offset, length, 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position
    def seek(self, offset, whence=0):
        new = offset if whence == 0 else self.position + offset if whence == 1 else self.length + offset
        if not 0 <= new <= self.length: raise ValueError('Seek outside checkpoint')
        self.position = new
        return new
    def read(self, size=-1):
        count = self.length - self.position if size < 0 else min(size, self.length - self.position)
        self.file.seek(self.offset + self.position)
        data = self.file.read(count)
        self.position += len(data)
        return data


def _safe_scalar_metadata(archive_path, info):
    """Read only the nested PyTorch pickle opcodes, never execute pickle."""
    if info.compress_type != zipfile.ZIP_STORED:
        return {'status': 'compressed_outer_entry'}
    with open(archive_path, 'rb') as source:
        source.seek(info.header_offset)
        header = source.read(30)
        if len(header) != 30 or header[:4] != b'PK\x03\x04':
            raise ValueError('Invalid outer ZIP member header')
        name_len, extra_len = struct.unpack_from('<HH', header, 26)
        offset = info.header_offset + 30 + name_len + extra_len
        with zipfile.ZipFile(_Slice(source, offset, info.file_size)) as inner:
            candidates = [n for n in inner.namelist() if n.endswith('/data.pkl')]
            if len(candidates) != 1:
                return {'status': 'missing_or_ambiguous_pickle_metadata'}
            payload = inner.read(candidates[0])
    if len(payload) > 20_000_000:
        raise ValueError('Unexpectedly large checkpoint metadata')
    ops = list(pickletools.genops(payload))
    result = {'status': 'static_opcode_scan'}
    for index, (opcode, value, _) in enumerate(ops[:-1]):
        if opcode.name in ('SHORT_BINUNICODE', 'BINUNICODE', 'UNICODE') and value in ('epoch','done','cursor'):
            next_index = index + 1
            while next_index < len(ops) and ops[next_index][0].name in ('MEMOIZE','BINPUT','LONG_BINPUT'):
                next_index += 1
            following = ops[next_index]
            if following[0].name in ('BININT', 'BININT1', 'BININT2', 'NEWTRUE', 'NEWFALSE'):
                result[value] = following[1] if following[0].name.startswith('BININT') else following[0].name == 'NEWTRUE'
    return result


def _json(archive: zipfile.ZipFile, name: str):
    return json.loads(archive.read(name))


def audit(path: Path, *, verify_large: bool = True) -> dict:
    import torch

    report: dict = {"archive": str(path), "status": "ok", "checkpoints": {}, "issues": []}
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        if any(Path(n).is_absolute() or ".." in Path(n).parts for n in names):
            raise ValueError("Archive contains an unsafe path")
        manifest = _json(archive, "checkpoint_manifest.json")
        config = _json(archive, "configs/run_config.json")
        report["run_fingerprint"] = config["fingerprint"]
        report["model"] = _json(archive, "manifests/model.json")
        dataset = _json(archive, "manifests/dataset.json")
        report["dataset"] = {"revision": dataset["revision"], "tasks": len(dataset["tasks"])}
        report["sft_history"] = _json(archive, "validation/sft_metrics.json")
        report["policy_selection_history"] = [json.loads(line) for line in archive.read("validation/policy_selection.jsonl").splitlines()]
        states = {}
        for name, expected in manifest.items():
            if name not in names:
                report["issues"].append(f"missing {name}")
                continue
            info = archive.getinfo(name)
            is_large = info.file_size > 100_000_000
            entry = {"bytes": info.file_size, "expected_sha256": expected}
            sidecar = name.removesuffix(".pt") + ".sha.json"
            if sidecar in names:
                entry["sidecar_matches_manifest"] = _json(archive, sidecar).get("sha256") == expected
                if not entry["sidecar_matches_manifest"]:
                    report["issues"].append(f"sidecar hash mismatch: {name}")
            if verify_large or not is_large:
                digest = hashlib.sha256()
                with archive.open(name) as stream:
                    for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                        digest.update(block)
                entry["sha256_matches"] = digest.hexdigest() == expected
                if not entry["sha256_matches"]:
                    report["issues"].append(f"checkpoint hash mismatch: {name}")
            else:
                entry["sha256_matches"] = None
            if name.startswith("checkpoints/grpo/") and entry["sha256_matches"]:
                state = torch.load(io.BytesIO(archive.read(name)), map_location="cpu", weights_only=True)
                if state.get("fingerprint") != config["fingerprint"]:
                    report["issues"].append(f"fingerprint mismatch: {name}")
                model_state=state.get('model',{})
                if set(model_state)!={'weight','bias'} or tuple(model_state['weight'].shape)!=(1,2240) or tuple(model_state['bias'].shape)!=(1,):
                    report['issues'].append(f'incompatible policy tensor shapes: {name}')
                elif not all(torch.isfinite(v).all() for v in model_state.values()):
                    report['issues'].append(f'nonfinite policy parameters: {name}')
                entry["cursor"] = state.get("cursor")
                entry["completed_optimizer_updates"] = sum(x.get("steps", 0) for x in state.get("history", []))
                entry["selection_reward"] = state.get("selection_reward")
                if not any(name in issue for issue in report['issues']):
                    states[name.split("/")[2]] = model_state
            elif name.startswith("checkpoints/sft/"):
                entry["completed_epochs_from_log"] = len(report["sft_history"])
                entry['static_metadata'] = _safe_scalar_metadata(path, info)
            report["checkpoints"][name] = entry
        if "latest" in states:
            zero = {key: torch.zeros_like(value) for key, value in states["latest"].items()}
            states = {"initial": zero, **states}
        def flat(value):
            return torch.cat([v.detach().float().reshape(-1) for v in value.values()])
        report["policy_parameter_norms"] = {name: float(torch.linalg.vector_norm(flat(state))) for name, state in states.items()}
        report["policy_comparisons"] = {}
        for left, right in (("initial", "best"), ("initial", "latest"), ("best", "latest")):
            if left not in states or right not in states:
                continue
            a, b = flat(states[left]), flat(states[right])
            denom = float(torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b))
            report["policy_comparisons"][f"{left}_vs_{right}"] = {
                "max_abs_difference": float((a - b).abs().max()),
                "l2_difference": float(torch.linalg.vector_norm(a - b)),
                "cosine_similarity": float(torch.dot(a, b) / denom) if denom else None,
            }
        if report["model"].get("model") != "infly/OpenCoder-1.5B-Instruct":
            report["issues"].append("unexpected base model")
        if report["dataset"]["revision"] != "4bb6404fdc6cacfda99d4ac4205087b89d32030c":
            report["issues"].append("unexpected MBPP revision")
    if report["issues"]:
        report["status"] = "failed"
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=Path("outputs/phase2/checkpoint_audit.json"))
    parser.add_argument("--skip-large-hashes", action="store_true")
    args = parser.parse_args()
    result = audit(args.archive, verify_large=not args.skip_large_hashes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": result["status"], "issues": result["issues"], "policy_comparisons": result["policy_comparisons"]}, indent=2))
    if result["issues"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
