"""Build and verify a complete, single-root GitHub-style source release."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
TOP_FILES = {
    '.env.example', '.gitattributes', '.gitignore', 'Makefile', 'README.md',
    'pyproject.toml', 'requirements.txt', 'requirements-kaggle.txt',
    'run_kaggle.py', 'RESEARCH_PROGRESS.md', 'PHASE2_README.md',
    'PHASE3_README.md', 'FINAL_EXPERIMENTS_README.md', 'KAGGLE_TRAINING.md',
}
TOP_DIRS = {
    '.github', 'checkpoints', 'configs', 'data', 'docs', 'experiments',
    'notebooks', 'results', 'scripts', 'src', 'tests', 'third_party',
}
EXCLUDED_DIRS = {
    '.git', '.pytest_cache', '.ruff_cache', '.cache', '.venv', 'venv',
    '__pycache__', '.ipynb_checkpoints', 'build', 'dist', '.kaggle',
    '.huggingface', 'hf_cache',
}
EXCLUDED_SUFFIXES = {'.zip', '.pt', '.pth', '.ckpt', '.safetensors', '.pyc', '.log', '.tmp'}
REQUIRED = {
    'README.md', 'configs/final_8h.yaml', 'scripts/run_final_experiments.py',
    'src/code_watermarking/final_run/workers.py',
    'src/code_watermarking/final_run/scheduler.py',
    'src/code_watermarking/overnight/wasi_backend.py',
    'src/code_watermarking/phase3/evidence.py',
    'tests/test_final_workers.py', 'checkpoints/README.md', 'data/README.md',
}
SECRET_PATTERNS = (
    re.compile(rb'\bhf_[A-Za-z0-9]{25,}\b'),
    re.compile(rb'\bghp_[A-Za-z0-9]{25,}\b'),
    re.compile(rb'"(api_key|access_token)"\s*:\s*"[^"\s]{8,}"', re.I),
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def classify(path: Path) -> str | None:
    rel = path.relative_to(ROOT)
    parts = rel.parts
    if parts[0] == 'outputs':
        return 'generated outputs'
    if parts[0] not in TOP_DIRS and rel.as_posix() not in TOP_FILES:
        return 'not source repository content'
    if any(part in EXCLUDED_DIRS or part.endswith('.egg-info') for part in parts):
        return 'cache, environment, or build metadata'
    if path.is_symlink():
        return 'symlink outside portable source release'
    if path.name == '.env' or (path.name.startswith('.env.') and path.name != '.env.example'):
        return 'local environment or credentials'
    if path.name.lower() in {'kaggle.json', 'credentials.json'}:
        return 'credentials'
    if path.suffix.lower() in EXCLUDED_SUFFIXES or path.name.endswith('.partial'):
        return 'archive, model weight, or temporary artifact'
    if path.stat().st_size > 5_000_000:
        return 'large generated or raw artifact'
    return None


def build(original: Path, target: Path, test_results: Path | None = None) -> dict:
    if not original.is_file():
        raise FileNotFoundError(original)
    included: dict[str, dict] = {}
    excluded: dict[str, str] = {}
    for path in sorted(ROOT.rglob('*')):
        if not path.is_file():
            continue
        name = path.relative_to(ROOT).as_posix()
        reason = classify(path)
        if reason:
            excluded[name] = reason
            continue
        raw = path.read_bytes()
        if any(pattern.search(raw) for pattern in SECRET_PATTERNS):
            raise ValueError(f'Possible credential in source file: {name}')
        included[name] = {'bytes': len(raw), 'sha256': digest(raw)}
    missing = REQUIRED - set(included)
    if missing:
        raise ValueError(f'Required source files absent: {sorted(missing)}')
    import yaml
    from code_watermarking.final_run.preflight import validate_config
    validate_config(yaml.safe_load((ROOT/'configs/final_8h.yaml').read_text(encoding='utf-8')))
    with zipfile.ZipFile(original) as archive:
        roots = {name.split('/')[0] for name in archive.namelist()}
        if roots != {'LLM_project-main'}:
            raise ValueError(f'Unexpected original ZIP root: {sorted(roots)}')
        original_files = {name.removeprefix('LLM_project-main/'):
            digest(archive.read(name)) for name in archive.namelist() if name.startswith(
                'LLM_project-main/') and not name.endswith('/')}
    missing_original = sorted(set(original_files) - set(included))
    if missing_original:
        raise ValueError(f'Original source would be lost: {missing_original}')
    added = sorted(set(included) - set(original_files))
    modified = sorted(name for name in original_files if included[name]['sha256'] != original_files[name])
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + '.partial')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr('LLM_project-main/', b'')
        for name in sorted(included):
            archive.write(ROOT/name, 'LLM_project-main/' + name)
    temporary.replace(target)
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None:
            raise ValueError('Release ZIP CRC failure')
        members = [name for name in archive.namelist() if not name.endswith('/')]
        if len(members) != len(included) or any(
            not name.startswith('LLM_project-main/') or '..' in Path(name).parts for name in members
        ):
            raise ValueError('Release ZIP layout mismatch')
        for name, info in included.items():
            if digest(archive.read('LLM_project-main/' + name)) != info['sha256']:
                raise ValueError(f'Release ZIP hash mismatch: {name}')
        with tempfile.TemporaryDirectory(prefix='watermark_release_verify_') as temporary_dir:
            extracted = Path(temporary_dir)
            archive.extractall(extracted)
            repo = extracted/'LLM_project-main'
            if not all((repo/name).is_file() for name in REQUIRED):
                raise ValueError('Extracted release is missing required files')
            environment = dict(os.environ)
            environment['PYTHONPATH'] = os.pathsep.join((str(repo/'src'), str(repo/'scripts')))
            check = subprocess.run([sys.executable, '-c',
                'from code_watermarking.final_run.workers import InferencePool; '
                'from code_watermarking.final_run.pipeline import run; '
                'from code_watermarking.overnight.wasi_backend import FUEL; '
                'assert FUEL == 5_000_000_000'], cwd=repo, env=environment,
                capture_output=True, text=True, timeout=60)
            if check.returncode:
                raise RuntimeError(f'Extracted source import check failed: {check.stderr[-1000:]}')
    tests = json.loads(test_results.read_text(encoding='utf-8')) if test_results else None
    manifest = {
        'archive': str(target), 'archive_bytes': target.stat().st_size,
        'archive_sha256': digest(target.read_bytes()),
        'original_archive_name': original.name,
        'original_archive_sha256': digest(original.read_bytes()),
        'original_files': len(original_files), 'included_files': included,
        'added_files': added, 'modified_files': modified,
        'unchanged_original_files': len(original_files) - len(modified),
        'intentionally_excluded_files': excluded,
        'test_results': tests,
        'verification': {'zip_crc': 'passed', 'member_sha256': 'passed',
                         'single_root': 'LLM_project-main/',
                         'extracted_required_files': 'passed',
                         'extracted_source_imports': 'passed'},
    }
    (target.parent/'release_manifest.json').write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return {'files': len(included), 'added': len(added), 'modified': len(modified),
            'bytes': target.stat().st_size, 'sha256': manifest['archive_sha256'],
            'manifest': str(target.parent/'release_manifest.json')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--output', type=Path,
                        default=ROOT/'outputs/release/LLM_project-main.zip')
    parser.add_argument('--test-results', type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.original, args.output, args.test_results), indent=2))
