"""Experimental WASI candidate runtime; no host namespace privileges required.

Only the dedicated, hash-pinned CPython runtime tree is mounted into the guest.
The trusted host retains the benchmark assertions and verdicts.
"""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import urllib.request
import zipfile

RUNTIME_URL = 'https://github.com/brettcannon/cpython-wasi-build/releases/download/v3.13.15/python-3.13.15-wasi_sdk-24.zip'
RUNTIME_SHA = '67e1c32a85d5e0600c0939f5fd4023ca0127f1a9e81f5499697467bda67af78d'
WASMTIME_VERSION = '51.0.0'
MEMORY = 256 * 1024**2
FUEL = 5_000_000_000


def runtime_path():
    return Path(os.environ.get('WM_WASI_RUNTIME', '/kaggle/working/wm_wasi_runtime')).resolve()


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def locate_runtime(root):
    root = Path(root)
    if root.is_symlink():
        raise RuntimeError('WASI runtime symlink is not allowed')
    marker = root / '.verified_archive'
    if marker.is_symlink() or not marker.is_file() or marker.read_text().strip() != RUNTIME_SHA:
        raise RuntimeError('Missing verified WASI runtime; run --prepare first')
    matches = list(root.rglob('python.wasm'))
    if len(matches) != 1:
        raise RuntimeError(f'Expected one python.wasm, found {len(matches)}')
    wasm = matches[0]
    if wasm.is_symlink() or (wasm.parent / 'lib').is_symlink() or not (wasm.parent / 'lib').is_dir():
        raise RuntimeError('Unexpected CPython WASI release layout')
    return wasm


def find_verified_runtime(inputs, override=None):
    """Select a verified attached runtime, preferring the original notebook output."""
    if override is not None:
        selected = Path(override)
        locate_runtime(selected)
        return selected.resolve()
    candidates = sorted({marker.parent.resolve() for marker in Path(inputs).rglob('.verified_archive')})
    valid = []
    for candidate in candidates:
        locate_runtime(candidate)  # Invalid attached markers fail closed.
        valid.append(candidate)
    preferred = [path for path in valid if 'notebookf71f7cba1b' in str(path).lower()]
    selected = preferred if preferred else valid
    if len(selected) > 1:
        raise RuntimeError(f'Ambiguous verified WASI runtimes: {selected}')
    return selected[0] if selected else None


def prepare():
    root = runtime_path()
    root.parent.mkdir(parents=True, exist_ok=True)
    if root.is_symlink():
        raise RuntimeError('WASI runtime symlink is not allowed')
    if root.exists() and root.is_dir() and not any(root.iterdir()):
        # Remove only an empty directory. A nonempty unverified tree is never replaced.
        root.rmdir()
    if not root.exists():
        with tempfile.TemporaryDirectory(dir=root.parent, prefix='wm-wasi-install-') as tmp:
            tmp = Path(tmp)
            archive = tmp / 'runtime.zip'
            with urllib.request.urlopen(RUNTIME_URL, timeout=120) as response, archive.open('wb') as f:
                shutil.copyfileobj(response, f)
            if digest(archive) != RUNTIME_SHA:
                raise RuntimeError('CPython WASI release hash mismatch')
            dest = tmp / 'runtime'
            dest.mkdir()
            with zipfile.ZipFile(archive) as z:
                for info in z.infolist():
                    p = Path(info.filename)
                    if p.is_absolute() or '..' in p.parts or stat.S_ISLNK(info.external_attr >> 16):
                        raise RuntimeError('Unexpected archive path or symlink')
                z.extractall(dest)
            (dest / '.verified_archive').write_text(RUNTIME_SHA + '\n')
            locate_runtime(dest)
            dest.rename(root)
    wasm = locate_runtime(root)
    # Warm Wasmtime's trusted compilation cache before timed worker exchanges.
    engine, module = load_module(wasm)
    print('WASI runtime ready:', wasm, flush=True)
    print('CPython archive SHA256:', RUNTIME_SHA, flush=True)
    return wasm


def load_module(wasm):
    import importlib.metadata as md
    import wasmtime as w
    if md.version('wasmtime') != WASMTIME_VERSION:
        raise RuntimeError(f'Expected wasmtime=={WASMTIME_VERSION}')
    config = w.Config()
    config.consume_fuel = True
    config.wasm_threads = False
    config.cache = True
    engine = w.Engine(config)
    return engine, w.Module.from_file(engine, str(wasm))


def run_guest(program, root):
    import wasmtime as w
    wasm = locate_runtime(root)
    engine, module = load_module(wasm)
    store = w.Store(engine)
    store.set_fuel(FUEL)
    store.set_limits(memory_size=MEMORY, instances=1, memories=1)
    wasi = w.WasiConfig()
    wasi.argv = ['/python.wasm', '-B', '-s', '-u', '-c', program]
    wasi.env = [('PYTHONHOME', '/'), ('PYTHONHASHSEED', '0')]
    # Only these standard streams are inherited. No sockets, host environment,
    # checkpoint paths, host working directory or host Python are mounted.
    wasi.inherit_stdin()
    wasi.inherit_stdout()
    wasi.inherit_stderr()
    wasi.preopen_dir(str(wasm.parent), '/', fs_mutable=False)
    store.set_wasi(wasi)
    linker = w.Linker(engine)
    linker.define_wasi()
    instance = linker.instantiate(store, module)
    instance.exports(store)['_start'](store)


def worker_program(codec):
    """Use the existing data-only wire format without Unix-specific resource calls."""
    return codec.split('\ndef main():', 1)[0] + '''
class _Discard:
    def write(self, text): return len(text)
    def flush(self): pass

requests = sys.stdin.buffer
replies = sys.stdout.buffer
sys.stdout = _Discard()
sys.stderr = _Discard()
request_id, (source, entry_point) = decode_message(requests.readline(MAX_MESSAGE_BYTES + 1))
namespace = {"__name__": "__candidate__"}
exec(compile(source, "<candidate>", "exec"), namespace)
candidate = namespace[entry_point]
replies.write(encode_message((request_id, "ready")))
replies.flush()
while frame := requests.readline(MAX_MESSAGE_BYTES + 1):
    request_id, (args, kwargs) = decode_message(frame)
    replies.write(encode_message((request_id, candidate(*args, **kwargs))))
    replies.flush()
'''


def command(program):
    return [sys.executable, '-I', str(Path(__file__).resolve()), '--guest', program, '--root', str(runtime_path())]


def probe(grader):
    """Smoke-test real execution and basic isolation; not a security audit."""
    from code_watermarking.utils.humaneval_transport import CandidateTransportError
    locate_runtime(runtime_path())
    tests = 'def check(f):\n    assert f(1)==2\n'
    def good(source):
        return grader.raw_grade(source, tests, 'f')
    def bad(source):
        try:
            return not good(source)
        except CandidateTransportError:
            return True
    if not good('import math\ndef f(x): return x+int(math.sqrt(1))'):
        raise RuntimeError('WASI canonical function probe failed')
    with tempfile.TemporaryDirectory(prefix='wm-wasi-probe-') as tmp:
        sentinel = Path(tmp) / 'private'
        sentinel.write_text('private')
        source = f'''import os
import sys
def f(x):
    if sys.platform != 'wasi': return -1
    if any(k in os.environ for k in ('HF_TOKEN','KAGGLE_KEY','KAGGLE_API_TOKEN','HOME')): return -1
    if os.path.exists({str(sentinel)!r}) or os.path.exists('/kaggle/working') or os.path.exists('/proc/self/environ'): return -1
    try:
        open('/wm-probe-write', 'w').close()
        return -1
    except OSError: pass
    try:
        import socket
        s = socket.socket()
        s.close()
        return -1
    except (ImportError, OSError, NotImplementedError): pass
    return x+1
'''
        if not good(source):
            raise RuntimeError('WASI guest filesystem, environment or socket probe failed')
    for source in [
        'def f(x): return x',
        'def f(x): raise SystemExit(0)',
        'def f(x):\n    while True: pass',
        'def f(x): raise RuntimeError()',
        'def f(x):\n    a=bytearray(400*1024**2)\n    return 2',
        'def f(x):\n    import sys\n    sys.__stdout__.write("bad frame\\n")\n    sys.__stdout__.flush()\n    return 2',
    ]:
        if not bad(source):
            raise RuntimeError('WASI negative behavior probe unexpectedly passed')
    if not grader.health():
        raise RuntimeError('WASI post-probe health failed')
    return 'WASI canonical, isolation and negative-behavior probes passed; experimental, not an independent security audit'


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--guest')
    p.add_argument('--root', type=Path)
    a = p.parse_args()
    if a.prepare:
        prepare()
    elif a.guest is not None and a.root is not None:
        run_guest(a.guest, a.root)
    else:
        p.error('Use --prepare or --guest with --root')
