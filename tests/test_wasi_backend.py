from pathlib import Path
from code_watermarking.overnight.grading import Grader
from code_watermarking.overnight import wasi_backend
from code_watermarking.utils import humaneval_worker


def test_wasi_dispatch_and_guest_codec(monkeypatch):
    monkeypatch.setenv('WM_GRADER_BACKEND', 'wasi')
    monkeypatch.setenv('HF_TOKEN', 'not-for-guest')
    grader = Grader()
    assert grader.backend == 'wasi'
    assert 'HF_TOKEN' not in grader.env()
    assert '--guest' in grader.command('print(1)')
    program = wasi_backend.worker_program(Path(humaneval_worker.__file__).read_text())
    compile(program, '<wasi guest>', 'exec')
    assert 'import resource' not in program
    assert 'decode_message' in program


def test_missing_runtime_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setenv('WM_GRADER_BACKEND', 'wasi')
    monkeypatch.setenv('WM_WASI_RUNTIME', str(tmp_path))
    grader = Grader()
    grader.ready = True
    assert grader.probe() is False
    assert not grader.ready
    assert 'Missing verified WASI runtime' in grader.reason
    assert grader.grade({'task_id': 1, 'host_tests': 'dummy'}, 'def f(): pass') is None
