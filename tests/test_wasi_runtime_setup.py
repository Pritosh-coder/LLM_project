import hashlib
import io
from zipfile import ZipFile

import pytest

from code_watermarking.overnight import wasi_backend


def valid_tree(root, *, wasm=True, lib=True, marker=None):
    root.mkdir(parents=True, exist_ok=True)
    (root / ".verified_archive").write_text((marker or wasi_backend.RUNTIME_SHA) + "\n")
    if wasm:
        (root / "python.wasm").write_bytes(b"synthetic wasm")
    if lib:
        (root / "lib").mkdir()
    return root


def test_existing_verified_runtime_is_reused_without_download(tmp_path, monkeypatch):
    root = valid_tree(tmp_path / "runtime")
    monkeypatch.setenv("WM_WASI_RUNTIME", str(root))
    monkeypatch.setattr(wasi_backend.urllib.request, "urlopen",
                        lambda *a, **k: pytest.fail("downloaded a verified runtime"))
    monkeypatch.setattr(wasi_backend, "load_module", lambda wasm: (None, None))
    assert wasi_backend.prepare() == root / "python.wasm"


def test_original_notebook_runtime_is_preferred(tmp_path):
    inputs = tmp_path / "input"
    preferred = valid_tree(inputs / "notebooks/team/notebookf71f7cba1b/wm_wasi_runtime")
    valid_tree(inputs / "datasets/team/another-runtime")
    assert wasi_backend.find_verified_runtime(inputs) == preferred


@pytest.mark.parametrize("missing", ["marker", "wasm", "lib"])
def test_incomplete_runtime_fails_closed(tmp_path, missing):
    root = valid_tree(tmp_path / "runtime", wasm=missing != "wasm",
                      lib=missing != "lib", marker="bad" if missing == "marker" else None)
    with pytest.raises(RuntimeError):
        wasi_backend.locate_runtime(root)


def test_invalid_attached_marker_is_rejected(tmp_path):
    inputs = tmp_path / "input"
    valid_tree(inputs / "bad", marker="wrong")
    with pytest.raises(RuntimeError, match="Missing verified WASI runtime"):
        wasi_backend.find_verified_runtime(inputs)


def test_empty_directory_can_be_prepared_without_deleting_other_files(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("python.wasm", b"synthetic wasm")
        archive.writestr("lib/stdlib.txt", b"library")
    raw = buffer.getvalue()
    root = tmp_path / "runtime"
    root.mkdir()
    monkeypatch.setenv("WM_WASI_RUNTIME", str(root))
    monkeypatch.setattr(wasi_backend, "RUNTIME_SHA", hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(wasi_backend.urllib.request, "urlopen",
                        lambda *a, **k: io.BytesIO(raw))
    monkeypatch.setattr(wasi_backend, "load_module", lambda wasm: (None, None))
    assert wasi_backend.prepare() == root / "python.wasm"
    assert (root / ".verified_archive").read_text().strip() == wasi_backend.RUNTIME_SHA
    (root / "unrelated.txt").write_text("keep")
    (root / ".verified_archive").unlink()
    with pytest.raises(RuntimeError, match="Missing verified WASI runtime"):
        wasi_backend.prepare()
    assert (root / "unrelated.txt").read_text() == "keep"
