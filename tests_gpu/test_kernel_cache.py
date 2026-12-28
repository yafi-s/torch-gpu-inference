"""Exercise local compile-cache integrity and publication without a CUDA import."""

import hashlib
from concurrent.futures import ThreadPoolExecutor

import pytest

from torch_gpu import kernel_cache as kc


def test_explicit_folder_only(monkeypatch, tmp_path):
    monkeypatch.delenv("TORCH_GPU_KERNEL_CACHE", raising=False)
    assert kc.configured() is None
    monkeypatch.setenv("TORCH_GPU_KERNEL_CACHE", "local")
    with pytest.raises(ValueError, match="absolute"):
        kc.configured()
    monkeypatch.setenv("TORCH_GPU_KERNEL_CACHE", str(tmp_path))
    assert kc.configured() == tmp_path


def test_compile_once_and_reject_damaged_entries(tmp_path):
    key = hashlib.sha256(b"test").digest()
    body = b"sample cubin content"
    invocations = []

    def compile_fn():
        invocations.append(1)
        return body

    assert kc.cached(tmp_path, "example", key, compile_fn) == body
    assert kc.cached(tmp_path, "example", key, compile_fn) == body
    assert len(invocations) == 1
    (path,) = list(tmp_path.glob("*.cache"))
    data = path.read_bytes()
    assert kc.unpack(key, data) == body
    assert kc.unpack(b"x" * 32, data) is None
    assert kc.unpack(key, data[:-1]) is None
    path.write_bytes(data[:-3])
    with pytest.warns(RuntimeWarning, match="damaged"):
        assert kc.cached(tmp_path, "example", key, compile_fn) == body
    assert len(invocations) == 2
    assert path.read_bytes() == data[:-3]


def test_fingerprint_covers_options_header_and_gpu(tmp_path):
    files = [tmp_path / name for name in ("test.cu", "compiler", "header")]
    for p in files:
        p.write_bytes(b"v1")

    def key(arch=(8, 6), runtime="12.8"):
        return kc.fingerprint(files[0], arch, runtime, *files[1:])

    first = key()
    assert first != key((8, 0)) and first != key(runtime="13.2")
    for path in files:
        path.write_bytes(b"v2")
        assert first != key()
        path.write_bytes(b"v1")


def test_concurrent_publish(tmp_path):
    key = b"x" * 32

    def call(_):
        return kc.cached(tmp_path, "example", key, lambda: b"complete file")

    with ThreadPoolExecutor(2) as executor:
        assert list(executor.map(call, range(6))) == [b"complete file"] * 6
    (path,) = list(tmp_path.iterdir())
    assert kc.unpack(key, path.read_bytes()) == b"complete file"
