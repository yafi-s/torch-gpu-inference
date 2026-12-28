"""Optional, local cache for the engine's own NVRTC modules.

A digest catches accidental corruption, not malicious modifications. Only
enable this for an explicit directory trusted by the local operator. No
downloaded or shared cache is configured automatically.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import warnings
from collections import Counter
from pathlib import Path

_MAGIC = b"TORCH-GPU-CUBIN\x01"
_MAX = 32 << 20
events = Counter()


def configured():
    folder = os.environ.get("TORCH_GPU_KERNEL_CACHE")
    if not folder:
        return None
    path = Path(folder)
    if not path.is_absolute():
        raise ValueError("TORCH_GPU_KERNEL_CACHE must point to an absolute trusted directory")
    return path


def fingerprint(path, architecture, version, compiler, header):
    """Bind the cache to source, options, driver stack and architecture."""
    metadata = [path.name, architecture, version]
    h = hashlib.sha256(json.dumps(metadata, separators=(",", ":")).encode())
    for source in (path, compiler, header):
        h.update(hashlib.sha256(source.read_bytes()).digest())
    return h.digest()


def pack(key, body):
    return _MAGIC + key + hashlib.sha256(key + body).digest() + body


def unpack(key, data):
    prefix = _MAGIC + key
    if not data.startswith(prefix) or not len(prefix) + 32 < len(data) <= _MAX:
        return None
    body = data[len(prefix) + 32 :]
    if hashlib.sha256(key + body).digest() != data[len(prefix) : len(prefix) + 32]:
        return None
    return body


def cached(root, kernel, key, compile_fn):
    path = root / (kernel + "." + key.hex() + ".cache")
    try:
        with path.open("rb") as f:
            body = unpack(key, f.read(_MAX + 1))
        if body is not None:
            events["hit"] += 1
            return body
        events["invalid"] += 1
        warnings.warn(
            f"Ignoring damaged local CUDA module {path.name}", RuntimeWarning, stacklevel=2
        )
    except FileNotFoundError:
        pass
    except OSError:
        events["read_error"] += 1
    body = compile_fn()
    events["compiled"] += 1
    if len(body) + len(_MAGIC) + 64 > _MAX:
        return body
    try:
        root.mkdir(parents=True, exist_ok=True)
        # Publish a completed file with a hard link, never truncate an entry.
        # A concurrent writer can win. Read-only or non-NTFS caches are optional.
        with tempfile.TemporaryDirectory(prefix=".writing-", dir=root) as name:
            tmp = Path(name) / "module"
            tmp.write_bytes(pack(key, body))
            os.link(tmp, path)
        events["stored"] += 1
    except FileExistsError:
        pass
    except OSError:
        events["write_error"] += 1
    return body
