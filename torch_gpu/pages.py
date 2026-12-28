"""Single-driver binding to KV-Weave's Rust page manager. No tensor dependency."""

from __future__ import annotations

import ctypes as C
import operator
import os
import sys
import weakref
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class Lease:
    id: int
    pages: list[int]
    reused: int


_STATES = ("free", "cached", "private", "shared", "active")
_FIELDS = ("pages", "busy", "idle", "free", "evictions", "hits", "reused", "active", "cached")
_SIZE_MAX = C.c_size_t(-1).value


class _Stats(C.Structure):
    _fields_ = [(name, C.c_uint64) for name in _FIELDS]


class _Reply(C.Structure):
    _fields_ = [
        ("id", C.c_uint64),
        ("reused", C.c_size_t),
        ("extra", C.c_size_t),
        ("fits", C.c_uint8),
    ]


@lru_cache(maxsize=1)
def _library():
    filename = {"win32": "kv_weave.dll", "darwin": "libkv_weave.dylib"}.get(
        sys.platform, "libkv_weave.so"
    )
    root = Path(__file__).resolve().parents[1]
    target = Path(os.environ.get("CARGO_TARGET_DIR", root / "target"))
    bundled = Path(__file__).with_name(filename)
    path = bundled if bundled.is_file() else target / "release" / filename
    u, z, p = C.c_uint64, C.c_size_t, C.c_void_p
    signatures = {
        "new": ([z, z, C.c_uint8], u),
        "drop": ([u], C.c_int),
        "request": ([u, C.c_char_p, z, p, z, z, p, z, C.POINTER(_Reply)], C.c_int),
        "extend": ([u, u, z, p, z, C.POINTER(C.c_uint8)], C.c_int),
        "publish": ([u, u], C.c_int),
        "release": ([u, u], C.c_int),
        "clear": ([u], C.c_int),
        "stats": ([u, C.POINTER(_Stats)], C.c_int),
        "snapshot": ([u, p, z], C.c_int),
    }
    try:
        lib = C.CDLL(str(path))
        for name, (args, result) in signatures.items():
            fn = getattr(lib, "kw_gpu_" + name)
            fn.argtypes, fn.restype = args, result
    except (OSError, AttributeError) as exc:
        raise RuntimeError(
            f"Cannot load {path}. Run cargo build --locked --release in {root}."
        ) from exc
    return lib


def _integer(value, low, high, label):
    if isinstance(value, bool):
        raise TypeError(f"{label} must be an integer")
    value = operator.index(value)
    if not low <= value <= high:
        raise ValueError(f"{label} must be in [{low}, {high}]")
    return value


def _check(code):
    if code:
        message = {
            -1: "closed or invalid page pool",
            -2: "invalid lease",
            -3: "cannot clear a pool with active leases",
            -4: "invalid page pool arguments",
            -5: "native panic invalidated page pool",
        }.get(code, f"page pool error {code}")
        raise RuntimeError(message)


class PagePool:
    """One model/configuration per pool. Release after the last GPU read."""

    def __init__(self, pages: int, page_size: int, sharing: bool = True):
        self.pages = _integer(pages, 1, 1 << 17, "pages")
        self.page_size = _integer(page_size, 1, 1024, "page_size")
        if not isinstance(sharing, bool):
            raise TypeError("sharing must be boolean")
        self.sharing = sharing
        self._leases: dict[int, Lease] = {}
        self._lib = _library()
        self._handle = self._lib.kw_gpu_new(self.pages, self.page_size, sharing)
        if not self._handle:
            raise ValueError("invalid page pool configuration")
        self._drop = weakref.finalize(self, self._lib.kw_gpu_drop, self._handle)

    def _request(self, tenant, tokens, total, reserve):
        if not isinstance(tenant, str):
            raise TypeError("tenant must be a string")
        name = tenant.encode("utf-8")
        if not 1 <= len(name) <= 256:
            raise ValueError("tenant must contain 1 to 256 UTF-8 bytes")
        if not tokens:
            raise ValueError("empty prompt")
        total = _integer(total, len(tokens), _SIZE_MAX, "total")
        # ctypes alone silently wraps negative or oversized IDs onto other keys.
        # Even a too-large request gets an exact probe. A match can never
        # exceed the physical arena, plus one trailing token excluded by Rust.
        length = min(len(tokens), self.pages * self.page_size + 1)
        ids = (C.c_uint32 * length)()
        for i, token in enumerate(tokens):
            token = _integer(token, 0, 2**32 - 1, "token")
            if i < length:
                ids[i] = token
        count = (total + self.page_size - 1) // self.page_size
        if count > self.pages:
            count = 0
        table = (C.c_uint32 * count)() if reserve else None
        out = _Reply()
        _check(
            self._lib.kw_gpu_request(
                self._handle,
                name,
                len(name),
                ids,
                len(ids),
                total,
                table,
                count,
                C.byref(out),
            )
        )
        if not reserve:
            return {"reused": out.reused, "extra": out.extra, "fits": bool(out.fits)}
        if not out.fits:
            return None
        try:
            lease = Lease(out.id, list(table), out.reused)
            self._leases[lease.id] = lease
            return lease
        except BaseException:
            self._lib.kw_gpu_release(self._handle, out.id)
            raise

    def probe(self, tenant: str, tokens: list[int], total: int) -> dict:
        return self._request(tenant, tokens, total, False)

    def reserve(self, tenant: str, tokens: list[int], total: int) -> Lease | None:
        return self._request(tenant, tokens, total, True)

    def _validate(self, lease):
        if not isinstance(lease, Lease) or self._leases.get(lease.id) is not lease:
            raise ValueError("foreign or released lease")

    def extend(self, lease: Lease, additional_pages: int) -> bool:
        """Append private pages in place, returning False on capacity refusal."""
        self._validate(lease)
        count = _integer(additional_pages, 0, _SIZE_MAX, "additional_pages")
        if count == 0:
            return True
        if count > self.pages:
            return False
        table = (C.c_uint32 * count)()
        fits = C.c_uint8()
        _check(self._lib.kw_gpu_extend(self._handle, lease.id, count, table, count, C.byref(fits)))
        if not fits.value:
            return False
        lease.pages.extend(table[:])
        return True

    def publish(self, lease: Lease) -> None:
        """Expose full prompt blocks after successful prefill. Idempotent."""
        self._validate(lease)
        _check(self._lib.kw_gpu_publish(self._handle, lease.id))

    def release(self, lease: Lease) -> None:
        self._validate(lease)
        _check(self._lib.kw_gpu_release(self._handle, lease.id))
        del self._leases[lease.id]

    def stats(self) -> dict[str, int]:
        out = _Stats()
        _check(self._lib.kw_gpu_stats(self._handle, C.byref(out)))
        return {name: getattr(out, name) for name in _FIELDS}

    def snapshot(self) -> list[str]:
        out = (C.c_uint8 * self.pages)()
        _check(self._lib.kw_gpu_snapshot(self._handle, out, self.pages))
        return [_STATES[n] for n in out]

    def clear(self) -> None:
        _check(self._lib.kw_gpu_clear(self._handle))

    def close(self) -> None:
        """Tear down the entire arena. All outstanding leases become invalid."""
        if self._handle:
            self._handle = 0
            self._leases.clear()
            _check(self._drop())

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
