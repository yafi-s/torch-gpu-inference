"""A bounded second tier for cold, immutable prefixes, using the Rust radix tree."""

from __future__ import annotations

import ctypes as c
import time
from collections import Counter, OrderedDict

import torch

from .cuda import _backend, _check, module
from .pages import PagePool


class PageTransfer:
    """Move physical pages directly to a CUDA-mapped host buffer.

    The engine is single-stream. Synchronizing at publication and restore is
    deliberate: a host slot must never be overwritten while a copy can read it.
    """

    def __init__(self, kv, mib):
        if type(mib) is not int or not 1 <= mib <= 2048 or mib & (mib - 1):
            raise ValueError("host cache MiB must be a power of two between 1 and 2048")
        self.kv = kv
        self.page_bytes = kv.nbytes // kv.pages
        self.mapped_bytes = mib << 20
        self.capacity = min(1 << 17, self.mapped_bytes // self.page_bytes)
        if self.capacity < 3:
            raise ValueError("host cache cannot fit two data pages and the terminal reservation")
        self.mod = module("archive.cu")
        self.storage = torch.empty(
            self.mapped_bytes, dtype=torch.uint8, device="cpu", pin_memory=True
        )
        self.ptr = c.c_uint64()
        driver, _ = _backend()
        _check(
            driver.cuMemHostGetDevicePointer_v2(
                c.byref(self.ptr), c.c_void_p(self.storage.data_ptr()), 0
            ),
            "map host cache",
        )
        self.regions = []
        cursor = self.ptr.value
        for part in getattr(kv, "regions", (kv,)):
            payload = part.k[0, 0].nbytes // 16
            scale = part.k_scale[0, 0].nbytes // 16 if part.k_scale is not None else 0
            span = 2 * (payload + scale) * 16 * part.layers
            if span * part.pages != part.nbytes or part.layers > 65535 or part.pages != kv.pages:
                raise ValueError("unsupported regional page layout")
            self.regions.append((part, payload, scale, c.c_uint64(cursor)))
            cursor += self.capacity * span
        if (
            cursor != self.ptr.value + self.capacity * self.page_bytes
            or cursor > self.ptr.value + self.mapped_bytes
        ):
            raise ValueError("archive layout mismatch")

    def move(self, gpu, cpu, *, recall):
        if not len(gpu) or len(gpu) != len(cpu) or len(gpu) > 65535:
            raise ValueError("invalid transfer length")
        if (
            len(set(gpu)) != len(gpu)
            or len(set(cpu)) != len(cpu)
            or min(gpu) < 0
            or max(gpu) >= self.kv.pages
            or min(cpu) < 0
            or max(cpu) >= self.capacity
        ):
            raise ValueError("invalid page transfer")
        kv = self.kv
        started = time.perf_counter()
        pairs = torch.tensor(list(zip(gpu, cpu)), device=kv.device, dtype=torch.int32)
        for part, payload, scale, ptr in self.regions:
            self.mod.launch(
                "recall" if recall else "save_pages",
                ((2 * (payload + scale) + 127) // 128, len(gpu), part.layers),
                (128, 1, 1),
                (
                    part.k,
                    part.v,
                    part.k_scale,
                    part.v_scale,
                    ptr,
                    pairs,
                    part.layers,
                    part.pages,
                    self.capacity,
                    payload,
                    scale,
                ),
            )
        torch.cuda.current_stream(kv.device).synchronize()
        return (time.perf_counter() - started) * 1000


class Archive:
    """Admission-controlled write-through cache, replicated across two tiers.

    A complete-page key has one extra lookup token appended to it. This uses
    the same last-token-exclusion rule as the GPU pool. That extra slot is
    never published or copied. Host membership is exact and tenant scoped.
    """

    def __init__(self, transfer, page_size, *, mode="adaptive", minimum=64):
        if mode not in ("adaptive", "always"):
            raise ValueError("unknown archive policy")
        self.io = transfer
        self.size = page_size
        self.mode = mode
        self.minimum = minimum
        self.pool = PagePool(transfer.capacity, page_size)
        self.max_prefix = (transfer.capacity - 1) * page_size
        self.seen = OrderedDict()
        self.metrics = Counter()
        # Priors are conservative transport estimates, not reported bandwidth.
        self.ms_per_page = {k: transfer.page_bytes / 8e6 for k in ("save", "recall")}

    def _move(self, gpu, cpu, kind):
        cost = self.io.move(gpu, cpu, recall=kind == "recall")
        self.metrics[kind + "_ms"] += cost
        self.metrics[kind + "_pages"] += len(gpu)
        self.metrics[kind + "_count"] += 1
        self.ms_per_page[kind] = 0.8 * self.ms_per_page[kind] + 0.2 * cost / len(gpu)

    def _guard(self, tenant, tokens, n):
        keys = tokens[:n] + [0]
        lease = self.pool.reserve(tenant, keys, n + 1)
        if lease is None:
            raise RuntimeError("host capacity calculation did not match Rust reservation")
        return lease

    def recall(self, tenant, tokens, lease, compute_ms):
        """Fill only GPU-private pages, never overwrite an already pinned hit."""
        available = min(self.max_prefix, len(tokens) - 1)
        n = (available // self.size) * self.size
        if n <= lease.reused or n < self.minimum:
            return 0
        length = self.pool.probe(tenant, tokens[:n] + [0], n + 1)["reused"]
        count = length - lease.reused
        if count <= 0:
            return 0
        self.metrics["opportunities"] += 1
        extra_ms = 0.08 + self.ms_per_page["recall"] * (count // self.size)
        if self.mode == "adaptive" and extra_ms >= compute_ms * count:
            self.metrics["cost_bypasses"] += 1
            return 0
        ref = self._guard(tenant, tokens, length)
        try:
            if ref.reused != length:
                raise RuntimeError("host lookup changed during recall")
            a, b = lease.reused // self.size, length // self.size
            self._move(lease.pages[a:b], ref.pages[a:b], "recall")
            return count
        finally:
            self.pool.release(ref)

    def save(self, tenant, tokens, lease, compute_ms):
        """Persist complete earlier pages, never an uninitialized output slot."""
        n = min(self.max_prefix, len(tokens) // self.size * self.size)
        if n < self.minimum:
            return
        # A two-touch filter avoids staging every unrelated prompt. Equality
        # of this small signature influences admission only. The actual data
        # lookup below must match every token of every preceding block.
        key = (tenant, tuple(tokens[: min(n, 64)]))
        repeat = key in self.seen
        self.seen[key] = True
        self.seen.move_to_end(key)
        if len(self.seen) > 2048:
            self.seen.popitem(last=False)
        if self.mode == "adaptive":
            projected = 0.16 + (self.ms_per_page["save"] + self.ms_per_page["recall"]) * (
                n // self.size
            )
            if (not repeat and lease.reused < self.minimum) or projected >= n * compute_ms:
                self.metrics["write_bypasses"] += 1
                return
        ref = self._guard(tenant, tokens, n)
        try:
            a, b = ref.reused // self.size, n // self.size
            if a < b:
                self._move(lease.pages[a:b], ref.pages[a:b], "save")
                self.pool.publish(ref)
        finally:
            self.pool.release(ref)

    def stats(self):
        s = self.pool.stats()
        return {
            "policy": self.mode,
            "bytes": self.io.mapped_bytes,
            "cached_pages": s["cached"],
            "data_pages": self.io.capacity - 1,
            "evictions": s["evictions"],
            "recall_tokens": self.metrics["recall_pages"] * self.size,
            "page_bytes": self.io.page_bytes,
            **self.metrics,
        }

    def clear(self):
        self.pool.clear()
        self.seen.clear()

    def close(self):
        self.pool.close()
