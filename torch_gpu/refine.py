"""Approximate 4-bit screening with sparse, full-precision vocabulary retries."""

from __future__ import annotations

import ctypes as c
import weakref

import numpy as np
import torch

from .cuda import _backend, _check, module
from .linear import Q4Linear


def _drain_pinned_reads(device, keepalive):
    # Launching a kernel with a mapped raw pointer does not notify PyTorch's
    # pinned allocator about a pending read. Hold the slabs through the final
    # synchronization even when the caller constructs a temporary head.
    torch.cuda.synchronize(device)


def _unmap(device, driver, keepalive):
    # This is a dedicated, read-only checkpoint view. Do not unregister
    # someone else's allocation and keep the NumPy mapping alive to the end.
    with torch.cuda.device(device):
        try:
            torch.cuda.synchronize(device)
        finally:
            _check(
                driver.cuMemHostUnregister(c.c_void_p(keepalive.ctypes.data)),
                "cuMemHostUnregister(checkpoint)",
            )


class MappedVocabulary:
    """Map FP16 rows into the device address space in fixed-size host slabs."""

    def _pin_file(self, weight):
        rows = getattr(weight, "rows", None)
        if (
            not isinstance(rows, np.memmap)
            or rows.flags.writeable
            or not rows.flags.c_contiguous
            or rows.dtype != np.float16
            or rows.shape != (self.out_features, self.in_features)
            or rows.ctypes.data % 4
        ):
            raise ValueError("checkpoint mapping needs read-only, aligned FP16 checkpoint rows")
        driver, _ = _backend()
        with torch.cuda.device(self.device):
            # Query the running CUDA context. No write access to the file
            # is requested, even if the driver cannot map read-only pages.
            ordinal = c.c_int()
            _check(driver.cuCtxGetDevice(c.byref(ordinal)), "cuCtxGetDevice")
            for key in (19, 99, 113):
                value = c.c_int()
                _check(
                    driver.cuDeviceGetAttribute(c.byref(value), key, ordinal),
                    "cuDeviceGetAttribute",
                )
                if not value.value:
                    raise RuntimeError(
                        "device lacks read-only host registration, use --vocab-source pinned"
                    )
            addr = c.c_void_p(rows.ctypes.data)
            # CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_READ_ONLY
            _check(
                driver.cuMemHostRegister_v2(addr, c.c_size_t(rows.nbytes), 0x02 | 0x08),
                "cuMemHostRegister(checkpoint), use --vocab-source pinned on this driver",
            )
            self._drain = weakref.finalize(self, _unmap, self.device, driver, rows)
            self._drain.atexit = False
            try:
                device_ptr = c.c_uint64()
                _check(
                    driver.cuMemHostGetDevicePointer_v2(c.byref(device_ptr), addr, 0),
                    "cuMemHostGetDevicePointer(checkpoint)",
                )
                # The kernels index slabs in 16 MiB increments. A single
                # continuous mapping gives the same view with no host copy.
                self.mapped = torch.tensor(
                    [device_ptr.value + i for i in range(0, rows.nbytes, 16 << 20)],
                    dtype=torch.int64,
                    device=self.device,
                )
            except BaseException:
                self._drain()
                raise

    def _pin(self, weight, source="pinned"):
        # PyTorch rounds pinned allocations up. A single 1039.5 MiB tensor
        # may reserve 2 GiB and fail on a busy Windows host. Store fixed-size
        # 16 MiB slabs instead. A row can span at most two slabs for Qwen.
        torch.cuda.empty_cache()
        self.slabs = []
        self.host_nbytes = weight.nbytes
        self.vocab_source = source
        if source == "checkpoint":
            self._pin_file(weight)
            return
        if source != "pinned":
            raise ValueError("vocab_source must be pinned or checkpoint")
        with torch.cuda.device(self.device):
            driver, _ = _backend()
            addresses = []
            chunks = (
                weight.slabs(1 << 23)
                if hasattr(weight, "slabs")
                else weight.flatten().split(1 << 23)
            )
            for chunk in chunks:
                pinned = torch.empty(
                    chunk.shape, dtype=torch.float16, device="cpu", pin_memory=True
                )
                pinned.copy_(chunk)
                self.slabs.append(pinned)
                ptr = c.c_uint64()
                _check(
                    driver.cuMemHostGetDevicePointer_v2(
                        c.byref(ptr), c.c_void_p(pinned.data_ptr()), 0
                    ),
                    "cuMemHostGetDevicePointer (try --head fp16 on this driver)",
                )
                addresses.append(ptr.value)
            self.mapped = torch.tensor(addresses, device=self.device, dtype=torch.int64)
            self._drain = weakref.finalize(self, _drain_pinned_reads, self.device, self.slabs)
            self._drain.atexit = False

    def close(self):
        if self._drain.alive:
            self._drain()
            self.slabs.clear()

    def _live(self):
        if not self._drain.alive:
            raise RuntimeError("the vocabulary mapping has been closed")


class RefinedHead(MappedVocabulary):
    """A bandwidth-oriented alternative to a dense FP16 vocabulary projection.

    All rows receive 4-bit scores. The GPU rereads only the shortlisted rows
    at original FP16 precision. This is approximate: omitted logits remain
    quantized, and a missed candidate can still alter greedy or sampled output.
    Keep this object alive through every graph replay and device synchronization.
    """

    def __init__(self, weight, device="cuda", shortlist=64, *, vocab_source="pinned"):
        if weight.ndim != 2 or weight.dtype != torch.float16:
            raise ValueError("refinement needs a half precision vocabulary matrix")
        if type(shortlist) is not int or not 1 <= shortlist <= min(1024, len(weight)):
            raise ValueError("shortlist must be in [1, min(1024,vocab)]")
        self.out_features, self.in_features = weight.shape
        self.shortlist = shortlist
        self.coarse = Q4Linear.from_fp(weight, device)
        self.device = self.coarse.device
        self.mod = module("refine.cu")
        self._pin(weight, vocab_source)
        self.nbytes = self.coarse.nbytes + self.mapped.nbytes

    def __call__(self, x):
        self._live()
        if x.data_ptr() % 4:
            x = x.clone()
        logits = self.coarse(x)
        if not len(x):
            return logits
        if len(x) > 65535:
            raise ValueError("too many rows for sparse projection")
        ids = logits.topk(self.shortlist, dim=1, sorted=False).indices
        self.mod.launch(
            "refine_rows",
            (self.shortlist, len(x), 1),
            (256, 1, 1),
            (x, self.mapped, ids, logits, self.in_features, self.out_features, self.shortlist),
        )
        return logits


class GatheredHead:
    """Use a file-backed vocabulary when pinning all rows would cost too much RAM.

    The shortlist is copied back to the CPU. Only selected FP16 rows are
    uploaded in bounded groups. Capture the network and candidate selection
    together, leaving the host round trip outside the CUDA graph.
    """

    def __init__(self, weight, device="cuda", shortlist=64):
        if not hasattr(weight, "select") or not 1 <= shortlist <= len(weight):
            raise ValueError("gathered head requires mapped FP16 rows")
        self.source = weight
        self.coarse = Q4Linear.from_fp(weight, device)
        self.nbytes = self.coarse.nbytes
        self.device = self.coarse.device
        self.shortlist = shortlist

    def screen(self, x):
        logits = self.coarse(x)
        ids = logits.topk(self.shortlist, dim=1, sorted=False).indices
        return x, logits, ids

    def rescore(self, x, logits, ids):
        selected = ids.cpu().numpy()
        for i in range(0, len(x), 8):
            rows = self.source.select(selected[i : i + 8]).to(self.device)
            values = (rows.float() * x[i : i + 8, None, :].float()).sum(-1)
            logits[i : i + 8].scatter_(1, ids[i : i + 8], values.half())
        return logits

    def __call__(self, x):
        return self.rescore(*self.screen(x))
