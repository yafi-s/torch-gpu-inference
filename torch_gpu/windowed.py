"""Bounded-memory vocabulary projection for a resident 14B transformer.

The body stays on the GPU. A one-time pass packs each output row with the
same group-128 quantizer as GatheredHead. Two bounded staging slots then
apply the ordinary CUDA projector to one range of vocabulary IDs at a time.
The original checkpoint supplies the final 64 FP16 rows after global top-k.
"""

from __future__ import annotations

import mmap
import shutil
import tempfile
from pathlib import Path

import torch

from .linear import Q4Linear
from .refine import GatheredHead


class WindowedProjection:
    def __init__(self, weight, device, scratch=None, rows=3072):
        if (
            weight.dtype != torch.float16
            or weight.ndim != 2
            or type(rows) is not int
            or rows < 16
            or rows % 16
        ):
            raise ValueError("windowed projection needs FP16 rows and a multiple of 16")
        n, k = weight.shape
        if not n or not k or n % 16 or k % 128 or n * k >= 2**31:
            raise ValueError("invalid 4-bit vocabulary layout")
        if torch.device(device).type != "cuda":
            raise ValueError("CUDA is required")
        scratch = Path(scratch) if scratch is not None else Path(tempfile.gettempdir())
        if not scratch.is_dir():
            raise ValueError("windowed projection needs an existing scratch folder")
        self.row_count = rows
        self.out_features = n
        self.in_features = k
        # One group of 128 inputs uses sixteen INT32 codes plus one
        # INT32 containing the FP16 scale and biased zero.
        self.words_per_row = 17 * (k // 128)
        self.file_bytes = self.words_per_row * n * 4
        if shutil.disk_usage(scratch).free < self.file_bytes + (1 << 30):
            raise OSError("insufficient scratch storage for packed vocabulary and 1 GiB headroom")
        self.file = None
        self.backing = None
        self.host = None
        self.closed = False
        self.calls = 0
        self.traffic = 0
        self.slots = []
        self.blocks = []
        self.transfer = torch.cuda.Stream(device=device)
        try:
            self.file = tempfile.TemporaryFile(prefix="torch-gpu-vocab-", dir=scratch)
            self.file.truncate(self.file_bytes)
            self.backing = mmap.mmap(self.file.fileno(), self.file_bytes, access=mmap.ACCESS_WRITE)
            self.host = torch.frombuffer(self.backing, dtype=torch.int32)
            self._prepare(weight, device)
        except BaseException:
            self.close()
            raise

    def _prepare(self, weight, device):
        n, k = weight.shape
        slot_words = self.words_per_row * min(n, self.row_count)
        slots = min(2, (n + self.row_count - 1) // self.row_count)
        self.nbytes = slot_words * 4 * slots
        self.host_nbytes = self.nbytes
        for _ in range(slots):
            buf = torch.empty(slot_words, device=device, dtype=torch.int32)
            self.device = buf.device
            self.slots.append(
                dict(
                    buf=buf,
                    pinned=torch.empty(slot_words, pin_memory=True, dtype=torch.int32),
                    ready=torch.cuda.Event(),
                    done=torch.cuda.Event(),
                    active=False,
                )
            )
        for i, lo in enumerate(range(0, n, self.row_count)):
            hi = min(n, lo + self.row_count)
            p = Q4Linear.from_fp(weight[lo:hi], self.device)
            slot = self.slots[i % slots]
            start = lo * self.words_per_row
            size = (hi - lo) * self.words_per_row
            words = p._data.numel()
            if p.nbytes != 4 * size:
                raise RuntimeError("unexpected vocabulary layout")
            self.host[start : start + words].copy_(p._data.view(-1))
            self.host[start + words : start + size].copy_(p._meta.view(-1))
            p._data = slot["buf"][:words].view_as(p._data)
            p._meta = slot["buf"][words:size].view_as(p._meta)
            self.blocks.append((lo, hi, p, slot))
        self.backing.flush()
        self.transfer.wait_stream(torch.cuda.current_stream(self.device))

    @torch.no_grad()
    def __call__(self, x):
        if self.closed:
            raise RuntimeError("windowed projection is closed")
        if (
            x.ndim != 2
            or not 0 < len(x) <= 256
            or x.size(1) != self.in_features
            or x.device != self.device
            or x.dtype != torch.float16
            or not x.is_contiguous()
        ):
            raise ValueError("expected one to 256 contiguous FP16 CUDA activation rows")
        x = x.resolve_neg()
        if x.data_ptr() % 16:
            x = x.clone()
        m = len(x)
        # Match the original full-width vocabulary reduction tree. A
        # dispatch based on a window's width could change the warp count.
        tile = 1 if m == 1 else 8 if m <= 8 else 16 if m <= 16 else 32
        n = self.out_features
        if m > 16:
            warps = 2 if n >= 8192 or m > 64 else 4
        else:
            warps = 8 if n <= 4096 or 8192 <= n <= 65536 else 4
        compute = torch.cuda.current_stream(self.device)
        out = x.new_empty((m, n))
        with torch.cuda.device(self.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("only the transformer body may be captured with a windowed head")
            for lo, hi, projection, slot in self.blocks:
                begin = lo * self.words_per_row
                size = (hi - lo) * self.words_per_row
                if slot["active"]:
                    slot["ready"].synchronize()
                pinned = slot["pinned"][:size]
                pinned.copy_(self.host[begin : begin + size])
                with torch.cuda.stream(self.transfer):
                    if slot["active"]:
                        self.transfer.wait_event(slot["done"])
                    slot["buf"][:size].copy_(pinned, non_blocking=True)
                    slot["ready"].record(self.transfer)
                self.traffic += size * 4
                compute.wait_event(slot["ready"])
                out[:, lo:hi].copy_(projection._fused(x, tile, warps))
                slot["done"].record(compute)
                slot["active"] = True
        self.calls += 1
        return out

    def stats(self):
        return dict(
            file_bytes=self.file_bytes,
            device_bytes=self.nbytes,
            pinned_bytes=self.host_nbytes,
            window_rows=self.row_count,
            windows=len(self.blocks),
            calls=self.calls,
            uploaded=self.traffic,
        )

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.transfer.synchronize()
            for slot in self.slots:
                if slot["active"]:
                    slot["done"].synchronize()
        finally:
            self.host = None
            try:
                if self.backing is not None:
                    self.backing.close()
            finally:
                if self.file is not None:
                    self.file.close()
                self.blocks.clear()
                self.slots.clear()


class WindowedHead(GatheredHead):
    def __init__(self, weight, device, scratch=None, shortlist=64, rows=3072):
        if not hasattr(weight, "select") or not 1 <= shortlist <= len(weight):
            raise ValueError("windowed projection requires a file-backed FP16 head")
        self.source = weight
        self.shortlist = shortlist
        self.coarse = WindowedProjection(weight, device, scratch, rows)
        self.nbytes = self.coarse.nbytes
        self.host_nbytes = self.coarse.host_nbytes
        self.device = self.coarse.device

    def close(self):
        self.coarse.close()

    def stats(self):
        return self.coarse.stats()
