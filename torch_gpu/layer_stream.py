"""Bounded layer staging for models whose packed projections exceed spare VRAM.

One process owns the scratch map. It contains only the public model's packed
matrices. Device slots are not persistent between model calls. This module
never stages prompts or KV to disk.
"""

from __future__ import annotations

import mmap
import shutil
import tempfile
from pathlib import Path

import torch


class LayerStream:
    """Two pinned host slots feed two device slots on a dedicated copy stream.

    Only projection data and quantization metadata are paged. Normalization
    parameters and projection biases stay on the compute device. The host
    mapping is a temporary, file-backed tensor, avoiding an unbounded private
    heap allocation on Windows.
    """

    def __init__(self, count, device, scratch=None):
        if type(count) is not int or count < 1:
            raise ValueError("at least one layer to stream required")
        self.count = count
        self.device = device
        self.scratch = Path(scratch) if scratch is not None else Path(tempfile.gettempdir())
        self.words = None
        self.pending = 0
        self.host = None
        self.backing = None
        self.file = None
        self.slot_count = min(2, count)
        self.transfer = torch.cuda.Stream(device=device)
        self.slots = []
        self.uploads = 0
        self.calls = 0
        self.closed = False

    def _allocate(self, words):
        self.words = words
        self.page_bytes = 4 * words
        self.host_nbytes = self.page_bytes * self.count
        self.bank_nbytes = self.page_bytes * self.slot_count
        if not self.scratch.is_dir():
            raise ValueError("provide an existing local folder for streamed-weight scratch")
        if shutil.disk_usage(self.scratch).free < self.host_nbytes + (1 << 30):
            raise OSError("insufficient disk for file-backed layers and 1 GiB headroom")
        self.file = tempfile.TemporaryFile(dir=self.scratch, prefix="torch-gpu-weights-")
        self.file.truncate(self.host_nbytes)
        self.backing = mmap.mmap(self.file.fileno(), self.host_nbytes, access=mmap.ACCESS_WRITE)
        self.host = torch.frombuffer(self.backing, dtype=torch.int32).view(self.count, words)
        for _ in range(self.slot_count):
            buf = torch.empty(words, dtype=torch.int32, device=self.device)
            # Avoid rounding a whole 139.5 MiB layer up to a 256 MiB pinned allocation.
            pinned = [
                torch.empty_like(chunk, device="cpu", pin_memory=True)
                for chunk in buf.split(1 << 22)
            ]
            self.slots.append(
                {
                    "buffer": buf,
                    "pinned": pinned,
                    "chunks": buf.split(1 << 22),
                    "done": torch.cuda.Event(),
                    "ready": torch.cuda.Event(),
                    "layer": None,
                }
            )
        self.transfer.wait_stream(torch.cuda.current_stream(self.device))

    def bind(self, i, block):
        if i != self.pending or not 0 <= i < self.count or self.closed:
            raise RuntimeError("streamed projections must be registered in layer order")
        tensors = [
            (p, attr)
            for p in (block.qkv, block.out, block.gate_up, block.down)
            for attr in ("_data", "_meta")
        ]
        words = sum(getattr(p, k).numel() for p, k in tensors)
        if self.words is None:
            self._allocate(words)
        if words != self.words:
            raise ValueError("streamed layers need matching packed size")
        pos = 0
        for proj, name in tensors:
            value = getattr(proj, name)
            if value.dtype != torch.int32 or not value.is_contiguous() or pos % 4:
                raise ValueError("invalid packed stream layout")
            end = pos + value.numel()
            self.host[i, pos:end].copy_(value.view(-1))
            region = self.slots[i % self.slot_count]["buffer"][pos:end].view_as(value)
            setattr(proj, name, region)
            pos = end
        self.pending += 1
        if self.pending == self.count:
            self.backing.flush()

    def _enqueue(self, layer):
        slot = self.slots[layer % self.slot_count]
        if slot["layer"] == layer:
            return
        if slot["layer"] is not None:
            # A previous transfer might still be reading this host bank.
            slot["ready"].synchronize()
        for pinned, source in zip(slot["pinned"], self.host[layer].split(1 << 22), strict=True):
            pinned.copy_(source)
        with torch.cuda.stream(self.transfer):
            # A previous projection might still be reading this device bank.
            if slot["layer"] is not None:
                self.transfer.wait_event(slot["done"])
            for target, pinned in zip(slot["chunks"], slot["pinned"], strict=True):
                target.copy_(pinned, non_blocking=True)
            slot["ready"].record(self.transfer)
        slot["layer"] = layer
        self.uploads += 1

    def begin(self):
        if self.pending != self.count or self.closed:
            raise RuntimeError("incomplete or closed weight stream")
        for i in range(self.slot_count):
            self._enqueue(i)
        self.calls += 1

    def acquire(self, layer):
        slot = self.slots[layer % self.slot_count]
        if slot["layer"] != layer:
            raise RuntimeError("attempt to read a stale weight slot")
        torch.cuda.current_stream(self.device).wait_event(slot["ready"])

    def consumed(self, layer):
        slot = self.slots[layer % self.slot_count]
        slot["done"].record(torch.cuda.current_stream(self.device))
        if layer + self.slot_count < self.count:
            self._enqueue(layer + self.slot_count)

    def stats(self):
        return {
            "file_layers": self.count,
            "file_bytes": self.host_nbytes,
            "pinned_staging_bytes": self.bank_nbytes,
            "device_staging_bytes": self.bank_nbytes,
            "h2d_projection_bytes": self.uploads * self.page_bytes,
            "forward_calls": self.calls,
            "page_bytes": self.page_bytes,
        }

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.transfer.synchronize()
        finally:
            self.host = None
            try:
                if self.backing is not None:
                    self.backing.close()
            finally:
                if self.file is not None:
                    self.file.close()
                self.slots.clear()
