"""Greedy token selection with explicit NaN/Inf rejection."""

from __future__ import annotations

import torch

from .cuda import module


def select_packed(logits):
    if (
        logits.ndim != 2
        or logits.dtype != torch.float16
        or not logits.is_cuda
        or not logits.is_contiguous()
        or logits.data_ptr() % 16
    ):
        raise ValueError("expected 16-byte aligned contiguous FP16 CUDA logits")
    b, n = logits.shape
    if not (0 < b < 65536 and 0 < n < 2**31 and n % 8 == 0):
        raise ValueError("invalid or unaligned vocabulary size")
    with torch.cuda.device(logits.device):
        packed = torch.zeros((b,), dtype=torch.int64, device=logits.device)
        module("select.cu").launch(
            "select_rows", ((n + 2047) // 2048, b, 1), (256, 1, 1), (logits, packed, n)
        )
        return packed


def greedy(logits):
    if (
        logits.is_cuda
        and logits.dtype == torch.half
        and logits.ndim == 2
        and logits.is_contiguous()
        and not logits.data_ptr() % 16
        and logits.size(1) % 8 == 0
    ):
        packed = select_packed(logits).tolist()
        if any(v >> 32 == 65535 for v in packed):
            raise FloatingPointError("non-finite logits")
        return [0xFFFFFFFF ^ (v & 0xFFFFFFFF) for v in packed]
    finite = torch.isfinite(logits).all(-1)
    ids = torch.where(finite, logits.argmax(-1), -1).tolist()
    if any(i < 0 for i in ids):
        raise FloatingPointError("non-finite logits")
    return ids
