"""Single-sequence 7B prompt attention on gathered FP16 KV (SM80+)."""

from __future__ import annotations

import torch

from .cuda import module


def prompt_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Attend suffix queries to KV up to and including position L - n + i.

    Inference only. Warm up on the target device before graph capture.
    For long prefixes with <=256 new queries, multiple blocks process each
    query tile in parallel. The FP32 partials use at most 7.22 MiB, independent
    of context length. All other cases allocate only the returned tensor.
    """
    if (
        q.ndim != 3
        or q.shape[1:] != (28, 128)
        or k.ndim != 3
        or k.shape[1:] != (4, 128)
        or v.shape != k.shape
    ):
        raise ValueError("expected q [n, 28, 128] and k, v [length, 4, 128]")
    n, length = q.size(0), k.size(0)
    # All kernel offsets fit in signed 32-bit vector or half2 indices.
    if not 1 <= n <= length <= (2**31 - 1) // (28 * 64):
        raise ValueError("invalid suffix or context length")
    if not q.is_cuda or k.device != q.device or v.device != q.device:
        raise ValueError("q, k, v must be on the same CUDA device")
    if any(
        x.dtype != torch.float16 or x.is_neg() or not x.is_contiguous() or x.data_ptr() % 16
        for x in (q, k, v)
    ):
        raise ValueError("expected contiguous, 16-byte aligned FP16 inputs")
    if torch.cuda.get_device_capability(q.device) < (8, 0):
        raise ValueError("prompt attention requires SM80 or newer")
    with torch.cuda.device(q.device):
        out = torch.empty_like(q)
        mod = module("prompt_attention.cu")
        tiles = (n + 63) // 64
        # Around 8 tiles per head fills the 3070 even for short suffixes.
        # Short contexts favor a single launch over reducing partials.
        if length >= 4096 and tiles <= 4:
            splits = 8 // tiles
            partial = torch.empty((splits, n, 28, 132), device=q.device, dtype=torch.float32)
            mod.launch(
                "prompt_gqa_split",
                (tiles, 28, splits),
                (128, 1, 1),
                (q, k, v, partial, n, length),
            )
            mod.launch("merge_gqa", (n * 7, 1, 1), (128, 1, 1), (partial, out, n, splits))
            return out
        mod.launch(
            "prompt_gqa",
            (tiles, 28, 1),
            (128, 1, 1),
            (q, k, v, out, n, length),
        )
    return out
