"""Tiled W4A16 prompt projection. CUDA graphs must warm up the selected path."""

from __future__ import annotations

import torch

from .cuda import module

# The split determines the number of K features in a low-precision partial.
# Zero selects FP32 accumulation for the entire dot product.
_MODES = {"fp32": 0, "fp16_128": 128, "fp16_64": 64, "fp16_32": 32}
_SHAPES = {
    (3584, 4608),
    (3584, 3584),
    (3584, 37888),
    (18944, 3584),
    (5120, 7168),
    (5120, 5120),
    (5120, 27648),
    (13824, 5120),
}
# Each entry is (tokens per block, output features per warp, warps per block).
_VARIANTS = {
    0: [(16, 16, 4), (32, 16, 4), (32, 32, 4), (64, 32, 4)],
    32: [(16, 16, 4), (32, 16, 4), (32, 32, 4), (64, 32, 4)],
    64: [(16, 16, 4), (32, 16, 4), (32, 32, 4), (64, 32, 4)],
    128: [(16, 16, 4), (32, 16, 4), (32, 32, 4), (64, 32, 4)],
}


def _variant(m, k, n, segment):
    if n in (37888, 27648):
        return (64, 32, 4) if m >= 128 and (-m) % 64 <= m // 10 else (32, 32, 4)
    if m < 96:
        return (16, 16, 4)
    if m < 224:
        return (32, 16, 4)
    if m >= 448 and (-m) % 64 <= m // 10 and (k == 18944 or (segment > 0 and n == 3584)):
        return (64, 32, 4)
    return (32, 32, 4)


def _launch(linear, x, variant, segment):
    tm, wn, warps = variant
    n = linear.out_features
    if n % (wn * warps) or variant not in _VARIANTS[segment]:
        raise ValueError("invalid tile or partial segment")
    out = x.new_empty((x.size(0), n))
    mod = module("prefill_linear.cu")
    mod.launch(
        f"prefill_{tm}_{wn}_{warps}_{segment}{linear._kernel_suffix}",
        ((x.size(0) + tm - 1) // tm, n // (wn * warps), 1),
        (warps * 32, 1, 1),
        (linear._data, linear._meta, x, out, linear._groups, n, x.size(0)),
    )
    return out


def project(linear, x, *, accumulation="fp32", short=False) -> torch.Tensor | None:
    """Return [M, N] FP16 or None to let the caller use its general path.

    Input is a contiguous [M, K] half tensor on the Q4Linear device. FP16
    partial sums are explicitly opt-in and have a smaller numerical range.
    """
    if accumulation not in _MODES:
        raise ValueError(f"unknown accumulation setting {accumulation!r}")
    k, n = linear.in_features, linear.out_features
    if (
        (k, n) not in _SHAPES
        or x.ndim != 2
        or x.size(1) != k
        or x.dtype != torch.float16
        or not x.is_cuda
        or x.device != linear.device
        or not x.is_contiguous()
        or x.data_ptr() % 16
        or x.size(0) < (1 if short else 64)
        or x.size(0) > 1024
    ):
        return None
    segment = _MODES[accumulation]
    config = _variant(x.size(0), k, n, segment)
    if config is None:
        return None
    if torch.cuda.current_device() != x.device.index:
        with torch.cuda.device(x.device):
            return _launch(linear, x, config, segment)
    return _launch(linear, x, config, segment)
