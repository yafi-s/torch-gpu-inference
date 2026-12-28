"""Inference-only, group-128 4-bit linear projections for Ampere and newer."""

from __future__ import annotations

import torch

from .cuda import module

_GROUP = 128
# Bound the extra GPU storage independently of the vocabulary size.
_PACK_BYTES = 16 << 20
_EXPAND_BYTES = 64 << 20


def _chunk_rows(k, budget):
    return max(8, budget // (k * 2 * 8) * 8)


def _validate_shape(n, k):
    if not n or not k or k % _GROUP:
        raise ValueError("expected positive dimensions with in_features a multiple of 128")
    if ((n + 7) // 8 * 8) * k > 2**31 - 1:
        raise ValueError("weight exceeds the 32-bit kernel indexing limit")


def _allocate(n, k, device):
    if torch.device(device).type != "cuda":
        raise ValueError("Q4Linear requires a CUDA device")
    size = ((n + 7) // 8, k // _GROUP)
    data = torch.empty((*size, 32, 4), dtype=torch.int32, device=device)
    meta = torch.empty((*size, 8), dtype=torch.int32, device=device)
    return data, meta


def _grid(data):
    # One warp per tile, four warps per CTA.
    return ((data.size(0) * data.size(1) + 3) // 4, 1, 1)


class Q4Linear:
    """Bias-free projection. Use from_awq or from_fp, then pass [tokens, K] FP16.

    The internal format is optimized for tensor-core fragments. Keep the source
    checkpoint for interchange. Loading and repacking happen before graph capture.
    """

    def __init__(self, data, meta, n):
        self._data = data
        self._meta = meta
        self.device = data.device
        self.in_features = data.size(1) * _GROUP
        self.out_features = n
        self._groups = data.size(1)
        self.mod = module("linear.cu")

    @property
    def nbytes(self) -> int:
        """Tensor payload, including zero points, scales, and output padding."""
        return self._data.nbytes + self._meta.nbytes

    @property
    def _kernel_suffix(self) -> str:
        # Shape follows the tensor when a streamed projection is rebound.
        return "_compact" if self._meta.size(-1) == 5 else ""

    def compact_(self) -> Q4Linear:
        """Losslessly pack 8 metadata words into 5 after cat, before graph capture.

        The packed weights are untouched. The old metadata can be reclaimed
        once the current stream finishes reading it.
        """
        old = self._meta
        if old.size(-1) == 5:
            return self
        if old.size(-1) != 8 or old.dtype != torch.int32 or not old.is_contiguous():
            raise ValueError("expected contiguous eight-word int32 Q4 metadata")
        with torch.cuda.device(self.device):
            count = old.numel() // 8
            packed = old.new_empty((*old.shape[:-1], 5))
            self.mod.launch(
                "linear_compact_meta",
                ((count + 127) // 128, 1, 1),
                (128, 1, 1),
                (old, packed, count),
            )
            old.record_stream(torch.cuda.current_stream(self.device))
            self._meta = packed
        return self

    @classmethod
    def from_awq(cls, qweight, qzeros, scales, device="cuda") -> Q4Linear:
        """Repack AutoAWQ GEMM int32 tensors without changing quantization."""
        if qweight.ndim != 2 or qweight.dtype != torch.int32 or qzeros.dtype != torch.int32:
            raise ValueError("expected int32 AWQ GEMM qweight and qzeros")
        k, octets = qweight.shape
        n = octets * 8
        _validate_shape(n, k)
        if qzeros.shape != (k // _GROUP, octets) or scales.shape != (k // _GROUP, n):
            raise ValueError("inconsistent AWQ GEMM shapes or group size other than 128")
        if scales.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("expected floating-point scales")
        data, meta = _allocate(n, k, device)
        with torch.cuda.device(data.device):
            result = cls(data, meta, n)
            qw = qweight.to(device).contiguous()
            qz = qzeros.to(device).contiguous()
            s = scales.to(device, dtype=torch.float16).contiguous()
            result.mod.launch(
                "linear_repack",
                _grid(data),
                (128, 1, 1),
                (qw, qz, s, data, meta, result._groups, octets),
            )
        return result

    @classmethod
    def from_fp(cls, weight, device="cuda") -> Q4Linear:
        """Quantize [N, K] weights in chunks with per-group asymmetric min/max."""
        if weight.ndim != 2 or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("expected an FP16, BF16 or FP32 [out, in] weight")
        n, k = weight.shape
        _validate_shape(n, k)
        data, meta = _allocate(n, k, device)
        with torch.cuda.device(data.device):
            result = cls(data, meta, n)
            step = _chunk_rows(k, _PACK_BYTES)
            for start in range(0, n, step):
                stop = min(n, start + step)
                chunk = weight[start:stop].to(device, dtype=torch.float16).contiguous()
                tiles = slice(start // 8, (stop + 7) // 8)
                result.mod.launch(
                    "linear_quantize",
                    _grid(data[tiles]),
                    (128, 1, 1),
                    (chunk, data[tiles], meta[tiles], result._groups, stop - start),
                )
                del chunk
        return result

    @classmethod
    def cat(cls, parts: list[Q4Linear]) -> Q4Linear:
        """Concatenate outputs in argument order, e.g. [q, k, v] or [gate, up]."""
        if not parts:
            raise ValueError("expected at least one projection")
        first = parts[0]
        if any(p.in_features != first.in_features or p.device != first.device for p in parts):
            raise ValueError("all parts must share in_features and device")
        if any(p._meta.size(-1) != 8 for p in parts):
            raise ValueError("concatenate projections before calling compact_()")
        if len(parts) == 1:
            return first
        n = sum(p.out_features for p in parts)
        _validate_shape(n, first.in_features)
        with torch.cuda.device(first.device):
            if all(p.out_features % 8 == 0 for p in parts[:-1]):
                data = torch.cat([p._data for p in parts])
                meta = torch.cat([p._meta for p in parts])
            else:
                # Partial octets arise only in custom, non-aligned dense heads.
                # Gather rows in the packed domain without a requantization.
                data, meta = _allocate(n, first.in_features, first.device)
                data.zero_()
                meta.zero_()
                offset = 0
                for p in parts:
                    for j in range(0, p.out_features, 8):
                        count = min(8, p.out_features - j)
                        for i in range(count):
                            dst, row = divmod(offset, 8)
                            data[dst, :, row * 4 : row * 4 + 4].copy_(
                                p._data[j // 8, :, i * 4 : i * 4 + 4]
                            )
                            meta[dst, :, row].copy_(p._meta[j // 8, :, i])
                            offset += 1
            return cls(data, meta, n)

    def _expand(self, start, stop):
        data = self._data[start // 8 : (stop + 7) // 8]
        meta = self._meta[start // 8 : (stop + 7) // 8]
        w = torch.empty((stop - start, self.in_features), device=self.device, dtype=torch.float16)
        self.mod.launch(
            f"linear_expand{self._kernel_suffix}",
            _grid(data),
            (128, 1, 1),
            (data, meta, w, self._groups, stop - start),
        )
        return w

    def dequantize(self) -> torch.Tensor:
        """Materialize the complete FP16 [out, in] matrix for validation."""
        with torch.cuda.device(self.device):
            return self._expand(0, self.out_features)

    def _dense(self, x):
        """Prefill baseline. Reuse a bounded FP16 tile across all input tokens."""
        n = self.out_features
        y = x.new_empty((x.size(0), n))
        step = _chunk_rows(self.in_features, _EXPAND_BYTES)
        for start in range(0, n, step):
            stop = min(n, start + step)
            weight = self._expand(start, stop)
            torch.mm(x, weight.t(), out=y[:, start:stop])
            del weight
        return y

    def _fused(self, x, tile, warps):
        m = x.size(0)
        n = self.out_features
        y = x.new_empty((m, n))
        self.mod.launch(
            f"linear_m{tile}_w{warps}{self._kernel_suffix}",
            ((n + 15) // 16, (m + tile - 1) // tile, 1),
            (32 * warps, 1, 1),
            (self._data, self._meta, x, y, self._groups, n, m),
        )
        return y

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.size(1) != self.in_features or x.dtype != torch.float16:
            raise ValueError("expected FP16 activations shaped [tokens, in_features]")
        if x.device != self.device or not x.is_contiguous():
            raise ValueError("expected contiguous activations on the weights' CUDA device")
        if torch.cuda.current_device() != self.device.index:
            with torch.cuda.device(self.device):
                return self._project(x)
        return self._project(x)

    def _project(self, x):
        m = x.size(0)
        if m == 0:
            return x.new_empty((0, self.out_features))
        if m * max(self.in_features, self.out_features) > 2**31 - 1:
            raise ValueError("activation exceeds the 32-bit kernel indexing limit")
        # A contiguous slice may still start at an unaligned storage offset.
        if x.data_ptr() % 16:
            x = x.clone()
        if m > 256:
            return self._dense(x)
        tile = 1 if m == 1 else 8 if m <= 8 else 16 if m <= 16 else 32
        if m > 16:
            warps = 2 if self.out_features >= 8192 or m > 64 else 4
        else:
            warps = 8 if self.out_features <= 4096 or 8192 <= self.out_features <= 65536 else 4
        return self._fused(x, tile, warps)
