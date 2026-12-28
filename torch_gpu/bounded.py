"""Bounded greedy projection. The tail is not a probability distribution.

For a fixed FP16 hidden state, the maximum agrees with an exhaustive
evaluation using the same fixed-order FP32 dot product. Uncompetitive rows
retain their INT8 estimates. Only greedy token selection may consume these
logits. See docs/BOUNDED_HEAD.md for the numerical contract.
"""

from __future__ import annotations

import torch

from .cuda import module
from .refine import MappedVocabulary


def _shape(weight):
    if weight.ndim != 2 or weight.dtype != torch.float16:
        raise ValueError("expected a two-dimensional FP16 weight")
    n, d = weight.shape
    if not 1 <= n or d < 512 or d > 8192 or d % 512 or n * d >= 2**31:
        raise ValueError("expected 512..8192 features in multiples of 512 and 32-bit row offsets")
    return n, d


def _input(x, d, device, n):
    if (
        x.ndim != 2
        or x.shape[1] != d
        or x.device != device
        or x.dtype != torch.float16
        or not 0 < len(x) <= 65535
        or len(x) * n >= 2**31
    ):
        raise ValueError("invalid shape, device or dtype for bounded scoring")
    # Raw CUDA pointers must refer to the logical tensor values.
    x = x.resolve_neg()
    return (
        x
        if x.is_contiguous() and not x.data_ptr() % 16
        else x.clone(memory_format=torch.contiguous_format)
    )


class BoundedHead(MappedVocabulary):
    """INT8 envelopes in VRAM, original FP16 rows in mapped host memory.

    Retain the head until all captured graphs referencing it have been
    discarded. A CUDA graph holds raw addresses and cannot own Python objects.
    """

    def __init__(self, weight, device="cuda", *, vocab_source="pinned"):
        if isinstance(weight, torch.Tensor):
            weight = weight.resolve_neg()
        n, d = _shape(weight)
        self.out_features, self.in_features = n, d
        if torch.device(device).type != "cuda":
            raise ValueError("bounded scoring needs a CUDA device")
        self.codes = torch.empty((n, d), device=device, dtype=torch.int8)
        self.device = self.codes.device
        with torch.cuda.device(self.device):
            self.mod = module("bounded.cu")
            self.scales = torch.empty((n, d // 128), device=device, dtype=torch.float16)
            self.radius = torch.empty(n, device=device, dtype=torch.float32)
            error = torch.zeros(1, device=device, dtype=torch.int32)
            for i in range(0, n, 2048):
                chunk = weight[i : i + 2048].to(self.device).contiguous()
                self.mod.launch(
                    "pack_envelope",
                    ((len(chunk) + 3) // 4, 1, 1),
                    (128, 1, 1),
                    (chunk, self.codes[i:], self.scales[i:], self.radius[i:], error, d, len(chunk)),
                )
            del chunk
            if error.item():
                raise ValueError("non-finite weights in the vocabulary")
            self._pin(weight, vocab_source)
        self.nbytes = sum(t.nbytes for t in (self.codes, self.scales, self.radius, self.mapped))

    def __call__(self, x):
        return self.project(x)[0]

    def project(self, x, *, audit=False, tile=None):
        """Return approximate logits with the exact greedy maximum, and counts."""
        self._live()
        d, n = self.in_features, self.out_features
        x = _input(x, d, self.device, n)
        b = len(x)
        if tile is None:
            tile = 1 if b == 1 else 2 if b <= 2 else 4 if b <= 4 else 8
        if tile not in (1, 2, 4, 8):
            raise ValueError("invalid screen tile")
        with torch.cuda.device(self.device):
            norm = x.new_empty(b, dtype=torch.float32)
            self.mod.launch("input_radius", (b, 1, 1), (256, 1, 1), (x, norm, d))
            lo, hi, logits = [x.new_empty((b, n)) for _ in range(3)]
            self.mod.launch(
                f"screen_{tile}",
                ((n + 3) // 4, (b + tile - 1) // tile, 1),
                (128, 1, 1),
                (x, self.codes, self.scales, self.radius, norm, logits, lo, hi, d, n, b),
            )
            best = lo.amax(-1)
            ids = x.new_empty((b, n), dtype=torch.int32)
            counts = x.new_zeros((b,), dtype=torch.int32)
            self.mod.launch(
                "shortlist",
                ((n + 255) // 256, b, 1),
                (256, 1, 1),
                (lo, hi, best, norm, ids, counts, n),
            )
            if audit:
                coarse = logits.clone()
            self.mod.launch(
                "retry_candidates",
                (min(n, 128), b, 1),
                (256, 1, 1),
                (x, self.mapped, ids, counts, norm, logits, d, n),
            )
            if audit:
                return logits, counts, lo, hi, coarse, ids
            return logits, counts


def exhaustive(x, weight):
    """Control using the same arithmetic over every original GPU-resident row."""
    n, d = _shape(weight)
    weight = weight.resolve_neg()
    if not weight.is_cuda or not weight.is_contiguous() or weight.data_ptr() % 4:
        raise ValueError("reference needs aligned contiguous CUDA weights")
    x = _input(x, d, weight.device, n)
    with torch.cuda.device(x.device):
        out = x.new_empty((len(x), n))
        module("bounded.cu").launch(
            "exhaustive", (min(n, 65535), len(x), 1), (256, 1, 1), (x, weight, out, d, n)
        )
        return out
