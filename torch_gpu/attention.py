"""Paged KV storage and one-token grouped-query attention, on the current stream."""

from __future__ import annotations

import torch

from .cuda import module

_BITS = {"fp16": 16, "int8": 8, "int4": 4}
_INT_MAX = (1 << 31) - 1
_MAX_PARTS = 128  # shared-memory capacity of the merge kernel


def _positive(name, value, limit=_INT_MAX):
    if type(value) is not int or not 1 <= value <= limit:
        raise ValueError(f"{name} must be an integer in [1, {limit}]")


def _parts(batch, groups, capacity, sms):
    """Static launch geometry for graph capture. Actual tile bounds live on GPU."""
    tiles = capacity // 16
    # With little work, one launch beats writing and rereading split results.
    if tiles <= 4:
        return 1
    # Balance reuse of Q and partial-output traffic against available parallelism.
    # Keep splitting very long contexts even if the batch already fills the GPU.
    target = (8 * sms + batch * groups - 1) // (batch * groups)
    return min(_MAX_PARTS, (tiles + 3) // 4, max(target, (tiles + 63) // 64))


class PagedKV:
    """Fixed pool of pages. The caller owns the page table and slot lifetimes.

    One slot is one physical token, with all its KV heads. Store addresses must
    be unique (except padding). Never read unwritten live slots. All tensors
    must be contiguous on this CUDA device. Supply already rotated keys/queries.
    """

    @staticmethod
    def bytes_per_page(
        layers: int, page_size: int, kv_heads: int, head_dim: int, dtype: str = "int8"
    ) -> int:
        """Persistent payload including K and V scales, across all layers."""
        _positive("layers", layers)
        _positive("kv_heads", kv_heads, 65535)
        if type(page_size) is not int or page_size not in (16, 32):
            raise ValueError("page_size must be 16 or 32")
        if type(head_dim) is not int or head_dim not in (64, 128):
            raise ValueError("head_dim must be 64 or 128")
        if not isinstance(dtype, str) or dtype not in _BITS:
            raise ValueError("dtype must be fp16, int8 or int4")
        row = head_dim * _BITS[dtype] // 8 + (0 if dtype == "fp16" else 4)
        return 2 * layers * page_size * kv_heads * row

    def __init__(
        self,
        layers: int,
        pages: int,
        page_size: int,
        kv_heads: int,
        head_dim: int,
        dtype: str = "int8",
        device="cuda",
        *,
        key_bias=None,
        trig=None,
    ):
        self.bytes_per_page(layers, page_size, kv_heads, head_dim, dtype)
        _positive("pages", pages, _INT_MAX // page_size)
        self.layers, self.pages, self.page_size = layers, pages, page_size
        self.kv_heads, self.head_dim, self.dtype = kv_heads, head_dim, dtype
        self._shift = 0 if page_size == 16 else 1
        self._suffix = f"_{head_dim}_{_BITS[dtype]}"
        if torch.device(device).type != "cuda":
            raise ValueError("PagedKV requires a CUDA device")
        with torch.cuda.device(device):
            props = torch.cuda.get_device_properties(device)
            if props.major < 8:
                raise ValueError("PagedKV requires SM80 or newer")
            self._sms = props.multi_processor_count
            self.mod = module("attention.cu")
            # A tile holds 16 tokens of one KV head. Each lane's four channels
            # occupy one 2/4/8-byte packet. The physical order matches MMA loads.
            base = (layers, pages, page_size // 16, kv_heads)
            shape = (*base, head_dim // 16, 16, 4, _BITS[dtype] // 2)
            self.k = torch.empty(shape, dtype=torch.uint8, device=device)
            self.v = torch.empty_like(self.k)
            self.device = self.k.device
            self.k_scale = self.v_scale = None
            if dtype != "fp16":
                self.k_scale = torch.empty((*base, 16), dtype=torch.float32, device=device)
                self.v_scale = torch.empty_like(self.k_scale)
        # Retain layer views to avoid rebuilding them on every decode step.
        self._layers = tuple(
            (
                self.k[i],
                self.v[i],
                self.k_scale[i] if self.k_scale is not None else None,
                self.v_scale[i] if self.v_scale is not None else None,
            )
            for i in range(layers)
        )
        self._basis = [()] * layers
        self._positions = 0
        if key_bias is not None or trig is not None:
            if dtype == "fp16" or key_bias is None or len(key_bias) != layers:
                raise ValueError("rotary correction requires quantized keys and one bias per layer")
            self._check(trig, "trig", torch.float32, 2)
            if trig.shape[1] != head_dim or trig.data_ptr() % 8:
                raise ValueError("expected aligned [positions,head_dim] trig")
            self._positions = trig.size(0)
            _positive("rotary positions", self._positions)
            for i, bias in enumerate(key_bias):
                self._check(bias, "key bias", torch.float16, 1)
                if bias.numel() != kv_heads * head_dim or bias.data_ptr() % 4:
                    raise ValueError("expected aligned [kv_heads*head_dim] bias")
                self._basis[i] = (bias, trig)
            self._suffix += "_rot"

    @property
    def nbytes(self) -> int:
        """Bytes of persistent cache tensors only, excluding graph and scratch."""
        return sum(t.nbytes for t in (self.k, self.v, self.k_scale, self.v_scale) if t is not None)

    def _layer(self, layer):
        if type(layer) is not int or not 0 <= layer < self.layers:
            raise ValueError(f"layer must be an integer in [0, {self.layers})")
        return self._layers[layer]

    def _check(self, x, name, dtype, ndim):
        if (
            not isinstance(x, torch.Tensor)
            or x.device != self.device
            or x.dtype != dtype
            or x.ndim != ndim
            or not x.is_contiguous()
        ):
            raise ValueError(f"{name} must be a contiguous {ndim}D {dtype} tensor on {self.device}")

    def store(self, layer: int, k, v, slots, positions=None) -> None:
        """Write [tokens, kv_heads, D] FP16 K and V to physical int32 slots.

        Use -1 for inactive rows. The kernel also ignores out-of-pool addresses.
        """
        pool = self._layer(layer)
        self._check(k, "k", torch.float16, 3)
        self._check(v, "v", torch.float16, 3)
        self._check(slots, "slots", torch.int32, 1)
        n = slots.numel()
        basis = self._basis[layer]
        if basis:
            self._check(positions, "positions", torch.int32, 1)
            if positions.numel() != n:
                raise ValueError("expected one logical position per slot")
            basis = (*basis, positions, self._positions)
        if k.shape != (n, self.kv_heads, self.head_dim) or v.shape != k.shape:
            raise ValueError("store expects matching [len(slots), kv_heads, head_dim] K and V")
        if n == 0:
            return
        _positive("stored head count", n * self.kv_heads)
        rows = 128 // (self.head_dim // 4)
        self.mod.launch(
            "store" + self._suffix,
            ((n * self.kv_heads + rows - 1) // rows, 1, 1),
            (128, 1, 1),
            (k, v, slots, *pool, n, self.kv_heads, self.pages * self.page_size, *basis),
        )

    def gather(self, layer: int, page_ids, length: int):
        """Materialize one prefix as two contiguous FP16 [length, kv_heads, D] tensors."""
        pool = self._layer(layer)
        self._check(page_ids, "page_ids", torch.int32, 1)
        if self._positions and type(length) is int and length > self._positions:
            raise ValueError("gather would overrun rotary table")
        if type(length) is not int or not 0 <= length <= page_ids.numel() * self.page_size:
            raise ValueError("length must be a nonnegative integer within the page table")
        k = torch.empty(
            (length, self.kv_heads, self.head_dim),
            dtype=torch.float16,
            device=self.device,
        )
        v = torch.empty_like(k)
        if length:
            _positive("gathered head count", length * self.kv_heads)
            rows = 128 // (self.head_dim // 4)
            self.mod.launch(
                "gather" + self._suffix,
                ((length * self.kv_heads + rows - 1) // rows, 1, 1),
                (128, 1, 1),
                (
                    *pool,
                    page_ids,
                    k,
                    v,
                    length,
                    self.kv_heads,
                    self.pages,
                    self._shift,
                    *self._basis[layer],
                ),
            )
        return k, v

    def decode(self, layer: int, q, table, lengths, *, fixed_splits=None):
        """Attend one query per row, including the current token already in cache.

        q is FP16 [batch, q_heads, D]. table and lengths are int32 [batch, blocks]
        and [batch]. Empty rows return zeros. Warm the selected shapes before graph
        capture. Lengths and page IDs can then change between graph replays.
        """
        pool = self._layer(layer)
        self._check(q, "q", torch.float16, 3)
        self._check(table, "table", torch.int32, 2)
        self._check(lengths, "lengths", torch.int32, 1)
        b, h, d = q.shape
        if d != self.head_dim or not 0 < h <= 65535 or h % self.kv_heads:
            raise ValueError("q must have matching head_dim and a positive multiple of kv_heads")
        if table.shape[0] != b or lengths.shape[0] != b or b > 65535:
            raise ValueError("q, table and lengths must have the same batch size <= 65535")
        blocks = table.shape[1]
        if blocks > _INT_MAX // self.page_size:
            raise ValueError("page table capacity exceeds int32 token addressing")
        if not b or not blocks:
            return torch.zeros_like(q)
        ratio = h // self.kv_heads
        groups = self.kv_heads * ((ratio + 7) // 8)
        if fixed_splits is not None:
            _positive("fixed split count", fixed_splits, _MAX_PARTS)
        parts = fixed_splits or _parts(b, groups, blocks * self.page_size, self._sms)
        warps = 4 if b * groups * parts >= 8 * self._sms and parts % 4 == 0 else 1
        out = torch.empty_like(q)
        partial = stats = None
        if parts > 1:
            partial = torch.empty((b, h, parts, d), dtype=torch.float32, device=self.device)
            stats = torch.empty((b, h, parts, 2), dtype=torch.float32, device=self.device)
        self.mod.launch(
            "attend" + self._suffix,
            (parts // warps, b, groups),
            (warps * 32, 1, 1),
            (
                q,
                *pool,
                table,
                lengths,
                out,
                partial,
                stats,
                self.kv_heads,
                ratio,
                blocks,
                self.pages,
                self._shift,
                parts,
                *self._basis[layer],
                *((self._positions,) if self._positions else ()),
            ),
        )
        if parts > 1:
            self.mod.launch(f"merge_{d}", (h, b, 1), (128, 1, 1), (partial, stats, out, parts))
        return out
