"""Static allocation across layers, sharing one sequence of physical page IDs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .attention import PagedKV


@dataclass(frozen=True)
class LayerPlan:
    formats: tuple[str, ...]

    def __post_init__(self):
        if (
            not isinstance(self.formats, tuple)
            or not self.formats
            or set(self.formats) - {"int4", "int8"}
        ):
            raise ValueError("supply an INT4/INT8 precision for every layer")

    def __str__(self):
        return f"{self.formats.count('int8')}×INT8 + {self.formats.count('int4')}×INT4"

    @classmethod
    def ranked(cls, order, demote):
        n = len(order)
        if not n or any(type(v) is not int for v in order) or set(order) != set(range(n)):
            raise ValueError("order must be a permutation of layer IDs")
        if type(demote) is not int or not 0 <= demote <= n:
            raise ValueError("invalid demotion count")
        selected = set(order[:demote])
        return cls(tuple("int4" if i in selected else "int8" for i in range(n)))

    @classmethod
    def for_budget(cls, cfg, pages, page_size, budget_bytes, order):
        if len(order) != cfg.layers or type(pages) is not int or pages <= 0:
            raise ValueError("invalid page count or layer order")

        def cost(fmt):
            return pages * PagedKV.bytes_per_page(1, page_size, cfg.kv_heads, cfg.head_dim, fmt)

        low, high = cost("int4"), cost("int8")
        if type(budget_bytes) is not int or budget_bytes < cfg.layers * low:
            raise ValueError(f"budget too small, at least {cfg.layers * low} bytes are needed")
        promoted = min(cfg.layers, (budget_bytes - cfg.layers * low) // (high - low))
        return cls.ranked(order, cfg.layers - promoted)

    @classmethod
    def calibrated(cls, model, pages, page_size, budget_mib=None):
        c = model.cfg
        profile = Path(__file__).parent / "profiles" / f"qwen2-{c.layers}-{c.hidden}.json"
        if not profile.exists():
            raise ValueError("no calibrated layer ranking for this model")
        d = json.loads(profile.read_text(encoding="utf8"))
        if (d["layers"], d["hidden"], d["awq"], d["kv_heads"], d["head_dim"]) != (
            c.layers,
            c.hidden,
            c.awq,
            c.kv_heads,
            c.head_dim,
        ):
            raise ValueError("cache profile architecture mismatch")
        if budget_mib is None:
            return cls.ranked(d["order"], c.layers // 2)
        return cls.for_budget(c, pages, page_size, int(budget_mib * 2**20), d["order"])


class LayerCache:
    """Group storage by precision. Requests still own just one physical table."""

    def __init__(self, plan, pages, page_size, kv_heads, head_dim, device, key_bias, trig):
        self.layers = len(plan.formats)
        if len(key_bias) != self.layers:
            raise ValueError("incorrect number of layer formats")
        self.plan = plan
        self.pages = pages
        self.page_size = page_size
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.dtype = "mixed"
        self.regions = []
        locations = [None] * self.layers
        for fmt in ("int8", "int4"):
            ids = [i for i, f in enumerate(plan.formats) if f == fmt]
            if not ids:
                continue
            region = PagedKV(
                len(ids),
                pages,
                page_size,
                kv_heads,
                head_dim,
                fmt,
                device,
                key_bias=[key_bias[i] for i in ids],
                trig=trig,
            )
            self.regions.append(region)
            for local, layer in enumerate(ids):
                locations[layer] = (region, local)
        self.device = self.regions[0].device
        self.regions = tuple(self.regions)
        self.locations = tuple(locations)

    @property
    def nbytes(self):
        return sum(r.nbytes for r in self.regions)

    def _locate(self, i):
        if type(i) is not int or not 0 <= i < self.layers:
            raise ValueError("invalid layer")
        return self.locations[i]

    def store(self, layer, k, v, slots, positions):
        cache, i = self._locate(layer)
        cache.store(i, k, v, slots, positions)

    def gather(self, layer, pages, count):
        cache, i = self._locate(layer)
        return cache.gather(i, pages, count)

    def decode(self, layer, q, table, lengths, *, fixed_splits=None):
        cache, i = self._locate(layer)
        return cache.decode(i, q, table, lengths, fixed_splits=fixed_splits)
