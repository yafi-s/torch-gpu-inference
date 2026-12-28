"""Single-owner GPU executor. Decode graphs read fresh tables at every step."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .attention import PagedKV
from .model import Model
from .precision import LayerCache, LayerPlan
from .selection import greedy


@dataclass
class Capture:
    graph: torch.cuda.CUDAGraph
    hidden: torch.Tensor
    meta: torch.Tensor
    logits: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class Runner:
    """Run a model on the current CUDA device and stream.

    Returned decode logits alias the graph output until the next invocation of
    the same graph. This object has a single driver and must never be called by
    two HTTP handlers directly. Use the service queue.
    """

    def __init__(
        self,
        model: Model,
        pages=256,
        page_size=16,
        dtype="int8",
        max_batch=8,
        graphs=True,
        *,
        center_keys=True,
    ):
        self.model = model
        c = model.cfg
        self.device = model.device
        self.page_size = page_size
        self.pages = pages
        self.max_batch = max_batch
        if model.prefill_math == "stable" and max_batch > 16:
            raise ValueError("stable mode only supports up to 16 concurrent rows")
        if type(max_batch) is not int or not 1 <= max_batch <= 64:
            raise ValueError("max_batch must be in [1, 64]")
        self.center_keys = center_keys and dtype != "fp16"
        basis = {}
        if self.center_keys:
            # Borrow already resident projection biases and RoPE inputs. One
            # coordinate basis per model, independent of physical page reuse.
            end = c.hidden + c.kv_heads * c.head_dim
            basis = {"key_bias": [b.bias[c.hidden : end] for b in model.blocks], "trig": model.trig}
        if isinstance(dtype, LayerPlan):
            if not self.center_keys:
                raise ValueError("a layer plan requires key correction")
            self.kv = LayerCache(
                dtype, pages, page_size, c.kv_heads, c.head_dim, model.device, **basis
            )
        else:
            self.kv = PagedKV(
                c.layers, pages, page_size, c.kv_heads, c.head_dim, dtype, model.device, **basis
            )
        self.max_context = min(model.context, pages * page_size)
        self.graphs = graphs and model.stream is None
        self.split_head = model.head_type in ("gather", "windowed")
        self.captures: dict[tuple[int, int], Capture] = {}
        self.graph_replays = 0

    def _validate(self, ids, position, pages):
        if getattr(self.model, "closed", False):
            raise RuntimeError("cannot use a closed model or replay its graphs")
        if not ids or not 0 <= position < position + len(ids) <= self.max_context:
            raise ValueError("tokens outside configured context")
        if any(type(t) is not int or not 0 <= t < self.model.cfg.vocab for t in ids):
            raise ValueError("invalid token")
        needed = (position + len(ids) + self.page_size - 1) // self.page_size
        if len(pages) < needed or any(
            type(p) is not int or not 0 <= p < self.pages for p in pages[:needed]
        ):
            raise ValueError("invalid physical page table")
        if len(set(pages[:needed])) != needed:
            raise ValueError("duplicate physical page in one sequence")

    @torch.inference_mode()
    def prefill(self, tokens, position, pages, *, all_logits=False, skip_head=False):
        """Append exactly this known contiguous prompt suffix starting at position."""
        self._validate(tokens, position, pages)
        end = position + len(tokens)
        # Successively larger suffix masks and dense SDPA inputs can strand
        # large size classes in the caching allocator on an 8 GiB card.
        if (
            end > 4096
            and torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
            > 384 * 2**20
        ):
            torch.cuda.empty_cache()
        positions = torch.arange(position, end, dtype=torch.int32, device=self.device)
        table = torch.tensor(
            pages[: math.ceil(end / self.page_size)], device=self.device, dtype=torch.int32
        )
        slots = (
            table.index_select(0, positions // self.page_size) * self.page_size
            + positions % self.page_size
        )
        return self.model.forward(
            self.model.embed_tokens(tokens),
            positions,
            slots,
            table.view(1, -1),
            None,
            self.kv,
            prefill=end,
            all_logits=all_logits,
            skip_head=skip_head,
        )

    @torch.inference_mode()
    def prefill_group(self, suffixes):
        """Process ragged independent suffixes in one set of weight reads.

        Each row's causal limit and page table stay request local. Selecting
        the rows at the end avoids projecting the whole group onto vocabulary.
        """
        if not 1 <= len(suffixes) <= self.max_batch:
            raise ValueError("invalid prompt group size")
        p = self.page_size
        ids, positions, slots, tables, owners, ends = [], [], [], [], [], []
        for i, (tokens, start, pages) in enumerate(suffixes):
            self._validate(tokens, start, pages)
            end = start + len(tokens)
            ids.extend(tokens)
            positions.extend(range(start, end))
            slots.extend(pages[j // p] * p + j % p for j in range(start, end))
            tables.append(pages[: (end + p - 1) // p])
            owners.extend([i] * len(tokens))
            ends.append(len(ids) - 1)
        if len(ids) > 1024 or len(set(slots)) != len(slots):
            raise ValueError("invalid or overlapping packed suffixes")
        width = max(map(len, tables))
        table = torch.tensor(
            [row + [-1] * (width - len(row)) for row in tables],
            dtype=torch.int32,
            device=self.device,
        )
        pos, slot, owner = torch.tensor(
            [positions, slots, owners], dtype=torch.int32, device=self.device
        )
        end_rows = torch.tensor(ends, dtype=torch.int32, device=self.device)
        return self.model.forward(
            self.model.embed_tokens(ids),
            pos,
            slot,
            table.index_select(0, owner),
            pos + 1,
            self.kv,
            prefill=len(ids),
            row_ends=end_rows,
        )

    def _run(self, hidden, meta, *, capture=False):
        b = len(hidden)
        return self.model.forward(
            hidden,
            meta[0],
            meta[1],
            meta[3:].view(b, -1),
            meta[2],
            self.kv,
            _capture_screen=(capture and self.split_head),
        )

    def _capture(self, hidden, meta):
        # Capture and warm up on a non-default stream. Concurrent streams are
        # forbidden by the single-driver contract. Repeated warmups write the
        # same KV for this step and never publish anything to the radix index.
        capture_stream = torch.cuda.Stream(device=self.device)
        current = torch.cuda.current_stream(self.device)
        capture_stream.wait_stream(current)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(capture_stream):
            fixed_x = hidden.clone()
            fixed_meta = meta.clone()
            self._run(fixed_x, fixed_meta, capture=True)
            self._run(fixed_x, fixed_meta, capture=True)
            with torch.cuda.graph(graph, stream=capture_stream):
                logits = self._run(fixed_x, fixed_meta, capture=True)
        current.wait_stream(capture_stream)
        return Capture(graph, fixed_x, fixed_meta, logits)

    @torch.inference_mode()
    def decode(self, ids, positions, tables):
        """Ragged single-token decode. Unused bucket lanes do not write KV."""
        b = len(ids)
        if not 0 < b <= self.max_batch or b != len(positions) or b != len(tables):
            raise ValueError("invalid decode batch")
        p = self.page_size
        bucket = min(self.max_batch, 1 << (b - 1).bit_length()) if self.graphs else b
        length = max(positions) + 1
        capacity = min(512, self.max_context) if length <= 512 else self.max_context
        width = math.ceil(capacity / p)
        slots, rows = [], []
        for token, pos, table in zip(ids, positions, tables):
            self._validate([token], pos, table)
            slots.append(table[pos // p] * p + pos % p)
            row = table[: pos // p + 1]
            rows.extend(row)
            rows.extend([-1] * (width - len(row)))
        if len(set(slots)) != b:
            raise ValueError("two decode requests would write the same physical slot")
        pad = bucket - b
        # One H2D copy for all three metadata vectors and the entire batch table.
        data = (
            list(positions)
            + [0] * pad
            + slots
            + [-1] * pad
            + [pos + 1 for pos in positions]
            + [0] * pad
            + rows
            + [-1] * (width * pad)
        )
        meta = torch.tensor(data, device=self.device, dtype=torch.int32).view(3 + width, bucket)
        hidden = self.model.embed_tokens(list(ids) + [0] * pad)
        if not self.graphs:
            return self._run(hidden, meta)
        key = (bucket, width)
        cap = self.captures.get(key)
        if cap is None:
            cap = self.captures[key] = self._capture(hidden, meta)
        cap.hidden.copy_(hidden)
        cap.meta.copy_(meta)
        cap.graph.replay()
        self.graph_replays += 1
        if self.split_head:
            if self.model.head_type == "windowed":
                return self.model.head(cap.logits[:b])
            # The graph rewrites both the scores and each row's shortlist on
            # every replay. Exclude padding before CPU checkpoint indexing.
            hidden, logits, ids = cap.logits
            return self.model.head.rescore(hidden[:b], logits[:b], ids[:b])
        return cap.logits[:b]

    @torch.inference_mode()
    def warmup(self, batches=(1,), *, long_context=False):
        """Prime before any pages are leased. Invalidates all previous KV."""
        pages = list(range(min(4, self.pages)))
        length = min(64, self.max_context, self.page_size * len(pages))
        greedy(self.prefill([100] * length, 0, pages))
        for b in batches:
            if b > self.max_batch or b > self.pages:
                continue
            self.decode([100] * b, [0] * b, [[i] for i in range(b)])
        if long_context and self.max_context > 512:
            # Prime a real, common prefix once. Each bucket writes only to
            # positions outside that prefix. Retaining a new 512-query scratch
            # arena per capture can otherwise raise the Windows commit peak.
            common = list(range(512 // self.page_size))
            sizes = [b for b in batches if b <= self.max_batch and self.pages >= len(common) + b]
            if sizes:
                self.prefill([100] * 512, 0, common)
                for b in sizes:
                    self.decode(
                        [100] * b, [512] * b, [common + [len(common) + i] for i in range(b)]
                    )
        torch.cuda.synchronize(self.device)
