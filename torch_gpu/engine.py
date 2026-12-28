"""Continuous batching with chunked prefill, pinned prefix leases and cancellation."""

from __future__ import annotations

import secrets
import time
from collections import Counter, deque
from dataclasses import dataclass, field

import torch

from .lookahead import SuffixDraft, verify
from .pages import Lease, PagePool
from .reservation import OutputHistory, margins, pages_for, plan_growth, safe_admission
from .runner import Runner
from .scheduler import Candidate, Controller
from .selection import greedy


@dataclass
class Request:
    key: str
    tenant: str
    prompt: list[int]
    limit: int
    submitted: float
    started: float
    temperature: float
    top_p: float
    seed: int
    ignore_eos: bool
    state: str = "queued"
    lease: Lease | None = None
    cursor: int = 0
    reused: int = 0
    restored: int = 0
    initial_pages: int = 0
    output: list[int] = field(default_factory=list)
    token_times: list[float] = field(default_factory=list)
    admitted: float | None = None
    finished: float | None = None
    reason: str | None = None
    rng: torch.Generator | None = None
    draft: SuffixDraft | None = None

    @property
    def total(self):
        # Token N is emitted but never consumed if N is the generation limit.
        return len(self.prompt) + self.limit - 1

    @property
    def ttft_ms(self):
        return 1000 * (self.token_times[0] - self.submitted) if self.token_times else None

    def public(self, now):
        return {
            "id": self.key,
            "tenant": self.tenant,
            "state": self.state,
            "prompt": len(self.prompt),
            "generated": len(self.output),
            "limit": self.limit,
            "reused": self.reused,
            "restored": self.restored,
            "ttft_ms": self.ttft_ms,
            "age_s": (self.finished or now) - self.submitted,
            "started": self.started,
        }


def quantile(values, p):
    if not values:
        return None
    data = sorted(values)
    pos = (len(data) - 1) * p
    i = int(pos)
    return data[i] + (data[min(i + 1, len(data) - 1)] - data[i]) * (pos - i)


class Engine:
    """One driver thread owns all calls. No HTTP handler holds a GPU lease."""

    def __init__(
        self,
        runner: Runner,
        *,
        policy="adaptive",
        chunk=256,
        max_pending=64,
        max_output=512,
        sharing=True,
        host_mib=0,
        host_mode="adaptive",
        lookahead=0,
        pack_prompts=False,
        reservation="full",
        age_ms=750.0,
        bypass_limit=6,
    ):
        if chunk < 1 or chunk > 4096 or max_pending < 1 or max_output < 1:
            raise ValueError("invalid serving bounds")
        self.runner = runner
        stream = getattr(runner.model, "stream", None)
        self.streams_body = stream is not None and stream.count > stream.slot_count
        self.stable = getattr(runner.model, "prefill_math", None) == "stable"
        if self.stable and (runner.max_batch > 16 or chunk > 1024):
            raise ValueError("stable mode requires batch <=16 and chunk <=1024")
        if type(lookahead) is not int or not 0 <= lookahead < min(17, runner.max_batch):
            raise ValueError("lookahead must be 0..16 and smaller than batch capacity")
        self.lookahead = lookahead
        self.pack_prompts = pack_prompts
        if reservation not in ("full", "elastic", "adaptive"):
            raise ValueError("reservation must be full, elastic or adaptive")
        self.elastic = reservation != "full"
        self.output_history = OutputHistory()
        self.reservation = reservation
        self.codec = runner.model.codec
        self.pool = PagePool(runner.pages, runner.page_size, sharing)
        self.archive = None
        if host_mib:
            from .archive import Archive, PageTransfer

            if not sharing:
                raise ValueError("host tier requires prefix sharing")
            self.archive = Archive(
                PageTransfer(runner.kv, host_mib), runner.page_size, mode=host_mode
            )
        self.controller = Controller(self.pool, policy, age_ms=age_ms, bypass_limit=bypass_limit)
        self.chunk, self.max_pending = chunk, max_pending
        self.max_output = min(max_output, runner.max_context)
        self.waiting: dict[str, Request] = {}
        self.active: dict[str, Request] = {}
        self.history = deque(maxlen=64)
        self.count = Counter()
        self._id = 0
        self._ttft = deque(maxlen=512)
        self._tpot = deque(maxlen=4096)
        self._steps = deque(maxlen=4096)
        self._started = time.perf_counter()
        self.failed = False
        self._blocked = None
        self.reset_peaks()

    def reset_peaks(self):
        self.peaks = {"busy": 0, "logical": 0, "saved": 0}
        self._peak_deferred = 0
        self._peak_active = 0
        if self.active:
            self._observe_pages()

    def _observe_pages(self):
        # Observe immediately after admission or extension. A post-step
        # sample can miss the peak when a request stops in the same step.
        physical = self.pool.stats()["busy"]
        logical = sum(len(r.lease.pages) for r in self.active.values())
        self._peak_active = max(self._peak_active, len(self.active))
        if self.elastic:
            promised = sum(pages_for(r.total, self.pool.page_size) for r in self.active.values())
            self._peak_deferred = max(self._peak_deferred, promised - logical)
        for key, value in [("busy", physical), ("logical", logical), ("saved", logical - physical)]:
            self.peaks[key] = max(self.peaks[key], value)

    def check(self, prompt, limit, tenant, temperature=0.0, top_p=1.0, seed=None):
        if self.failed:
            raise RuntimeError("driver failed, restart the engine")
        if not isinstance(tenant, str) or not 1 <= len(tenant.encode("utf8")) <= 256:
            raise ValueError("invalid tenant")
        if type(limit) is not int or not 1 <= limit <= self.max_output:
            raise ValueError("invalid output length")
        if not prompt or len(prompt) + limit > self.runner.max_context:
            raise ValueError(f"prompt plus output must fit {self.runner.max_context} tokens")
        if any(type(t) is not int or not 0 <= t < self.runner.model.cfg.vocab for t in prompt):
            raise ValueError("invalid token ID")
        if not 0 <= temperature <= 2 or not 0 < top_p <= 1:
            raise ValueError("invalid sampling parameters")
        if temperature and getattr(self.runner.model, "head_type", None) == "bounded":
            raise ValueError("use temperature 0 for the bounded greedy output head")
        if seed is not None and (type(seed) is not int or not -(1 << 63) <= seed < (1 << 64)):
            raise ValueError("seed outside generator range")

    def submit(
        self,
        prompt,
        limit,
        *,
        tenant="local",
        temperature=0.0,
        top_p=1.0,
        seed=None,
        ignore_eos=False,
        submitted=None,
    ):
        self.check(prompt, limit, tenant, temperature, top_p, seed)
        if len(self.active) + len(self.waiting) >= self.max_pending:
            self.count["rejected"] += 1
            raise OverflowError("pending queue full")
        now = time.perf_counter()
        when = now if submitted is None else submitted
        self._id += 1
        r = Request(
            f"r{self._id:06d}",
            tenant,
            list(prompt),
            limit,
            when,
            time.time() - (now - when),
            float(temperature),
            float(top_p),
            seed if seed is not None else secrets.randbits(63),
            bool(ignore_eos),
        )
        self.waiting[r.key] = r
        if len(self.waiting) == 1:
            self.controller.update_head(r.key, when)
        return r

    def _initial(self, r):
        if self.reservation == "adaptive":
            return self.output_history.initial(r)
        # A prompt plus one consumed output token is enough to get started.
        return min(r.total, len(r.prompt) + 1) if self.elastic else r.total

    def _margins(self):
        return margins(list(self.active.values()), self.pool.pages, self.pool.page_size)

    def _ready_decoders(self, rows):
        if not self.elastic or not rows:
            return rows
        width = self.pool.page_size
        if all(r.cursor < len(r.lease.pages) * width for r in rows):
            return rows
        active = list(self.active.values())
        need = [
            int(r.state == "decoding" and r.cursor >= len(r.lease.pages) * width) for r in active
        ]
        grants = plan_growth(self._margins(), need)
        ready = []
        for r, required, grant in zip(active, need, grants, strict=True):
            if grant:
                self._extend(r, grant)
            if required and not grant:
                self.count["growth_waits"] += 1
            elif r.state == "decoding":
                ready.append(r)
        if not ready and not any(r.state == "prefill" for r in active):
            raise RuntimeError("no request can make progress in the KV pool")
        return ready

    def _extend(self, r, count):
        if not self.pool.extend(r.lease, count):
            raise RuntimeError("KV extension disagrees with the completion order")
        self.count["growth_calls"] += 1
        self.count["growth_pages"] += count
        self._observe_pages()

    def _admit(self, *, packing=(), remaining=0):
        if len(self.active) >= self.runner.max_batch or not self.waiting:
            return
        if not packing and any(r.state == "prefill" for r in self.active.values()):
            return  # Publish the prefix before reserving another cold duplicate.
        # An extension cannot free any busy pages or increase earlier slack.
        # Publication opens up new hits and explicitly resets this cache.
        state = (self.controller.policy, tuple(self.active), tuple(self.waiting))
        if self._blocked == state:
            return
        queue = [
            Candidate(r.key, r.tenant, r.prompt, self._initial(r), r.submitted)
            for r in self.waiting.values()
        ]
        choice = self.controller.pick(
            queue, [r.tenant for r in self.active.values()], time.perf_counter(), commit=False
        )
        if choice is None:
            if not self.active:
                raise RuntimeError("unservable queue head despite validated capacity")
            self._blocked = state
            return
        self._blocked = None
        r = self.waiting[choice.key]
        if packing:
            if len(r.prompt) - choice.reused > remaining:
                return
            # Let a new prefix owner finish once before admitting its
            # followers. A split or a failed prefill never publishes a write.
            cap = choice.reused + self.runner.page_size
            if (
                self.pool.sharing
                and cap < len(r.prompt)
                and any(
                    prev.tenant == r.tenant
                    and len(prev.prompt) >= cap
                    and prev.prompt[:cap] == r.prompt[:cap]
                    for prev in packing
                )
            ):
                return
        initial = self._initial(r)
        if self.elastic and not safe_admission(
            self._margins(), self.pool.pages, pages_for(initial, self.pool.page_size), choice.extra
        ):
            # Preserve the older requests' completion order. No mutating
            # reservation, hit count or eviction has taken place.
            self._blocked = state
            self.count["reservation_holds"] += 1
            return
        self.controller.record(choice)
        r.lease = self.pool.reserve(r.tenant, r.prompt, initial)
        if r.lease is None or r.lease.reused != choice.reused:
            raise RuntimeError("single-driver probe did not predict reservation")
        r.initial_pages = len(r.lease.pages)
        if self.reservation == "adaptive":
            mode = (
                "predicted_short"
                if r.initial_pages < pages_for(r.total, self.pool.page_size)
                else "predicted_full"
            )
            self.count[mode] += 1
        if self.archive is not None:
            r.restored = self.archive.recall(
                r.tenant, r.prompt, r.lease, self.controller.prefill_ms_per_token
            )
        r.reused = r.cursor = r.lease.reused + r.restored
        r.admitted = time.perf_counter()
        r.state = "prefill"
        self.active[r.key] = self.waiting.pop(r.key)
        self._observe_pages()
        self.controller.update_head(next(iter(self.waiting), None), r.admitted)
        self.count["reused"] += r.reused
        self.count["restored"] += r.restored
        self.count["prompt"] += len(r.prompt)
        return r

    def _prefill_budget(self, competing):
        # A streamed body transfers the same projection bytes on every
        # forward pass. A small chunk cannot meet a latency budget shorter
        # than that fixed cost. Keep the configured cap and amortize the
        # transfer over the available prompt rows. Admission stays adaptive.
        if self.streams_body:
            return self.chunk
        return self.controller.chunk(self.chunk, competing)

    def _plan_group(self, pending, decoders):
        if not self.pack_prompts or pending is None or not self.waiting:
            return []
        budget = min(1024, self._prefill_budget(bool(decoders)))
        group = [pending]
        available = budget - (len(pending.prompt) - pending.cursor)
        while available > 0:
            request = self._admit(packing=group, remaining=available)
            if request is None:
                break
            group.append(request)
            available -= len(request.prompt) - request.cursor
        return group if len(group) > 1 else []

    def _finish(self, r, reason):
        if r.lease is not None:
            self.pool.release(r.lease)
            r.lease = None
        if self.waiting.pop(r.key, None) is not None:
            self.controller.update_head(next(iter(self.waiting), None), time.perf_counter())
        self.active.pop(r.key, None)
        r.state = reason if reason in ("failed", "cancelled") else "done"
        self.count["completed" if r.state == "done" else r.state] += 1
        r.finished = time.perf_counter()
        r.reason = reason
        if self.reservation == "adaptive":
            self.output_history.record(r)
        r.rng = None
        r.draft = None
        self.history.appendleft(r.public(r.finished))

    def cancel(self, key):
        r = self.active.get(key) or self.waiting.get(key)
        if r is None:
            return False
        self._finish(r, "cancelled")
        return True

    def _choose(self, rows, logits):
        if all(r.temperature == 0 for r in rows):
            return greedy(logits)
        values = []
        for r, logit in zip(rows, logits):
            if r.temperature == 0:
                values.append(torch.where(torch.isfinite(logit).all(), logit.argmax(), -1))
                continue
            if r.rng is None:
                r.rng = torch.Generator(device=logit.device).manual_seed(r.seed)
            if not torch.isfinite(logit).all().item():
                raise FloatingPointError("non-finite sampling logits")
            f = logit.float()
            probs = torch.softmax((f - f.max()) / max(1e-6, r.temperature), -1)
            if r.top_p < 1:
                sorted_probs, index = torch.sort(probs, descending=True)
                keep = (sorted_probs.cumsum(0) - sorted_probs) < r.top_p
                # A positive Python float can underflow to zero on conversion
                # to the FP32 device dtype. Top-p always includes the maximum.
                keep[0] = True
                probs = torch.zeros_like(probs).scatter_(0, index, sorted_probs * keep)
            values.append(torch.multinomial(probs, 1, generator=r.rng).view(()))
        result = torch.stack(values).tolist()
        if any(i < 0 for i in result):
            raise FloatingPointError("non-finite logits")
        return result

    def _verify_suffix(self, r):
        """Causal ragged decode can verify several positions of a single lease.

        An incorrect guess and every later slot remain outside the committed
        length. The next step overwrites the first rejected input before reading
        it, and only complete prompt pages ever enter the shared prefix index.
        """
        width = min(self.lookahead, r.limit - len(r.output) - 1)
        if width < 1 or not r.output or r.temperature != 0:
            return False
        if r.draft is None:
            r.draft = SuffixDraft(r.prompt)
        guesses = r.draft.propose(r.output, width)
        if not guesses:
            return False
        n = len(guesses) + 1
        if self.elastic:
            # Draft verification runs only with the entire arena to itself.
            extension = pages_for(r.cursor + n, self.pool.page_size) - len(r.lease.pages)
            if extension > 0:
                self._extend(r, extension)
        logits = self.runner.decode(
            [r.output[-1], *guesses], list(range(r.cursor, r.cursor + n)), [r.lease.pages] * n
        )
        predictions = self._choose([r] * n, logits)
        tokens, hits = verify(predictions, guesses, () if r.ignore_eos else self.codec.stop_ids)
        r.draft.observe(hits)
        now = time.perf_counter()
        self.count["verified_blocks"] += 1
        self.count["proposed"] += n - 1
        self.count["accepted"] += hits
        self.count["generated"] += len(tokens)
        self._steps.append((now, len(tokens)))
        self._tpot.append((now - r.token_times[-1]) * 1000)
        self._tpot.extend([0.0] * (len(tokens) - 1))
        r.cursor += len(tokens)
        r.output.extend(tokens)
        r.token_times.extend([now] * len(tokens))
        if not r.ignore_eos and tokens[-1] in self.codec.stop_ids:
            self._finish(r, "stop")
        elif len(r.output) == r.limit:
            self._finish(r, "length")
        return True

    def _emit(self, rows, logits):
        ids = self._choose(rows, logits)
        now = time.perf_counter()
        self._steps.append((now, len(rows)))
        self.count["generated"] += len(rows)
        for r, token in zip(rows, ids):
            if not r.output:
                # The read-back of all logits/IDs also fences all stores.
                self.pool.publish(r.lease)
                self._blocked = None
                if self.archive is not None:
                    self.archive.save(
                        r.tenant, r.prompt, r.lease, self.controller.prefill_ms_per_token
                    )
                    now = time.perf_counter()
                r.state = "decoding"
                self._ttft.append(1000 * (now - r.submitted))
            else:
                self._tpot.append(1000 * (now - r.token_times[-1]))
            r.output.append(token)
            r.token_times.append(now)
            if not r.ignore_eos and token in self.codec.stop_ids:
                self._finish(r, "stop")
            elif len(r.output) == r.limit:
                self._finish(r, "length")

    @torch.inference_mode()
    def step(self):
        """Advance each decoder once and process at most one prefill chunk.

        Returns the requests which emitted a token, including terminal tokens.
        On device failure all current leases are retired and this engine cannot
        be used to serve another request.
        """
        if self.failed:
            raise RuntimeError("failed driver")
        emitted = []
        try:
            self._admit()
            rows = [r for r in self.active.values() if r.state == "decoding"]
            pending = next((r for r in self.active.values() if r.state == "prefill"), None)
            group = self._plan_group(pending, rows)
            if group:
                pending = None
            if self.elastic:
                rows = self._ready_decoders(rows)
            # A one-token suffix can join the current decode graph immediately.
            if not self.stable and pending and pending.cursor == len(pending.prompt) - 1:
                rows.append(pending)
                pending = None
            if rows:
                start = time.perf_counter()
                if (
                    self.lookahead
                    and len(rows) == 1
                    and len(self.active) == 1
                    and pending is None
                    and not self.waiting
                    and not group
                    and self._verify_suffix(rows[0])
                ):
                    self.controller.observe("decode", 1000 * (time.perf_counter() - start))
                    return rows
                logits = self.runner.decode(
                    [r.output[-1] if r.output else r.prompt[-1] for r in rows],
                    [r.cursor for r in rows],
                    [r.lease.pages for r in rows],
                )
                for r in rows:
                    r.cursor += 1
                self._emit(rows, logits)
                self.controller.observe("decode", 1000 * (time.perf_counter() - start))
                emitted.extend(rows)
            if group:
                start = time.perf_counter()
                suffixes = [(r.prompt[r.cursor :], r.cursor, r.lease.pages) for r in group]
                logits = self.runner.prefill_group(suffixes)
                for r in group:
                    r.cursor = len(r.prompt)
                self._emit(group, logits)
                count = sum(len(item[0]) for item in suffixes)
                self.controller.observe("prefill", 1000 * (time.perf_counter() - start), count)
                self.count["packed_batches"] += 1
                self.count["packed_prompts"] += len(group)
                emitted.extend(group)
            if pending:
                r = pending
                budget = self._prefill_budget(bool(rows))
                end = min(len(r.prompt), r.cursor + budget)
                tokens = r.prompt[r.cursor : end]
                last = end == len(r.prompt)
                start = time.perf_counter()
                logits = self.runner.prefill(tokens, r.cursor, r.lease.pages, skip_head=not last)
                r.cursor = end
                if last:
                    self._emit([r], logits)
                    emitted.append(r)
                else:
                    # Bound outstanding work and observe actual cost before
                    # resizing chunks or servicing a cancellation.
                    torch.cuda.current_stream(self.runner.device).synchronize()
                self.controller.observe(
                    "prefill", 1000 * (time.perf_counter() - start), len(tokens)
                )
            return emitted
        except Exception:
            self.failed = True
            for r in [*self.active.values(), *self.waiting.values()]:
                self._finish(r, "failed")
            raise

    def run(self):
        while self.busy:
            self.step()

    @property
    def busy(self):
        return bool(self.active or self.waiting)

    def clear(self):
        if self.busy:
            raise ValueError("cannot clear while requests are pending")
        self.pool.clear()
        self.output_history.clear()
        if self.archive is not None:
            self.archive.clear()

    def tune(self, pack_prompts, lookahead, reservation=None):
        """Change runtime features only when the driver has no queued work."""
        if self.busy:
            raise ValueError("wait for active and queued requests before changing runtime settings")
        limit = min(16, self.runner.max_batch - 1)
        if (
            type(pack_prompts) is not bool
            or type(lookahead) is not int
            or not 0 <= lookahead <= limit
        ):
            raise ValueError(f"lookahead must be 0 through {limit} and packing must be boolean")
        if reservation is not None and reservation not in ("full", "elastic", "adaptive"):
            raise ValueError("reservation must be full, elastic or adaptive")
        if pack_prompts != self.pack_prompts:
            # Packed prefill can round differently. Keep the old prefix index
            # from leaking a prior numerical configuration into this trial.
            self.clear()
        self.lookahead = lookahead
        self.pack_prompts = pack_prompts
        if reservation is not None:
            if self.reservation != reservation:
                self.output_history.clear()
            self.reservation = reservation
            self.elastic = reservation != "full"

    def close(self):
        for key in list(self.active) + list(self.waiting):
            self.cancel(key)
        self.pool.close()
        if self.archive is not None:
            self.archive.close()

    def snapshot(self):
        now = time.perf_counter()
        while self._steps and now - self._steps[0][0] > 3:
            self._steps.popleft()
        throughput = sum(n for _, n in self._steps) / max(0.25, min(3.0, now - self._started))
        pages = self.pool.stats()
        stats = {
            k: self.count[k]
            for k in (
                "completed",
                "cancelled",
                "failed",
                "rejected",
                "generated",
                "prompt",
                "reused",
                "restored",
                "proposed",
                "accepted",
                "verified_blocks",
                "packed_batches",
                "packed_prompts",
            )
        }
        stats.update(
            active=len(self.active),
            queued=len(self.waiting),
            evictions=pages["evictions"],
            tokens_s=round(throughput, 2),
            ttft_p50_ms=quantile(self._ttft, 0.5),
            ttft_p95_ms=quantile(self._ttft, 0.95),
            tpot_p50_ms=quantile(self._tpot, 0.5),
        )
        active = [r.public(now) for r in [*self.active.values(), *self.waiting.values()]]
        return dict(
            time=time.time(),
            uptime_s=now - self._started,
            model=self.runner.model.path.name,
            kv_dtype=self.runner.kv.dtype,
            kv_layout=str(getattr(self.runner.kv, "plan", self.runner.kv.dtype)),
            policy=self.controller.policy,
            page_size=self.runner.page_size,
            max_active=self.runner.max_batch,
            max_context=self.runner.max_context,
            max_output=self.max_output,
            stats=stats,
            pages=self.pool.snapshot(),
            requests=active + list(self.history),
            controller=self.controller.summary(),
            pool=pages,
            page_peaks=self.peaks.copy(),
            reservation={
                "mode": self.reservation,
                "growth_calls": self.count["growth_calls"],
                "growth_pages": self.count["growth_pages"],
                "growth_waits": self.count["growth_waits"],
                "holds": self.count["reservation_holds"],
                "predicted_short": self.count["predicted_short"],
                "predicted_full": self.count["predicted_full"],
                "peak_unreserved_pages": self._peak_deferred,
                "peak_active": self._peak_active,
                "minimum_slack": min((x.slack for x in self._margins()), default=pages["pages"])
                if self.elastic
                else None,
            },
            runtime={
                "head": getattr(self.runner.model, "head_type", None),
                "vocab_source": getattr(
                    getattr(self.runner.model, "head", None), "vocab_source", None
                ),
                "prompt_math": getattr(self.runner.model, "prefill_math", None),
                "compact_metadata": getattr(self.runner.model, "compact_metadata", False),
                "prompt_attention": getattr(self.runner.model, "prompt_attention", "sdpa"),
                "tiled_attention_calls": getattr(self.runner.model, "tiled_attention_calls", 0),
                "chunk": self.chunk,
                "packing": self.pack_prompts,
                "lookahead": self.lookahead,
                "graph_replays": getattr(self.runner, "graph_replays", 0),
                "precision_retries": getattr(self.runner.model, "precision_retries", 0),
                "gpu_weights_mib": round(getattr(self.runner.model, "weight_bytes", 0) / 2**20, 1),
                "pinned_head_mib": round(
                    getattr(getattr(self.runner.model, "head", None), "host_nbytes", 0) / 2**20, 1
                ),
            },
            archive=self.archive.stats() if self.archive is not None else None,
            vocabulary_windows=(
                self.runner.model.head.stats()
                if getattr(self.runner.model, "head_type", None) == "windowed"
                else None
            ),
            layer_stream=(
                self.runner.model.stream.stats()
                if getattr(self.runner.model, "stream", None) is not None
                else None
            ),
        )
