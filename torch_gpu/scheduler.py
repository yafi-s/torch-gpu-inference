"""Online admission over the *physical* Rust page pool, without GPU side effects."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

from .pages import PagePool


@dataclass(frozen=True)
class Candidate:
    key: str
    tenant: str
    tokens: list[int]
    total: int
    submitted: float


@dataclass(frozen=True)
class Decision:
    key: str | None
    reason: str
    pressure: float
    extra: int = 0
    reused: int = 0
    score_ms: float = 0.0


class Controller:
    """A bounded reordering window and a drain rule prevent unbounded bypass.

    FIFO and prefix baselines use the very same page pool. A request waiting
    past the age bound, or bypassed too often, is entitled to the next slot.
    If it cannot fit we temporarily drain existing leases rather than head
    further into cache pressure. This is an admission guarantee assuming each
    active request eventually completes, not a real-time latency bound.
    """

    POLICIES = ("fifo", "prefix", "adaptive")

    def __init__(
        self,
        pool: PagePool,
        policy="adaptive",
        *,
        age_ms=750.0,
        bypass_limit=6,
        lookahead=32,
        step_budget_ms=110.0,
    ):
        self.pool = pool
        if age_ms <= 0 or bypass_limit < 0 or lookahead < 1 or step_budget_ms <= 0:
            raise ValueError("invalid scheduler bounds")
        self.age_ms = age_ms
        self.bypass_limit = bypass_limit
        self.lookahead = lookahead
        self.step_budget_ms = step_budget_ms
        self.prefill_ms_per_token = 0.14
        self.decode_ms = 5.0
        self.page_cost_ms = 0.0
        self.last = None
        self.admissions = Counter()
        self.held_key = None
        self.held_since = None
        self.bypassed = 0
        self.switch(policy)

    def switch(self, policy):
        if policy not in self.POLICIES:
            raise ValueError("unknown policy")
        self.policy = policy

    def update_head(self, key, since):
        """Observe queue transitions even when no slot is available."""
        if self.held_key != key:
            self.held_key, self.bypassed = key, 0
            self.held_since = since if key is not None else None

    def observe(self, kind, ms, tokens=1):
        if ms <= 0 or tokens < 1:
            return
        # Bounded response to a cold compile or a delayed desktop frame.
        if kind == "prefill" and tokens >= 64:
            self.prefill_ms_per_token = 0.8 * self.prefill_ms_per_token + 0.2 * min(
                10.0, ms / tokens
            )
        if kind == "decode":
            self.decode_ms = 0.8 * self.decode_ms + 0.2 * min(ms, 250.0)

    def chunk(self, maximum, competing):
        if self.policy != "adaptive" or not competing:
            return maximum
        budget = max(1.0, self.step_budget_ms - self.decode_ms)
        n = int(budget / max(self.prefill_ms_per_token, 0.001))
        # Bucket the cost estimate to shapes supported by tiled projections.
        # A short tail should not push the controller into a feedback loop
        # where tiny matmuls inflate cost/token and force even smaller chunks.
        alignment = 64 if n >= 64 else 16
        return min(maximum, max(16, n // alignment * alignment))

    def pick(self, waiting, active_tenants, now, *, commit=True):
        if not waiting:
            self.update_head(None, now)
            return None
        head = waiting[0]
        self.update_head(head.key, head.submitted if self.held_key is None else now)
        stats = self.pool.stats()
        pressure = stats["busy"] / stats["pages"]
        # Start the hard bypass timer at the head. The score still includes
        # total queue age. Starting all hard timers at arrival degenerates to
        # FIFO halfway through any burst longer than the threshold.
        overdue = (
            now - self.held_since
        ) * 1000 >= self.age_ms or self.bypassed >= self.bypass_limit
        drain = self.policy == "adaptive" and overdue
        limit = 1 if drain or self.policy == "fifo" else self.lookahead
        choices = []
        occupied = Counter(active_tenants)
        # Time in milliseconds assigned to occupying one additional physical
        # page. Close to saturation another page can displace a whole request.
        page_time = self.pool.page_size * self.prefill_ms_per_token
        self.page_cost_ms = page_time * pressure**2 / max(0.10, 1 - pressure)
        for c in waiting[:limit]:
            p = self.pool.probe(c.tenant, c.tokens, c.total)
            if not p["fits"]:
                continue
            if drain:
                reason, score = "age", 0.0
            elif self.policy == "fifo":
                reason, score = "fifo", 0.0
            elif self.policy == "prefix":
                reason, score = "prefix", float(p["reused"])
            else:
                wait_ms = max(0.0, (now - c.submitted) * 1000)
                prefill = self.prefill_ms_per_token * (len(c.tokens) - p["reused"])
                marginal = self.page_cost_ms * p["extra"]
                tenant_debt = occupied[c.tenant] * self.decode_ms
                score = wait_ms - prefill - marginal - tenant_debt
                reason = "pressure" if pressure >= 0.5 else "latency"
            choices.append(Decision(c.key, reason, pressure, p["extra"], p["reused"], score))
        if not choices:
            self.last = Decision(None, "drain" if drain else "capacity", pressure)
            return None
        # Stable ties: preserve arrival order. A probe never changes the LRU.
        selection = max(choices, key=lambda d: d.score_ms)
        if commit:
            self.record(selection)
        return selection

    def record(self, selection):
        self.last = selection
        self.admissions[selection.reason] += 1
        if selection.key != self.held_key:
            self.bypassed += 1

    def summary(self):
        return {
            "policy": self.policy,
            "admissions": dict(self.admissions),
            "last": asdict(self.last) if self.last else None,
            "prefill_ms_per_token": self.prefill_ms_per_token,
            "decode_ms": self.decode_ms,
            "page_cost_ms": self.page_cost_ms,
            "bypasses": self.bypassed,
        }
