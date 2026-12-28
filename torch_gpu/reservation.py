"""Progress-safe admission and growth of a fixed set of physical KV pages.

Admitted requests have a completion order. Older requests may finish even
if every younger one keeps its current pages and stops growing. Only full
pages are counted. No item needs to yield, spill or regenerate tokens.
See docs/RESERVATIONS.md for the invariant and proof.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass


class OutputHistory:
    """Bounded tenant-local history of lengths, never tokens or prompt text.

    Use full reservations until two ordinary stops have been seen. A response
    at the length cap is right-censored and may have needed much more space.
    Treat the next requests conservatively while it remains in the window.
    """

    def __init__(self, tenants=256, window=8):
        if type(tenants) is not int or tenants < 1 or type(window) is not int or window < 2:
            raise ValueError("invalid history limits")
        self.tenants = tenants
        self.window = window
        self.samples = OrderedDict()

    def clear(self):
        self.samples.clear()

    def record(self, request):
        if request.ignore_eos or request.reason not in ("stop", "length"):
            return
        history = self.samples.setdefault(request.tenant, deque(maxlen=self.window))
        history.append(len(request.output) if request.reason == "stop" else None)
        self.samples.move_to_end(request.tenant)
        if len(self.samples) > self.tenants:
            self.samples.popitem(last=False)

    def initial(self, request):
        values = self.samples.get(request.tenant)
        if request.ignore_eos or not values or len(values) < 2 or None in values:
            return request.total
        high = max(values)
        # A quarter of headroom, rounded up. Prediction affects the initial
        # reservation only. The full original limit still drives the proof.
        target = (5 * high + 3) // 4
        return min(request.total, len(request.prompt) + target)


@dataclass(frozen=True)
class Margin:
    held: int  # distinct pages pinned by this request and all younger ones
    demand: int  # private extension still required for this request's full cap
    slack: int  # remaining pages after that extension


def pages_for(tokens, width):
    return (tokens + width - 1) // width


def margins(active, capacity, width):
    """Compute a completion certificate from oldest admission to newest.

    Uses physical IDs so duplicate shared prefixes are counted exactly once.
    A request finishing out of order can only remove constraints.
    """
    union = set()
    result = []
    for r in reversed(active):
        allocated = r.lease.pages
        union.update(allocated)
        need = pages_for(r.total, width) - len(allocated)
        spare = capacity - len(union) - need
        if need < 0 or spare < 0:
            raise RuntimeError("invalid KV completion order")
        result.append(Margin(len(union), need, spare))
    return result[::-1]


def safe_admission(current, capacity, initial, extra):
    """Check sufficient space before modifying the Rust pool.

    We do not know which busy IDs are among an incoming request's hits.
    Bound each new suffix union by both the entire post-admission busy
    count and the old suffix plus the incoming logical page count.
    """
    if not 0 <= extra <= initial <= capacity:
        return False
    if not current:
        return True
    all_busy = current[0].held + extra
    return all(min(all_busy, item.held + initial) + item.demand <= capacity for item in current)


def plan_growth(current, needs):
    """Offer each request up to its current deficit, in admission order.

    Each new private page consumes one unit of slack for every earlier
    request. The growing request's own remaining demand decreases by the
    same amount. Later requests' suffixes do not include this page.
    """
    available = None
    grants = []
    for item, requested in zip(current, needs, strict=True):
        if not 0 <= requested <= item.demand:
            raise RuntimeError("requested unneeded KV extension")
        given = requested if available is None else min(requested, available)
        grants.append(given)
        available = item.slack if available is None else min(item.slack, available - given)
    return grants
