"""Check the incremental KV planner against an independent page-set simulation."""

from itertools import combinations, product
from types import SimpleNamespace

from torch_gpu.reservation import OutputHistory, margins, plan_growth, safe_admission


def test_history_is_tenant_scoped_bounded_and_conservative():
    h = OutputHistory(2, 3)

    def job(name, n, reason="stop", ignore_eos=False):
        return SimpleNamespace(
            tenant=name,
            prompt=list(range(38)),
            output=[2] * n,
            reason=reason,
            total=113,
            ignore_eos=ignore_eos,
        )

    x = job("x", 7)
    y = job("y", 9)
    h.record(x)
    assert h.initial(x) == 113
    h.record(job("x", 28, "cancelled"))
    h.record(job("x", 30, "failed"))
    h.record(job("x", 40, "length", True))
    assert h.initial(x) == 113
    h.record(job("x", 8))
    assert h.initial(x) == 48 and h.initial(y) == 113
    assert h.initial(job("x", 40, ignore_eos=True)) == 113
    h.record(job("x", 25, "length"))
    assert h.initial(x) == 113
    for _ in range(3):
        h.record(x)
    assert h.initial(x) == 47
    for row in (y, job("z", 3)):
        h.record(row)
    assert set(h.samples) == {"y", "z"} and h.initial(x) == 113
    h.clear()
    assert not h.samples


def can_complete(capacity, allocations, debts):
    # In oldest-first order, all younger holders stay pinned. Allocate every
    # remaining page to the current request before relinquishing any page.
    for i, demand in enumerate(debts):
        held = set().union(*allocations[i:])
        if len(held) + demand > capacity:
            return False
    return True


def objects(allocations, debts):
    return [
        SimpleNamespace(total=(len(ids) + debt) * 16, lease=SimpleNamespace(pages=list(ids)))
        for ids, debt in zip(allocations, debts, strict=True)
    ]


def test_small_arenas_exhaustive_admission_and_extension():
    capacity = 5
    choices = [
        frozenset(items) for size in [1, 2, 3] for items in combinations(range(capacity), size)
    ]
    reserved = extended = 0
    # Include shared allocations in arbitrary orders, even some that a live
    # radix pool would never produce. Capacity cannot depend on prefix shape.
    for a, b in product(choices, repeat=2):
        for da, db in product(range(4), repeat=2):
            pinned = [a, b]
            debts = [da, db]
            if not can_complete(capacity, pinned, debts):
                continue
            current = margins(objects(pinned, debts), capacity, 16)
            used = a | b
            for arriving in choices:
                extra = len(arriving - used)
                allowed = safe_admission(current, capacity, len(arriving), extra)
                if allowed:
                    # Let the newcomer request the whole arena at maximum.
                    assert can_complete(
                        capacity, [a, b, arriving], [da, db, capacity - len(arriving)]
                    )
                    reserved += 1
            for need in product(range(da + 1), range(db + 1)):
                first, second = plan_growth(current, need)
                assert first == need[0] and 0 <= second <= need[1]
                spare = list(set(range(capacity)) - used)
                assert first + second <= len(spare)
                grown = [a.union(spare[:first]), b.union(spare[first : first + second])]
                assert can_complete(capacity, grown, [da - first, db - second])
                # No earlier claim can be sacrificed for one more grant.
                if second < need[1] and first + second < len(spare):
                    grown[1] = grown[1].union([spare[first + second]])
                    assert not can_complete(capacity, grown, [da - first, db - second - 1])
                extended += 1
    assert reserved > 10000 and extended > 10000


def test_later_claim_protected_even_if_oldest_holds_shared_pages():
    # Only checking the oldest claim would let a short, almost-finished
    # request mask the longer request behind it.
    current = margins(objects([{0, 1}, {0, 2}], [0, 3]), 5, 16)
    assert current[0].slack == 2 and current[1].slack == 0
    assert not safe_admission(current, 5, 1, 1)
    assert not safe_admission(current, 5, 1, 0)  # that hit might be on page 1
    assert plan_growth(current, [0, 1]) == [0, 1]


def test_exclusive_ids_are_counted_once():
    live = objects([{0, 1, 2}, {0, 1, 3}, {0, 1, 4}], [1, 1, 3])
    first, middle, final = margins(live, 6, 16)
    assert [first.held, middle.held, final.held] == [5, 4, 3]
    assert plan_growth([first, middle, final], [1, 1, 1]) == [1, 0, 0]
    assert plan_growth([middle, final], [1, 1]) == [1, 1]
