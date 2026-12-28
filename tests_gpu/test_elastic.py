"""End-to-end lease growth with an independent causal token oracle."""

import random
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from torch_gpu.engine import Engine
from torch_gpu.reservation import margins


def predict(tokens):
    return (sum((i + 1) * v for i, v in enumerate(tokens)) + len(tokens) * 17) % 63


class SimulatedDriver:
    def __init__(self, pages=9, size=8):
        self.page_size = size
        self.pages = pages
        self.max_batch = 8
        self.max_context = pages * size
        self.cells = [None] * self.max_context
        self.kv = SimpleNamespace(dtype="test")
        self.model = SimpleNamespace(
            path=Path("oracle"), cfg=SimpleNamespace(vocab=64), codec=SimpleNamespace(stop_ids={63})
        )
        self.vocab = torch.eye(64)

    def address(self, table, pos):
        i, k = divmod(pos, self.page_size)
        return table[i] * self.page_size + k

    def compute(self, tokens, start, table):
        for i, t in enumerate(tokens, start):
            self.cells[self.address(table, i)] = t
        prefix = [self.cells[self.address(table, i)] for i in range(start + len(tokens))]
        assert None not in prefix
        return predict(prefix)

    def prefill(self, tokens, start, table, *, skip_head):
        assert not skip_head
        return self.vocab[[self.compute(tokens, start, table)]]

    def prefill_group(self, requests):
        return self.vocab[[self.compute(*x) for x in requests]]

    def decode(self, ids, positions, tables):
        val = []
        for t, pos, table in zip(ids, positions, tables, strict=True):
            val.append(self.compute([t], pos, table))
        return self.vocab[val]


def advance(e):
    before = e.count["generated"]
    emitted = e.step()
    assert emitted and e.count["generated"] > before
    for r in emitted:
        for i in range(max(0, len(r.output) - 8), len(r.output)):
            assert r.output[i] == predict(r.prompt + r.output[:i])
    h = e.pool.stats()
    active = list(e.active.values())
    assert len(active) == h["active"]
    assert h["busy"] == len(set().union(*(set(r.lease.pages) for r in active)))
    assert h["busy"] + h["idle"] + h["free"] == h["pages"]
    limits = margins(active, e.pool.pages, e.pool.page_size)
    assert all(item.slack >= 0 for item in limits)


@pytest.mark.parametrize("sharing", [False, True])
@pytest.mark.parametrize("policy", ["fifo", "prefix", "adaptive"])
@pytest.mark.parametrize("size", [8, 16])
def test_random_bursts_out_of_order_release_and_cancellation(policy, sharing, size):
    rng = random.Random(38051 + size)
    for pages in [5, 9, 17]:
        driver = SimulatedDriver(pages, size)
        engine = Engine(
            driver,
            reservation="elastic",
            pack_prompts=True,
            policy=policy,
            sharing=sharing,
            chunk=512,
        )
        jobs = []
        try:
            maximum = 0
            for i in range(25):
                prompt = [7] * rng.choice([0, size, 2 * size]) + [
                    rng.randrange(11) for _ in range(rng.randint(1, size))
                ]
                limit = rng.randint(1, min(58, driver.max_context - len(prompt)))
                maximum += limit
                jobs.append(engine.submit(prompt, limit, tenant=rng.choice(["a", "b"])))
                if i % 4 == 0:
                    advance(engine)
            for step in range(maximum + 1):
                if not engine.busy:
                    break
                if step % 17 == 9:
                    keys = list(engine.active) + list(engine.waiting)
                    assert engine.cancel(rng.choice(keys))
                if engine.busy:
                    advance(engine)
            assert not engine.busy and not engine.failed
            assert engine.count["completed"] + engine.count["cancelled"] == len(jobs)
            assert all(
                j.reason == "cancelled" or (j.reason == "length" and len(j.output) == j.limit)
                for j in jobs
            )
            assert not engine.pool.stats()["busy"]
        finally:
            engine.close()


def test_tight_headroom_forces_younger_requests_to_wait():
    # Maxima would require 15 pages up front in a six-page pool. Each
    # initial lease needs one page. The oldest can use the last three.
    engine = Engine(SimulatedDriver(6), reservation="elastic", pack_prompts=True, policy="fifo")
    try:
        jobs = [engine.submit([i + 1] * 5, 35) for i in range(3)]
        engine.step()
        assert len(engine.active) == 2
        while engine.busy:
            advance(engine)
        assert [len(j.output) for j in jobs] == [35] * 3
        assert engine.count["growth_waits"] > 0
        assert engine.count["reservation_holds"] > 0
        assert engine.count["growth_pages"] == 12
        assert engine.snapshot()["reservation"]["peak_unreserved_pages"] == 8
        assert engine.peaks["busy"] == 6
    finally:
        engine.close()


def test_reservation_policy_is_idle_only_and_preserves_idle_pages():
    engine = Engine(SimulatedDriver(), pack_prompts=True)
    try:
        engine.submit([2] * 23, 17)
        with pytest.raises(ValueError, match="wait"):
            engine.tune(True, 0, "elastic")
        engine.run()
        before = engine.pool.stats()
        with pytest.raises(ValueError, match="reservation"):
            engine.tune(False, 0, "unknown")
        assert engine.pack_prompts and not engine.elastic
        engine.tune(True, 0, "elastic")
        assert engine.pool.stats() == before
        r = engine.submit([2] * 23, 17)
        engine.run()
        assert r.reused == 16
        assert engine.snapshot()["reservation"]["mode"] == "elastic"
    finally:
        engine.close()


def test_growth_across_lookup_boundaries():
    # A verifying pass can write several adjacent positions at once.
    driver = SimulatedDriver(10, 8)
    e = Engine(driver, reservation="elastic", lookahead=7)
    try:
        # The first prediction is 1, which continues the final cycle.
        r = e.submit([11, 2, 3, 4] + [1, 2, 3, 4] * 5, 48)
        while e.busy:
            advance(e)
        assert len(r.output) == 48 and e.count["growth_pages"] >= 5
        assert e.count["proposed"] > 0
    finally:
        e.close()


def test_adaptive_reservations_reset_and_tenant_isolation():
    driver = SimulatedDriver(12, 8)
    driver.model.codec.stop_ids = set(range(64))
    engine = Engine(driver, reservation="adaptive", policy="fifo")
    try:
        jobs = [engine.submit([i] * 4, 60, tenant="first") for i in range(5)]
        engine.run()
        assert [j.initial_pages for j in jobs] == [8, 8, 1, 1, 1]
        other = engine.submit([7] * 4, 60, tenant="second")
        engine.run()
        assert other.initial_pages == 8
        fixed = engine.submit([8] * 4, 60, tenant="first", ignore_eos=True)
        engine.run()
        assert fixed.initial_pages == 8 and len(fixed.output) == 60
        engine.clear()
        assert not engine.output_history.samples
        engine.submit([7] * 4, 60, tenant="first")
        engine.run()
        assert engine.count["predicted_short"] == 3 and engine.count["predicted_full"] == 5
    finally:
        engine.close()
