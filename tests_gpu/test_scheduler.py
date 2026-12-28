from types import SimpleNamespace

import pytest
import torch

from torch_gpu.engine import Engine
from torch_gpu.pages import PagePool
from torch_gpu.scheduler import Candidate, Controller


def test_guard_forces_drain_at_the_bypass_limit():
    with PagePool(6, 16) as pool:
        policy = Controller(pool, bypass_limit=2)
        live = pool.reserve("a", [1], 49)
        queue = [Candidate("large", "b", [1], 64, 0.0), Candidate("small", "c", [3], 10, 0.0)]
        for _ in range(2):
            assert policy.pick(queue, [], 0.1).key == "small"
        assert policy.pick(queue, [], 0.1) is None
        assert policy.last.reason == "drain"
        pool.release(live)
        assert policy.pick(queue, [], 0.1).key == "large"


def test_guard_age_even_when_fifo_would_stall():
    with PagePool(4, 16) as pool:
        controller = Controller(pool, age_ms=10.0)
        live = pool.reserve("red", [3], 32)
        rows = [Candidate("r0", "a", [1], 64, 0.0), Candidate("r1", "b", [1], 16, 0.01)]
        assert controller.pick(rows, [], 0.012) is None
        pool.release(live)
        assert controller.pick(rows, [], 0.013).key == "r0"


def test_physical_marginal_cost_excludes_pinned_shared_prefix():
    with PagePool(16, 16) as pool:
        shared = [1] * 64
        live = pool.reserve("crew", shared + [22] * 32, 104)
        pool.publish(live)
        policy = Controller(pool)
        shared_request = Candidate("reuse", "crew", shared + [4] * 32, 104, 0.01)
        equal = Candidate("other", "other", shared + [4] * 32, 104, 0.01)
        picked = policy.pick([equal, shared_request], [], 0.1)
        assert (picked.key, picked.extra, picked.reused) == ("reuse", 3, 64)
        all_leases = [live]
        for i in range(3):
            lease = pool.reserve("crew", shared + [i] * 32, 104)
            assert lease is not None
            all_leases.append(lease)
        assert pool.stats()["busy"] == 16
        assert pool.reserve("crew", shared + [7] * 32, 104) is None
        for lease in all_leases:
            pool.release(lease)
        assert pool.stats()["busy"] == 0


def test_closed_loop_chunk_monotonicity():
    with PagePool(16, 16) as pool:
        ctl = Controller(pool)
        for _ in range(15):
            ctl.observe("prefill", 400, 100)
        assert ctl.chunk(256, True) <= 32 and ctl.chunk(256, False) == 256
        for _ in range(35):
            ctl.observe("prefill", 8, 256)
        assert ctl.chunk(256, True) == 256


class FakeRunner:
    def __init__(self):
        self.pages, self.page_size, self.max_batch = 8, 16, 4
        self.max_context = 128
        self.model = SimpleNamespace(
            codec=SimpleNamespace(stop_ids={15}), cfg=SimpleNamespace(vocab=16)
        )
        self.kv = SimpleNamespace(dtype="int8")
        self.device = "cpu"
        self.fail = False

    def prefill(self, tokens, position, pages, skip_head=False):
        assert not skip_head
        return torch.eye(16)[[5]]

    def decode(self, ids, positions, tables):
        if self.fail:
            raise ValueError("injected decode failure")
        return torch.eye(16)[[t + 1 for t in ids]]


def test_queue_cancellation_release_after_real_finish_and_failure():
    driver = FakeRunner()
    eng = Engine(driver, chunk=256, max_pending=3)
    initial = eng.submit([3] * 47, 8)
    eng.step()
    assert initial.cursor == 47
    assert initial.output == [5]
    waiting = eng.submit([3] * 47, 8)
    assert eng.cancel(waiting.key)
    follower = eng.submit([3] * 47, 3)
    eng.step()
    assert follower.reused == 32
    assert eng.cancel(initial.key)
    eng.run()
    assert follower.output == [5, 6, 7]
    assert eng.pool.stats()["busy"] == 0
    assert eng.pool.stats()["free"] + eng.pool.stats()["idle"] == driver.pages
    failed = eng.submit([4] * 22, 4)
    eng.step()
    eng.submit([1] * 24, 4)
    driver.fail = True
    with pytest.raises(ValueError, match="injected"):
        eng.step()
    assert not eng.busy and failed.state == "failed"
    assert eng.pool.stats()["busy"] == 0
    with pytest.raises(RuntimeError):
        eng.submit([1], 2)
    eng.close()


def test_no_tenant_crossing_and_cache_clear():
    engine = Engine(FakeRunner(), max_pending=2)
    a = engine.submit([3] * 32, 2, tenant="one")
    b = engine.submit([3] * 32, 2, tenant="two")
    with pytest.raises(OverflowError):
        engine.submit([4], 3)
    engine.run()
    assert a.reused == b.reused == 0
    engine.pool.clear()
    assert engine.pool.stats()["free"] == 8
    engine.close()


def test_subnormal_top_p_cannot_abort_an_unrelated_request():
    e = Engine(FakeRunner())
    ongoing = e.submit([1, 2], 5)
    e.step()
    sampled = e.submit([3], 3, temperature=0.75, top_p=1e-60, seed=18)
    e.run()
    assert not e.failed and e.pool.stats()["busy"] == 0
    assert ongoing.output == [5, 6, 7, 8, 9]
    assert sampled.output == [4, 5, 6]
    e.close()


def test_peaks_precede_release_and_are_resettable():
    e = Engine(FakeRunner(), policy="fifo", sharing=False)
    e.submit([1] * 31, 2)
    e.submit([2] * 31, 2)
    e.run()
    assert e.peaks == {"busy": 4, "logical": 4, "saved": 0}
    assert e.pool.stats()["busy"] == 0
    e.reset_peaks()
    assert not any(e.peaks.values())
    e.close()


def test_head_age_begins_before_first_pick(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("torch_gpu.engine.time.perf_counter", lambda: now[0])
    r = FakeRunner()
    r.max_batch = 1
    e = Engine(r, age_ms=1.0)
    e.submit([1, 2], 1)
    e.run()
    now[0] += 1
    early = e.submit([1] * 95, 1)
    now[0] += 0.002
    e.submit([2], 1)
    assert e.step()[0] is early
    assert e.controller.last.reason == "age"
    e.close()


def test_manual_page_alias_rejected():
    from torch_gpu.runner import Runner

    r = Runner.__new__(Runner)
    r.max_context, r.page_size, r.pages = 128, 16, 8
    r.model = SimpleNamespace(cfg=SimpleNamespace(vocab=100))
    with pytest.raises(ValueError, match="duplicate"):
        r._validate([4] * 17, 0, [0, 0])


def test_runtime_options_are_idle_only_and_packing_clears_old_prefixes():
    e = Engine(FakeRunner())
    e.submit([5] * 36, 2)
    with pytest.raises(ValueError, match="wait"):
        e.tune(True, 0)
    e.run()
    assert e.pool.stats()["cached"] == 2
    e.tune(False, 3)
    assert e.lookahead == 3 and e.pool.stats()["cached"] == 2
    with pytest.raises(ValueError):
        e.tune(True, 4)
    assert not e.pack_prompts and e.pool.stats()["cached"] == 2
    e.tune(True, 2)
    assert e.pack_prompts and e.lookahead == 2 and e.pool.stats()["cached"] == 0
    e.close()
