"""Exercise admission and publication boundaries without relying on model quality."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from torch_gpu.engine import Engine


class Dummy:
    page_size = 16
    pages = 24
    max_context = 128
    max_batch = 8

    def __init__(self):
        self.model = SimpleNamespace(
            path=Path("dummy"), codec=SimpleNamespace(stop_ids={20}), cfg=SimpleNamespace(vocab=32)
        )
        self.kv = SimpleNamespace(dtype="fp16")
        self.chunks = []

    def prefill(self, ids, start, pages, *, skip_head):
        assert not skip_head
        self.chunks.append((len(ids),))
        return torch.eye(32)[[ids[-1]]]

    def prefill_group(self, requests):
        self.chunks.append(tuple(len(t) for t, _, _ in requests))
        private = set()
        for t, start, pages in requests:
            slots = set(pages[start // 16 :])
            assert not private.intersection(slots)
            private.update(slots)
        return torch.eye(32)[[t[-1] for t, start, pages in requests]]

    def decode(self, ids, positions, pages):
        return torch.eye(32)[ids]


def test_bounded_scoring_rejects_sampling_before_admission():
    driver = Dummy()
    driver.model.head_type = "bounded"
    e = Engine(driver)
    try:
        with pytest.raises(ValueError, match="temperature 0"):
            e.submit([1, 2, 3], 4, temperature=0.2)
        assert not e.busy
        job = e.submit([1, 2, 3], 4)
        e.run()
        assert job.output == [3] * 4
    finally:
        e.close()


@pytest.mark.parametrize("streamed,expected", [(0, 16), (1, 16), (2, 16), (3, 112), (15, 112)])
def test_streamed_body_does_not_reload_for_tiny_adaptive_chunks(streamed, expected):
    driver = Dummy()
    if streamed:
        driver.model.stream = SimpleNamespace(count=streamed, slot_count=min(2, streamed))
    e = Engine(driver, pack_prompts=True, chunk=112)
    try:
        e.controller.decode_ms = 250
        e.controller.prefill_ms_per_token = 1.4
        assert e._prefill_budget(True) == expected
        assert e._prefill_budget(False) == 112
        if streamed > 2:
            e.submit([4] * 20, 6)
            e.step()
            for token in (1, 2, 3):
                e.submit([token] * 35, 4)
            e.step()
            assert driver.chunks[-1] == (35, 35, 35)
            e.run()
            assert not e.pool.stats()["busy"] and e.count["completed"] == 4
    finally:
        e.close()


def test_disjoint_prompts_and_same_text_different_tenants_pack():
    driver = Dummy()
    e = Engine(driver, pack_prompts=True, chunk=64, policy="fifo")
    jobs = [
        e.submit([i] * n, 2, tenant=t)
        for i, n, t in [(1, 17, "x"), (1, 17, "y"), (2, 30, "x"), (3, 10, "x")]
    ]
    e.run()
    assert driver.chunks == [(17, 17, 30), (10,)]
    assert all(j.reused == 0 for j in jobs)
    assert [j.output[0] for j in jobs] == [1, 1, 2, 3]
    assert not e.pool.stats()["busy"]
    e.close()


def test_cold_matching_prompts_are_admitted_after_publication():
    driver = Dummy()
    e = Engine(driver, pack_prompts=True, chunk=128, policy="fifo")
    jobs = [e.submit([8] * 32 + [i] * 3, 4) for i in range(6)]
    e.run()
    assert driver.chunks == [(35,), (3, 3, 3, 3, 3)]
    assert [j.reused for j in jobs] == [0, 32, 32, 32, 32, 32]
    assert e.peaks["saved"] == 10
    assert e.count["packed_prompts"] == 5
    assert all(j.output == [j.prompt[-1]] * 4 for j in jobs)
    e.close()


def test_rejections_reconsidered_after_publication_under_pressure():
    driver = Dummy()
    driver.pages = 5
    e = Engine(driver, pack_prompts=True, chunk=128)
    first = e.submit([4] * 48 + [1] * 3, 6)
    second = e.submit([4] * 48 + [2] * 3, 6)
    e.step()
    assert not second.output
    e.step()
    assert second.reused == 48 and first.reason is None
    assert e.pool.stats()["busy"] == 5
    e.close()
