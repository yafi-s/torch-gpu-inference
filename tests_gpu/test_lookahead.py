"""Accepted tokens always come from current target predictions, including EOS."""

from itertools import product
from types import SimpleNamespace

import torch

from torch_gpu.engine import Engine
from torch_gpu.lookahead import SuffixDraft, verify


def test_verify_every_prefix_and_stop():
    for n in range(1, 5):
        for draft in product(range(3), repeat=n):
            for predictions in product(range(3), repeat=n + 1):
                tokens, accepted = verify(predictions, draft, {2})
                assert tuple(tokens) == predictions[: len(tokens)]
                assert 2 not in tokens[:-1]
                assert 0 <= accepted <= len(draft)
                assert tokens[:accepted] == draft[:accepted]
                assert accepted <= len(tokens) <= accepted + 1
                if len(tokens) < len(predictions):
                    assert tokens[-1] == 2 or tokens[-1] != draft[len(tokens) - 1]


def test_lookup_is_request_local_adaptive_and_periodic():
    d = SuffixDraft([0, 1, 2, 3, 4, 1])
    assert d.propose([2], 4) == [3, 4, 1, 2]
    assert d.propose([2, 3], 5) == [4, 1, 2, 3, 4]
    assert d.propose([2, 3, 6], 3) == []
    assert SuffixDraft([0]).propose([2, 3], 4) == []
    p = SuffixDraft([5] * 3)
    assert p.propose([5], 7) == [5] * 7
    for _ in range(3):
        p.observe(0)
    for _ in range(4):
        assert not p.propose([5], 7)
    assert p.propose([5], 4) == [5] * 4


class Oracle:
    """Predict the next token using the entire causal prefix in mock physical KV."""

    def __init__(self):
        self.model = SimpleNamespace(
            codec=SimpleNamespace(stop_ids={14}), cfg=SimpleNamespace(vocab=16)
        )
        self.max_batch = 8
        self.max_context = 128
        self.page_size = 16
        self.pages = 8
        self.mem = [None] * 128
        self.device = "cpu"

    def target(self, pos):
        if pos == 26:
            return 10
        if pos == 39:
            return 14
        return self.mem[pos] % 4 + 1

    def decode(self, ids, positions, tables):
        for token, pos in zip(ids, positions):
            self.mem[pos] = token
        return torch.eye(16)[[self.target(i) for i in positions]]

    def prefill(self, tokens, position, pages, skip_head):
        self.mem[position : position + len(tokens)] = tokens
        return torch.eye(16)[[self.target(position + len(tokens) - 1)]]


def test_future_garbage_is_never_committed_or_emitted():
    for limit, ignore in [(1, False), (2, False), (17, False), (23, False), (77, True)]:
        results = []
        for width in [0, 1, 3, 7]:
            e = Engine(Oracle(), lookahead=width)
            r = e.submit([1, 2, 3, 4] * 5, limit, ignore_eos=ignore)
            e.run()
            assert len(r.output) <= limit and r.cursor == len(r.prompt) + len(r.output) - 1
            assert r.token_times == sorted(r.token_times)
            assert len(r.token_times) == len(r.output)
            if width > 0 and limit > 10:
                assert e.count["accepted"] > 0
                assert e.count["proposed"] > e.count["accepted"]
            results.append((r.reason, r.output))
            e.close()
        assert all(v == results[0] for v in results)


def test_stochastic_requests_never_use_greedy_drafts():
    e = Engine(Oracle(), lookahead=7)
    r = e.submit([1, 2, 3, 4] * 5, 24, temperature=0.4, seed=3)
    e.run()
    assert e.count["proposed"] == 0 and len(r.output) > 0
    e.close()
