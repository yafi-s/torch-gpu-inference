"""Small CPU regressions for the benchmark. No GPU or download required."""

import math
from pathlib import Path

import pytest
import torch

from . import upstream_attention_source as source
from .upstream_attention import _oracle, _pack


def test_refuse_changed_cache(monkeypatch):
    # Exercise an existing file with an intentionally mismatched source pin.
    path = Path(__file__)
    monkeypatch.setattr(source, "SHA256", {path.name: "0" * 64})
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        source.sources(path.parent, fetch=True)


@pytest.mark.parametrize("kv,d", [(2, 64), (4, 128)])
@pytest.mark.parametrize("n", [1, 16, 17, 513])
def test_partial_page_layout_and_grouping(kv, d, n):
    # Keep batches on disjoint interleaved pages and reverse logical order.
    gen = torch.Generator().manual_seed(733)
    page = source.PAGE
    count = math.ceil(n / page)
    pages = count * 2
    table = torch.arange(pages, dtype=torch.int32).view(count, 2).T.flip(1)
    pos = torch.arange(n, dtype=torch.int32)
    slots = (table[:, pos // page] * page + pos % page).flatten()
    k, v = torch.randn(2, 2, n, kv, d, generator=gen, dtype=torch.float16)
    q = torch.randn(2, kv * 7, d, generator=gen, dtype=torch.float16)
    key, val = _pack(k, slots, pages, True), _pack(v, slots, pages, False)
    assert key.shape == (pages, kv, d // 8, page, 8)
    assert val.shape == (pages, kv, d, page)
    actual = _oracle(q, k, v)
    for row in (0, 1):
        for token in sorted({0, min(n - 1, page - 1), min(n - 1, page), n - 1}):
            block, offset = divmod(token, page)
            idx = table[row, block]
            assert torch.equal(key[idx, :, :, offset, :].reshape(kv, d), k[row, token])
            assert torch.equal(val[idx, :, :, offset], v[row, token])
        # Test both sides of a GQA group boundary with FP64 vector operations.
        for head in (0, 6, 7, 7 * kv - 1):
            logits = k[row, :, head // 7].double() @ q[row, head].double()
            expected = (logits / math.sqrt(d)).softmax(-1) @ v[row, :, head // 7].double()
            torch.testing.assert_close(actual[row, head].double(), expected, atol=1e-6, rtol=1e-6)
