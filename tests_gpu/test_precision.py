from types import SimpleNamespace

import pytest
import torch

from torch_gpu.archive import PageTransfer
from torch_gpu.attention import PagedKV
from torch_gpu.precision import LayerCache, LayerPlan


def test_sensitivity_budget_is_tight_and_monotonic():
    cfg = SimpleNamespace(layers=28, kv_heads=4, head_dim=128)
    order = [*range(1, 28, 2), *range(0, 28, 2)]
    cost = {key: 256 * PagedKV.bytes_per_page(1, 16, 4, 128, key) for key in ["int4", "int8"]}
    assert cost["int4"] * 28 == int(59.5 * 2**20)
    assert cost["int8"] * 28 == int(115.5 * 2**20)
    for k in range(29):
        ceiling = cost["int4"] * k + cost["int8"] * (28 - k)
        exact = LayerPlan.for_budget(cfg, 256, 16, ceiling, order)
        assert exact.formats.count("int4") == k
        assert sum(cost[f] for f in exact.formats) == ceiling
        assert {i for i, f in enumerate(exact.formats) if f == "int4"} == set(order[:k])
        if k < 28:
            lower = LayerPlan.for_budget(cfg, 256, 16, ceiling - 1, order)
            assert lower.formats.count("int4") == k + 1
    with pytest.raises(ValueError):
        LayerPlan.for_budget(cfg, 256, 16, ceiling - 1, order)
    with pytest.raises(ValueError):
        LayerPlan.ranked([1, 1], 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cross_precision_pages_share_addresses_but_never_data():
    torch.manual_seed(451)
    order = LayerPlan(("int4", "int8", "int4", "int8"))
    bias = [torch.randn(128, device="cuda", dtype=torch.half) * 2 for _ in order.formats]
    phase = torch.randn(128, 32, device="cuda")
    trig = torch.cat([phase.cos(), phase.sin()], dim=-1)
    kv = LayerCache(order, 8, 16, 2, 64, "cuda", bias, trig)
    assert kv.nbytes == sum(PagedKV.bytes_per_page(1, 16, 2, 64, k) * 8 for k in order.formats)
    transfer = PageTransfer(kv, 2)
    ids = torch.tensor([2, 5, 3], device="cuda", dtype=torch.int32)
    indices = torch.arange(43, device="cuda", dtype=torch.int32)
    slots = ids[indices // 16] * 16 + indices % 16
    saved = []
    query = torch.randn(1, 14, 64, device="cuda", dtype=torch.half)
    length = torch.tensor([len(indices)], device="cuda", dtype=torch.int32)
    for i in range(4):
        k = torch.randn(43, 2, 64, device="cuda", dtype=torch.half)
        v = torch.randn_like(k) + i
        kv.store(i, k, v, slots, indices)
        saved.append((*kv.gather(i, ids, 43), kv.decode(i, query, ids[None, :], length)))
    transfer.move([2, 5, 3], [4, 0, 9], recall=False)
    for region in kv.regions:
        for tensor in (region.k, region.v, region.k_scale, region.v_scale):
            tensor.zero_()
    transfer.move([7, 6, 0], [4, 0, 9], recall=True)
    ids = torch.tensor([7, 6, 0], device="cuda", dtype=torch.int32)
    for i, row in enumerate(saved):
        actual = (*kv.gather(i, ids, 43), kv.decode(i, query, ids[None, :], length))
        for a, b in zip(actual, row, strict=True):
            assert torch.equal(a, b)
