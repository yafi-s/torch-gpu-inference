"""Independent CPU oracles for the paged Tensor Core kernels."""

import math

import pytest
import torch

from torch_gpu.attention import PagedKV

cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason="requires SM80+ CUDA",
)
FORMATS = ("fp16", "int8", "int4")


def _rounded(x, dtype):
    if dtype == "fp16":
        return x
    limit = {"int8": 127, "int4": 7}[dtype]
    x = x.float()
    peak = x.abs().amax(-1, keepdim=True)
    codes = (
        (x * (torch.full_like(peak, limit) / peak.clamp_min(1e-30))).round().clamp(-limit, limit)
    )
    return (codes * (peak / limit)).half()


def _dense(q, k, v):
    """Single row. The caller constructs logical K/V before any paging."""
    if not len(k):
        return torch.zeros_like(q)
    heads = torch.arange(len(q)) // (len(q) // k.shape[1])
    scores = torch.einsum("hd,thd->ht", q.float(), k[:, heads].float())
    weights = (scores / math.sqrt(q.shape[1])).softmax(dim=-1)
    return torch.einsum("ht,thd->hd", weights, v[:, heads].float()).half()


def _i32(data):
    return torch.tensor(data, dtype=torch.int32, device="cuda")


def _slots(table, page_size):
    return (table[:, None] * page_size + torch.arange(page_size)).reshape(-1).int()


def _assert_decode(actual, expected):
    assert actual.dtype == torch.float16 and actual.is_contiguous()
    # MMA rounds unnormalized probabilities to FP16 before the value product.
    torch.testing.assert_close(actual.cpu(), expected, atol=1.5e-3, rtol=1.5e-3)


@pytest.mark.parametrize("dtype,per_row", [("fp16", 128), ("int8", 68), ("int4", 36)])
def test_page_accounting(dtype, per_row):
    assert PagedKV.bytes_per_page(3, 32, 2, 64, dtype) == 3 * 32 * 2 * 2 * per_row


@pytest.mark.parametrize(
    "args",
    [
        (0, 1, 16, 1, 64),
        (1, 0, 16, 1, 64),
        (1, 1, 32, 0, 64),
        (1, 1, 8, 1, 64),
        (1, 1, 16, 1, 32),
        (1, 1, 16, 1, 64, "fp8"),
    ],
)
def test_constructor_validation(args):
    with pytest.raises(ValueError):
        PagedKV(*args)


@cuda
@pytest.mark.parametrize("dtype", FORMATS)
@pytest.mark.parametrize("page_size", [16, 32])
@pytest.mark.parametrize("dim", [64, 128])
def test_store_gather_exact_layout_and_layer_isolation(dtype, page_size, dim):
    gen = torch.Generator().manual_seed(781)
    cache = PagedKV(2, 5, page_size, 3, dim, dtype)
    assert cache.nbytes == 5 * PagedKV.bytes_per_page(2, page_size, 3, dim, dtype)
    table = torch.tensor([3, 0, 4, 2])
    n = 3 * page_size + 3
    slots = _slots(table, page_size)[:n]
    order = torch.randperm(n, generator=gen)
    k, v = torch.randn(2, n, 3, dim, generator=gen).half()
    k[0].zero_()
    v[0].fill_(-65504)
    k[1].fill_(2**-24)
    v[1, 0, ::2] = 0
    cache.store(0, k[order].cuda(), v[order].cuda(), slots[order].cuda())
    cache.store(1, v.cuda(), k.cuda(), slots.cuda())
    # All must be ignored safely, even with an odd number of KV heads.
    cache.store(0, v[:3].cuda(), v[:3].cuda(), _i32([-1, -2, 5 * page_size]))
    ids = _i32([*table.tolist(), -1])
    for layer, expected in [(0, (k, v)), (1, (v, k))]:
        for got, want in zip(cache.gather(layer, ids, n), expected):
            assert got.is_contiguous() and got.dtype == torch.float16
            torch.testing.assert_close(got.cpu(), _rounded(want, dtype), atol=0, rtol=0)
    for got in cache.gather(0, ids, 0):
        assert got.shape == (0, 3, dim)


@cuda
@pytest.mark.parametrize("dtype", FORMATS)
@pytest.mark.parametrize("dim,kv,ratio", [(64, 2, 7), (128, 4, 7), (64, 1, 1), (128, 1, 11)])
@pytest.mark.parametrize("page_size,max_len", [(16, 47), (32, 273)])
def test_decode_reordered_ragged_shared_prefix(dtype, dim, kv, ratio, page_size, max_len):
    # All rows share the first physical page, then diverge. One row has no
    # active tokens. The longer case crosses many tiles and the split boundary.
    gen = torch.Generator().manual_seed(212)
    lengths = [max_len, page_size + 1, page_size, page_size - 1, 1, 0]
    b = len(lengths)
    width = math.ceil(max_len / page_size)
    pages = 1 + b * (width - 1)
    cache = PagedKV(1, pages, page_size, kv, dim, dtype)
    order = torch.randperm(pages, generator=gen)
    table = torch.cat([order[:1].expand(b, 1), order[1:].view(b, -1)], dim=1)
    k, v = torch.randn(2, pages * page_size, kv, dim, generator=gen).half()
    q = torch.randn(b, kv * ratio, dim, generator=gen).half()
    cache.store(0, k.cuda(), v.cuda(), torch.arange(len(k), device="cuda", dtype=torch.int32))
    reference = []
    for row, n in enumerate(lengths):
        table[row, math.ceil(n / page_size) :] = -1
        idx = _slots(table[row], page_size)[:n]
        reference.append(_dense(q[row], _rounded(k[idx], dtype), _rounded(v[idx], dtype)))
    actual = cache.decode(0, q.cuda(), table.int().cuda(), _i32(lengths))
    _assert_decode(actual, torch.stack(reference))
    assert torch.count_nonzero(actual[-1]).item() == 0


@cuda
@pytest.mark.parametrize("dtype", FORMATS)
def test_split_stability_long_prefix_and_unwritten_tail(dtype):
    gen = torch.Generator().manual_seed(712)
    n = 8195
    pages = math.ceil(n / 16)
    cache = PagedKV(1, pages, 16, 1, 64, dtype)
    # Poison all unused lanes. Even a single invalid FP16 V leaks through 0*NaN.
    cache.k.fill_(255)
    cache.v.fill_(255)
    if dtype != "fp16":
        cache.k_scale.fill_(float("nan"))
        cache.v_scale.fill_(float("nan"))
    q = torch.full((7, 64), 32, dtype=torch.float16)
    k = torch.full((n, 1, 64), -32, dtype=torch.float16)
    k[[0, 160, 3215, 8194]] = 32
    v = torch.randn(n, 1, 64, generator=gen).half()
    order = torch.randperm(pages, generator=gen)
    cache.store(0, k.cuda(), v.cuda(), _slots(order, 16)[:n].cuda())
    table = order.int().cuda().unsqueeze(0)
    got = cache.decode(0, q[None].cuda(), table, _i32([n]))
    _assert_decode(got[0], _dense(q, _rounded(k, dtype), _rounded(v, dtype)))
    # Uniform logits test the denominator across every active split.
    got = cache.decode(0, torch.zeros_like(q[None], device="cuda"), table, _i32([n]))
    _assert_decode(got[0], _rounded(v, dtype).float().mean(0).expand_as(q).half())


@cuda
@pytest.mark.parametrize("capacity", [32, 256])
def test_capture_and_replay_updates_store_table_lengths_and_query(capacity):
    cache = PagedKV(1, capacity // 16, 16, 1, 64)
    slots = _i32([0, 1])
    table = _i32([[0] + [-1] * (capacity // 16 - 1)])
    lengths = _i32([2])
    q = torch.ones(1, 7, 64, dtype=torch.float16, device="cuda")
    k = torch.ones(2, 1, 64, dtype=torch.float16, device="cuda")
    k[1].neg_()
    v = torch.zeros_like(k)
    v[1].fill_(2)

    def run():
        cache.store(0, k, v, slots)
        return cache.decode(0, q, table, lengths)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = run()
        slots.copy_(_i32([16, 17]))
        table[0, 0] = 1
        v[1].fill_(4)
        q.neg_()
        graph.replay()
        _assert_decode(result, _dense(q[0].cpu(), k.cpu(), v.cpu())[None])
        lengths.zero_()
        graph.replay()
        assert torch.count_nonzero(result).item() == 0
    torch.cuda.current_stream().wait_stream(stream)


@cuda
def test_bad_metadata_and_tensor_contract():
    cache = PagedKV(1, 1, 16, 2, 64)
    q = torch.ones(2, 4, 64, dtype=torch.float16, device="cuda")
    t, lengths = _i32([[-1], [1]]), _i32([100, -3])
    assert not cache.decode(0, q, t, lengths).count_nonzero()
    assert not cache.decode(0, q, t[:, :0], lengths).count_nonzero()
    assert cache.decode(0, q[:0], t[:0], lengths[:0]).shape == q[:0].shape
    for bad in [
        q.float(),
        q.cpu(),
        q[:, :3].contiguous(),
        q.transpose(0, 1),
        q[..., :32],
    ]:
        with pytest.raises(ValueError):
            cache.decode(0, bad, t, lengths)
    with pytest.raises(ValueError):
        cache.decode(0, q, t.long(), lengths)
    with pytest.raises(ValueError):
        cache.decode(0, q, t, lengths[:1])
    with pytest.raises(ValueError):
        cache.gather(0, t[0], 17)
    with pytest.raises(ValueError):
        cache.gather(-1, t[0], 0)
    with pytest.raises(ValueError):
        cache.store(0, q, q, lengths)


@cuda
@pytest.mark.parametrize("n", [1, 513])
def test_full_scale_int4_output_stays_finite(n):
    pages = math.ceil(n / 16)
    cache = PagedKV(1, pages, 16, 1, 64, "int4")
    k = torch.zeros(n, 1, 64, device="cuda", dtype=torch.float16)
    v = torch.full_like(k, 65504)
    v[..., ::2].neg_()
    cache.store(0, k, v, _i32(range(n)))
    out = cache.decode(0, k[:1], _i32([list(range(pages))]), _i32([n]))
    torch.testing.assert_close(out, v[:1], rtol=0, atol=0)


@cuda
@pytest.mark.parametrize("dtype", FORMATS)
def test_long_ragged_decode_shared_physical_table_and_offset_view(dtype):
    gen = torch.Generator().manual_seed(7819)
    n = 3107
    page_size = 32
    pages = math.ceil(n / page_size)
    cache = PagedKV(1, pages, page_size, 4, 128, dtype)
    k, v = torch.randn(2, n, 4, 128, generator=gen).half()
    lengths = [3107, 2328, 2050, 1801, 311, 17, 1, 0]
    q = torch.randn(len(lengths), 28, 128, generator=gen).half()
    order = torch.randperm(pages, generator=gen)
    table = order.int().expand(len(lengths), -1).contiguous().cuda()

    def offset(x):
        storage = torch.empty(x.numel() + 1, dtype=x.dtype, device="cuda")
        return storage[1:].view_as(x).copy_(x)

    cache.store(0, offset(k), offset(v), _slots(order, page_size)[:n].cuda())
    result = cache.decode(0, offset(q), table, _i32(lengths))
    k, v = _rounded(k, dtype), _rounded(v, dtype)
    expected = torch.stack([_dense(q[i], k[:end], v[:end]) for i, end in enumerate(lengths)])
    _assert_decode(result, expected)
