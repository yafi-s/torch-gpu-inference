"""Lossless metadata packing, including the original CUDA launch geometry."""

import pytest
import torch

from torch_gpu.linear import Q4Linear
from torch_gpu.prefill_linear import _MODES, _VARIANTS, _launch, project

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0),
    reason="requires Ampere or newer",
)


def _same_bits(x, y):
    assert x.dtype == y.dtype == torch.float16
    assert torch.equal(x.view(torch.int16), y.view(torch.int16))


def _metadata_oracle(old):
    # Keep operations wide until the final conversion so a sign bit in either
    # half of a word cannot affect its neighbor. Rows are in logical order.
    data = old.cpu().long()
    scales = data & 0xFFFF
    pairs = scales[..., ::2] | (scales[..., 1::2] << 16)
    zeros = ((data >> 16) & 15) << (4 * torch.arange(8))
    return torch.cat([pairs, zeros.sum(-1, keepdim=True)], dim=-1).int()


def _compact(w):
    initial = w.nbytes
    tiles = w._meta.numel() // 8
    data_ptr = w._data.data_ptr()
    expected = _metadata_oracle(w._meta)
    assert w.compact_() is w
    assert w._data.data_ptr() == data_ptr
    assert w._meta.dtype == torch.int32 and w._meta.is_contiguous()
    assert w.nbytes == initial - tiles * 12 == tiles * 532
    assert torch.equal(w._meta.cpu(), expected)
    ptr = w._meta.data_ptr()
    assert w.compact_() is w
    assert w._meta.data_ptr() == ptr


def test_all_half_bit_patterns_and_zero_codes():
    # Exercise every 16-bit pattern, including signed zeros, subnormals and
    # nonfinite patterns. This checks storage only, without multiplying them.
    groups, n = 8, 8192
    scales = torch.arange(65536).short().view(torch.float16).view(groups, n)
    qz = torch.arange(groups * n // 8).reshape(groups, n // 8)
    qz = ((qz % 16) * 0x11111111).int()
    qw = torch.zeros((groups * 128, n // 8), dtype=torch.int32)
    op = Q4Linear.from_awq(qw, qz, scales)
    _compact(op)
    compact = op._meta.cpu()
    expected = scales.view(torch.int16).reshape(groups, n // 8, 8).transpose(0, 1)
    assert torch.equal(compact[..., :4].contiguous().view(torch.int16), expected)
    assert torch.equal(compact[..., 4], qz.t())


def test_partial_octets_and_dense_tiles(monkeypatch):
    import torch_gpu.linear as impl

    k = 384
    monkeypatch.setattr(impl, "_EXPAND_BYTES", 8 * k * 2)
    rng = torch.Generator().manual_seed(143)
    weight = (torch.randn((37, k), generator=rng) * 0.025).half()
    pieces = [Q4Linear.from_fp(v) for v in weight.split([13, 14, 10])]
    op = Q4Linear.cat(pieces)
    assert not op._meta[-1, :, 5:].any()  # all-zero padded metadata
    act = torch.randn((257, k), generator=rng).half().cuda()
    sizes = [1, 2, 7, 8, 9, 16, 17, 32, 65, 256, 257]
    outputs = [op(act[:m]) for m in sizes]
    ref = op.dequantize()
    _compact(op)
    _same_bits(op.dequantize(), ref)
    for m, expected in zip(sizes, outputs, strict=True):
        _same_bits(op(act[:m]), expected)
    with pytest.raises(ValueError, match="before calling compact_"):
        Q4Linear.cat([op, pieces[0]])


def test_every_decode_and_prefill_variant():
    rng = torch.Generator().manual_seed(944)
    w = Q4Linear.from_fp((torch.randn((512, 1024), generator=rng) * 0.025).half())
    x = torch.randn((67, 1024), generator=rng).half().cuda()

    def run():
        for tile in (1, 8, 16, 32):
            for warps in (4, 8):
                yield w._fused(x[:tile], tile, warps)
        yield w._fused(x, 32, 2)
        for segment, variants in _VARIANTS.items():
            for variant in variants:
                yield _launch(w, x, variant, segment)

    legacy = list(run())
    _compact(w)
    for got, ref in zip(run(), legacy, strict=True):
        _same_bits(got, ref)


@pytest.mark.parametrize(
    "k,n", [(5120, 7168), (5120, 5120), (5120, 27648), (13824, 5120), (3584, 4608)]
)
def test_awq_projection_shapes(k, n):
    from bench.linear import synthetic

    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.cuda.manual_seed(k + n)
        op = synthetic(n, k)
        x = torch.randn((65, k), device="cuda", dtype=torch.float16)
    decode = op(x[:1])
    prefill = [project(op, x, accumulation=mode) for mode in _MODES]
    _compact(op)
    _same_bits(op(x[:1]), decode)
    for mode, expected in zip(_MODES, prefill, strict=True):
        _same_bits(project(op, x, accumulation=mode), expected)


def test_compact_graph_replay_on_side_stream():
    from bench.linear import synthetic

    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.cuda.manual_seed(1948)
        op = synthetic(5120, 5120)
        inputs = torch.randn((2, 1, 5120), device="cuda", dtype=torch.float16)

    def run(x):
        return op(x), project(op, x, short=True, accumulation="fp16_64")

    ref = [run(x) for x in inputs]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        op.compact_()
        buf = inputs[0].clone()
        run(buf)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = run(buf)
        for x, expected in zip(inputs, ref, strict=True):
            buf.copy_(x)
            graph.replay()
            for got, want in zip(result, expected, strict=True):
                _same_bits(got, want)
    torch.cuda.current_stream().wait_stream(stream)
