"""The reference path deliberately knows only the public AutoAWQ GEMM format."""

import json
import os
from pathlib import Path

import pytest
import torch

from torch_gpu.linear import Q4Linear

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
ORDER = [0, 2, 4, 6, 1, 3, 5, 7]


def _pack(v):
    ordered = v.view(*v.shape[:-1], -1, 8)[..., ORDER].long()
    return (ordered << (torch.arange(8) * 4)).sum(-1).int()


def _unpack(w):
    raw = (w[..., None] >> (torch.arange(8) * 4)) & 15
    return raw[..., [0, 4, 1, 5, 2, 6, 3, 7]].flatten(-2)


def _reference(qw, qz, scales):
    groups, n = scales.shape
    delta = _unpack(qw).view(groups, 128, n) - _unpack(qz)[:, None, :]
    return (delta * scales.half()[:, None, :]).view(-1, n).t().contiguous()


def _sample(n, k):
    rng = torch.Generator().manual_seed(n + k)
    q = torch.randint(16, (k, n), generator=rng)
    z = torch.randint(16, (k // 128, n), generator=rng)
    s = (torch.rand((k // 128, n), generator=rng) * 0.01).half()
    return _pack(q), _pack(z), s


def test_awq_layout_known_word():
    w = torch.tensor([[0x76543210, -1]], dtype=torch.int32)
    v = torch.tensor([[0, 4, 1, 5, 2, 6, 3, 7] + [15] * 8])
    assert torch.equal(_unpack(w), v)
    assert torch.equal(_pack(v), w)


def test_invalid_input():
    with pytest.raises(ValueError, match="128"):
        Q4Linear.from_fp(torch.ones(8, 127))
    with pytest.raises(ValueError, match="shapes"):
        qw, qz, s = _sample(8, 128)
        Q4Linear.from_awq(qw, qz, s[:, :4])
    with pytest.raises(ValueError):
        Q4Linear.cat([])


def _check_output(op, ref, sizes):
    # Use FP32 CPU products for independence from both the selected CUDA
    # reduction tree and the cuBLAS reduced-precision accumulation defaults.
    x = torch.randn(
        (max(sizes), op.in_features), generator=torch.Generator().manual_seed(867)
    ).half()
    expected = (x.float() @ ref.float().t()).half()
    gpu_x = x.cuda()
    for m in sizes:
        got = op(gpu_x[:m])
        assert got.is_contiguous() and got.dtype == torch.float16
        if m > 256:
            # Dense prefill follows the installed cuBLAS FP16 reduction policy.
            # Compare against the independently reconstructed matrix on-device.
            expected_dense = torch.nn.functional.linear(gpu_x[:m], ref.cuda())
            torch.testing.assert_close(got, expected_dense, atol=0.001, rtol=0.0015)
        else:
            torch.testing.assert_close(got.cpu(), expected[:m], atol=0.001, rtol=0.0015)


@gpu
@pytest.mark.parametrize(
    "n,k", [(8, 128), (24, 384), (64, 3584), (32, 18944), (4608, 128), (8192, 128)]
)
def test_awq_gemm(n, k):
    src = _sample(n, k)
    w = Q4Linear.from_awq(*src)
    ref = _reference(*src)
    assert torch.equal(w.dequantize().cpu(), ref)
    assert w.nbytes == n * (k // 128) * 68
    _check_output(w, ref, [0, *range(1, 17), 17, 32, 33, 64, 65, 128, 255, 256, 257])


@gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_head_min_max_and_partial_octet(dtype, monkeypatch):
    import torch_gpu.linear as impl

    monkeypatch.setattr(impl, "_PACK_BYTES", 8 * 256 * 2)
    monkeypatch.setattr(impl, "_EXPAND_BYTES", 8 * 256 * 2)
    fp = (torch.randn((29, 256), generator=torch.Generator().manual_seed(600)) * 0.02).to(dtype)
    fp[:3, :] = torch.tensor([[0.0], [0.25], [-0.11]], dtype=dtype)
    parts = [Q4Linear.from_fp(p) for p in fp.split([13, 16])]
    v = fp.half().float().reshape(-1, 128)
    low = v.amin(-1, keepdim=True).clamp(max=0)
    high = v.amax(-1, keepdim=True).clamp(min=0)
    scale = ((high - low) / 15).clamp_min(2**-24).half().float()
    zero = (-low / scale).round().clamp(0, 15)
    q = ((v / scale).round() + zero).clamp(0, 15)
    ref = ((q - zero) * scale).half().view_as(fp)
    op = Q4Linear.cat(parts)
    assert torch.equal(op.dequantize().cpu(), ref)
    _check_output(op, ref, [1, 7, 16, 27, 89, 257])


@gpu
def test_fused_qkv_graph_replay():
    parts = [_sample(n, 384) for n in (48, 8, 8)]
    op = Q4Linear.cat([Q4Linear.from_awq(*p) for p in parts])
    ref = torch.cat([_reference(*p) for p in parts])
    assert torch.equal(op.dequantize().cpu(), ref)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for m in [1, 4, 16]:
            # Contiguous views need not be aligned for uint4 loads.
            x = torch.zeros(m * 384 + 1, device="cuda", dtype=torch.float16)[1:].view(m, 384)
            op(x)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                y = op(x)
            for value in (0.75, -0.25):
                x.fill_(value)
                graph.replay()
                expected = x.cpu().float() @ ref.float().t()
                torch.testing.assert_close(y.cpu(), expected.half(), atol=0.001, rtol=0.0015)
    torch.cuda.current_stream().wait_stream(stream)


@gpu
@pytest.mark.skipif(not os.getenv("QWEN_AWQ_DIR"), reason="set QWEN_AWQ_DIR to a local checkpoint")
def test_real_qwen_key_projection():
    from safetensors import safe_open

    folder = Path(os.environ["QWEN_AWQ_DIR"])
    index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    src = []
    for tensor in ("qweight", "qzeros", "scales"):
        name = "model.layers.0.self_attn.k_proj." + tensor
        # Each retained mmap-backed tensor can commit the entire shard on
        # Windows. This test needs only the three small projection tensors.
        with safe_open(folder / index[name], framework="pt", device="cpu", backend="pread") as f:
            src.append(f.get_tensor(name))
    w = Q4Linear.from_awq(*src)
    ref = _reference(*src)
    assert ref.shape == (512, 3584)
    assert torch.equal(w.dequantize().cpu(), ref)
    _check_output(w, ref, [1, 8, 16, 32, 65, 128, 256, 257])
