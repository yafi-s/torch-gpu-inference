"""Causal alignment, numerical accuracy, launch preconditions and capture."""

import math

import pytest
import torch

from torch_gpu.prompt_attention import prompt_attention


def _inputs(n, length, device):
    rng = torch.Generator(device=device).manual_seed(121 + length)
    kw = dict(device=device, dtype=torch.float16, generator=rng)
    q = torch.randn((n, 28, 128), **kw)
    k = torch.randn((length, 4, 128), **kw)
    v = torch.randn((length, 4, 128), **kw)
    return q, k, v


def _cuda():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("prompt attention requires SM80+")


def _reference(q, k, v):
    n, length = len(q), len(k)
    # Independent CPU FP32 reference. Group siblings by their KV head.
    query = q.float().reshape(n, 4, 7, 128).permute(1, 0, 2, 3).reshape(4, n * 7, 128)
    scores = query @ k.float().permute(1, 2, 0) / math.sqrt(128)
    mask = torch.arange(length)[None, :] > torch.arange(length - n, length)[:, None]
    scores.view(4, n, 7, length).masked_fill_(mask[None, :, None, :], -torch.inf)
    out = scores.softmax(-1) @ v.float().transpose(0, 1)
    return out.reshape(4, n, 7, 128).transpose(0, 1).reshape(n, 28, 128)


def test_preconditions_before_compile():
    q, k, v = _inputs(17, 31, "cpu")
    with pytest.raises(ValueError, match="CUDA device"):
        prompt_attention(q, k, v)
    with pytest.raises(ValueError, match="length"):
        prompt_attention(q[:0], k, v)
    with pytest.raises(ValueError, match="length"):
        prompt_attention(q, k[:16], v[:16])
    with pytest.raises(ValueError, match="expected q"):
        prompt_attention(q[:, :14], k, v)
    with pytest.raises(ValueError, match="expected q"):
        prompt_attention(q, k, v[:-1])


@pytest.mark.parametrize(
    "n,length,scale",
    [
        (1, 1, 1),
        (17, 63, 1),
        (64, 64, 1),
        (65, 128, 1),
        (128, 513, 1),
        (131, 389, 4),
        (1, 4096, 1),
        (65, 4097, 4),
    ],
)
def test_fp32_reference(n, length, scale):
    _cuda()
    q, k, v = _inputs(n, length, "cpu")
    # Force large changes in the running maximum in the final partial tile.
    q.mul_(scale)
    k.mul_(scale)
    if scale > 1:
        k[-1] = q[-1, ::7]
    got = prompt_attention(q.cuda(), k.cuda(), v.cuda())
    assert got.is_contiguous() and got.shape == q.shape and got.dtype == q.dtype
    ref = _reference(q, k, v)
    torch.testing.assert_close(got.cpu().float(), ref, atol=0.001, rtol=0.001)


def test_layout_validation():
    _cuda()
    q, k, v = _inputs(8, 128, "cuda")
    shifted = q.new_empty(q.numel() + 1)[1:].view_as(q)
    for bad in (
        q.float(),
        torch._neg_view(q),
        shifted,
        q.transpose(0, 1).contiguous().transpose(0, 1),
    ):
        with pytest.raises(ValueError, match="aligned FP16"):
            prompt_attention(bad, k, v)


def test_split_graph_reweights_partials_and_respects_tail():
    _cuda()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        q, k, v = _inputs(193, 4129, "cuda")
        q.fill_(4)
        k.zero_()
        k[0].fill_(1)
        v[0].fill_(3)
        v[-1].fill_(-4)
        prompt_attention(q, k, v)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = prompt_attention(q, k, v)
        graph.replay()
        # All rows attend to the first token. The last key then becomes
        # dominant in a separate shard, visible only to the last query.
        assert torch.all(out == 3)
        k[-1].fill_(2)
        graph.replay()
        assert torch.all(out[:-1] == 3)
        assert torch.all(out[-1] == -4)
    torch.cuda.current_stream().wait_stream(stream)


def test_graph_causality_and_grouping():
    _cuda()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        q, k, v = _inputs(129, 258, "cuda")
        q.zero_()
        # Distinct ranges for each head and position exercise both index
        # mappings and every causal cutoff, including the partial last tile.
        v.copy_(
            torch.arange(len(v), device="cuda")[:, None, None]
            + 300 * torch.arange(4, device="cuda")[None, :, None]
        )
        prompt_attention(q, k, v)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = prompt_attention(q, k, v)
        graph.replay()
        expected = torch.arange(len(v) - len(q), len(v), device="cuda")[:, None, None] / 2 + 300 * (
            torch.arange(28, device="cuda")[None, :, None] // 7
        )
        assert torch.equal(out, expected.half().expand_as(out))
        first = out.clone()
        v[-1].add_(1024)
        graph.replay()
        assert torch.equal(first[:-1], out[:-1])
        assert torch.all(out[-1] > first[-1])
    torch.cuda.current_stream().wait_stream(stream)
