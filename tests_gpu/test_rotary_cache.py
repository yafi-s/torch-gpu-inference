"""Adversarial tests for position-dependent bias handling and sparse readback."""

import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention

from torch_gpu.attention import PagedKV
from torch_gpu.refine import RefinedHead

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def rotate(bias, angles):
    a, b = bias.float().chunk(2, -1)
    c, s = angles[:, None, :].chunk(2, -1)
    return torch.cat((c * a - s * b, s * a + c * b), -1).half()


def rounded(x, limit):
    scale = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-10) / limit
    return ((x.float() / scale).round().clamp(-limit, limit) * scale).half()


@pytest.mark.parametrize("d,heads", [(64, 2), (128, 4)])
@pytest.mark.parametrize("kind", ["int8", "int4"])
@pytest.mark.parametrize("page_size", [16, 32])
def test_rotary_uses_logical_positions_on_mixed_pages(d, heads, kind, page_size):
    torch.manual_seed(1476)
    n = 139
    bias = torch.randn(heads, d, device="cuda", dtype=torch.float16) * 0.2
    bias[:, 1] = 171
    bias[:, -2] = -207
    phase = torch.outer(
        torch.arange(244, device="cuda").float(),
        1e6 ** (-torch.arange(0, d, 2, device="cuda").float() / d),
    )
    trig = torch.cat((phase.cos(), phase.sin()), dim=1)
    center = rotate(bias, trig[:n])
    k = (torch.randn_like(center) * 0.5 + center).half()
    v = torch.randn_like(k)
    q = torch.randn(3, heads * 7, d, device="cuda", dtype=torch.float16) * 0.05
    kv = PagedKV(1, 19, page_size, heads, d, kind, key_bias=[bias.flatten()], trig=trig)
    pages = torch.randperm(19, dtype=torch.int32, device="cuda")
    pos = torch.arange(n, dtype=torch.int32, device="cuda")
    slots = pages[pos // page_size] * page_size + (pos % page_size)
    for sl in (slice(0, 17), slice(17, 70), slice(70, None)):
        kv.store(0, k[sl], v[sl], slots[sl], pos[sl])
    gk, gv = kv.gather(0, pages, n)
    limit = 127 if kind == "int8" else 7
    want_k = rounded(k - center, limit) + center
    want_v = rounded(v, limit)
    # FMA rounding of the reference rotation may change a tie in one channel.
    assert (gk.float() - want_k.float()).abs().mean() < 0.001
    assert (gv.float() - want_v.float()).abs().mean() < 0.0001
    lengths = torch.tensor([n, 71, 0], dtype=torch.int32, device="cuda")
    out = kv.decode(0, q, pages.expand(3, -1).contiguous(), lengths)
    for idx, size in enumerate((n, 71)):
        ref = scaled_dot_product_attention(
            q[idx].reshape(heads, 7, d).float(),
            gk[:size].transpose(0, 1).float(),
            gv[:size].transpose(0, 1).float(),
        ).reshape(-1, d)
        torch.testing.assert_close(out[idx].float(), ref, atol=0.0015, rtol=0.008)
    assert not torch.count_nonzero(out[2])
    assert kv.nbytes == PagedKV.bytes_per_page(1, page_size, heads, d, kind) * 19


def test_refined_head_tracks_dense_rows_under_graph_replay():
    torch.manual_seed(492)
    h = 1024
    # Cross a slab boundary. Row 8192 starts the second pinned slab.
    w = torch.randn(8400, h, dtype=torch.float16) * 0.05
    head = RefinedHead(w, shortlist=32)
    x = torch.randn(3, h, device="cuda", dtype=torch.float16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            head(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y = head(x)
    torch.cuda.current_stream().wait_stream(stream)
    for row in [8364, 8191, 34]:
        x[0].copy_(w[row])
        graph.replay()
        got = y.clone()
        coarse = head.coarse(x)
        chosen = coarse.topk(head.shortlist, dim=-1).indices
        assert row in chosen[0].tolist()
        selected = w[chosen.cpu()].cuda().float()
        gold = (selected * x[:, None, :].float()).sum(-1).half()
        torch.testing.assert_close(got.gather(1, chosen), gold, atol=0.002, rtol=0.002)
        assert torch.equal(got.scatter(1, chosen, 0.0), coarse.scatter(1, chosen, 0.0))
        assert got.argmax(-1)[0].item() == row
    assert head.host_nbytes == w.nbytes
    assert head.nbytes < w.nbytes * 0.28
