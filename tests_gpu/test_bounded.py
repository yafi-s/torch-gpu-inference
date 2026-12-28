"""Greedy screening must agree with exhaustive reduction, including ties."""

import pytest
import torch

from torch_gpu.bounded import BoundedHead, exhaustive
from torch_gpu.selection import greedy

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def compare(head, x, w, tile=None):
    out, counts, lo, hi, coarse, ids = head.project(x, audit=True, tile=tile)
    ref = exhaustive(x, w)
    assert torch.all((lo <= ref) & (ref <= hi)).item()
    assert torch.all((lo <= coarse) & (coarse <= hi)).item()
    assert greedy(out) == greedy(ref)
    assert torch.equal(out.amax(-1), ref.amax(-1))
    for i, c in enumerate(counts.tolist()):
        selected = ids[i, :c].long()
        want = torch.where(hi[i] >= lo[i].max())[0]
        if not torch.count_nonzero(x[i]):
            assert c == 0
            assert torch.equal(out[i], ref[i])
            continue
        assert torch.equal(selected.sort().values, want)
        assert torch.equal(ref[i, selected], out[i, selected])
        assert want.numel() >= 1
    return counts


@pytest.mark.parametrize(
    "d,b,n",
    [(512, 1, 15), (1024, 2, 255), (3584, 3, 349), (5120, 8, 77), (8192, 9, 41), (3584, 5, 2511)],
)
def test_all_envelopes(d, b, n):
    torch.manual_seed(934 + d + n)
    w = torch.randn(n, d).mul(0.04).half()
    x = torch.randn(b, d, device="cuda").half()
    w[0] = 0
    w[2, 0] = 0.5
    if n == 2511:
        # Row 2340 crosses a 16 MiB boundary.
        x[0] = w[2340]
    head = BoundedHead(w)
    g = w.cuda()
    for tile in [1, 2, 4, 8]:
        compare(head, x, g, tile)
    assert torch.allclose(g.float().norm(dim=1), g.double().norm(dim=1).float(), atol=1e-4)
    q = head.codes.float() * head.scales.float().repeat_interleave(128, dim=1)
    assert torch.all((g.double() - q.double()).norm(dim=1) <= head.radius.double()).item()


def test_lazy_negative_views_are_resolved_before_passing_raw_addresses():
    w = torch.zeros(8, 512, dtype=torch.half, device="cuda")
    w[0, 0] = 1
    w[1, 0] = -1
    x = torch.ones(1, 512, device="cuda", dtype=torch.half)
    for a, b in ((torch._neg_view(w), x), (w, torch._neg_view(x))):
        assert torch.nn.functional.linear(b, a).argmax().item() == 1
        h = BoundedHead(a)
        assert greedy(h(b)) == [1]
        assert greedy(exhaustive(b, a)) == [1]


def test_ties_and_all_rows_survive():
    torch.manual_seed(313)
    # More candidates than persistent retry blocks, with an exact tie.
    w = torch.randn(1, 512).half().expand(831, -1).clone()
    head = BoundedHead(w)
    x = torch.randn(5, 512, device="cuda", dtype=torch.half)
    counts = compare(head, x, w.cuda())
    assert counts.tolist() == [831] * 5
    assert greedy(head(x)) == [0] * 5
    x.zero_()
    assert greedy(head(x)) == [0] * 5
    compare(head, x, w.cuda())


def test_special_values_and_misalignment():
    w = torch.zeros(256, 512, dtype=torch.half)
    w[2:32, 0] = 2**-24
    w[32:66, 0] = -(2**-24)
    w[77, 0] = 1
    w[80, 0] = 1
    w[80, 1] = 2**-24
    x = torch.ones(3 * 512 + 1, device="cuda", dtype=torch.half)[1:].view(3, 512)
    x[1] *= -1
    x[2] *= 2**-24
    head = BoundedHead(w)
    compare(head, x, w.cuda())
    assert greedy(head(x))[0] == 77
    for bad in [torch.inf, torch.nan]:
        x[0, 10] = bad
        with pytest.raises(FloatingPointError):
            greedy(head(x))
        w[2, 3] = bad
        with pytest.raises(ValueError):
            BoundedHead(w)
    with pytest.raises(ValueError):
        BoundedHead(torch.ones(16, 768, dtype=torch.half))


def test_replay_mutating_inputs():
    torch.manual_seed(442)
    w = torch.randn(392, 1024).mul(0.02).half()
    g = w.cuda()
    x = torch.randn(4, 1024, device="cuda", dtype=torch.half)
    head = BoundedHead(w)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        head(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=s):
            out, counts = head.project(x)
    torch.cuda.current_stream().wait_stream(s)
    for i in range(12):
        x.normal_()
        if i % 4 == 3:
            x.zero_()
        graph.replay()
        assert greedy(out) == greedy(exhaustive(x, g))
        assert bool((counts == 0).all().item()) == (i % 4 == 3)
