"""Projection tests for the optional aligned prompt path."""

import os

import pytest
import torch

from torch_gpu.linear import Q4Linear
from torch_gpu.prefill_linear import _MODES, _VARIANTS, _launch, project


def _cuda():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("W4A16 prefill requires Ampere or newer")


def test_fallback_before_cuda_or_compile():
    class Stub:
        in_features, out_features = 3584, 4608

    assert project(Stub(), torch.empty((64, 3584), dtype=torch.float16)) is None
    with pytest.raises(ValueError, match="accumulation"):
        project(Stub(), torch.empty(0), accumulation="auto")


def test_every_compiled_tile():
    _cuda()
    rng = torch.Generator().manual_seed(132)
    w = Q4Linear.from_fp((torch.randn((512, 1024), generator=rng) * 0.02).half())
    x = torch.randn((128, 1024), generator=rng).half()
    x[0] = 0
    x[1] = torch.arange(1024) % 15 - 7
    x[2] = 0
    x[2, 701] = 1.0
    ref = x.float() @ w.dequantize().cpu().float().t()
    act = x.cuda()
    for segment, layouts in _VARIANTS.items():
        for config in layouts:
            got = _launch(w, act, config, segment).cpu()
            assert got.shape == ref.shape and got.is_contiguous() and got.dtype == torch.float16
            assert torch.count_nonzero(got[0]) == 0
            if segment == 0:
                torch.testing.assert_close(got, ref.half(), atol=0.0005, rtol=0.0012)
            else:
                # Segmented FP16 rounds every MMA. Test its error over the
                # whole output and check the sparse row independently.
                rel = torch.linalg.vector_norm(got.float() - ref) / torch.linalg.vector_norm(ref)
                assert rel < 0.0015
                torch.testing.assert_close(got[2], ref[2].half(), atol=0, rtol=0)
    assert project(w, act) is None


@pytest.mark.parametrize("n,k", [(3584, 3584), (4608, 3584), (3584, 18944), (37888, 3584)])
def test_target_shapes(n, k):
    _cuda()
    from bench.linear import synthetic

    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.cuda.manual_seed(n + k)
        w = synthetic(n, k)
    # Cover the final feature and both sides of several warp/tile boundaries.
    rows = [0, 7, 8, 15, 16, 31, 32, 127, 128, 255, 256, n - 1]
    ref_weight = w.dequantize()[rows].cpu().float()
    x = torch.randn((1024, k), generator=torch.Generator().manual_seed(n)).half()
    ref = x.float() @ ref_weight.t()
    act = x.cuda()
    for mode, segment in _MODES.items():
        full = project(w, act, accumulation=mode)
        assert full.shape == (1024, n) and full.is_contiguous()
        got = full[:, rows].cpu().float()
        if segment == 0:
            torch.testing.assert_close(got.half(), ref.half(), atol=0.001, rtol=0.0015)
        else:
            rel = torch.linalg.vector_norm(got - ref) / torch.linalg.vector_norm(ref)
            assert rel < 0.0015
        for m in (64, 65, 127, 128, 256, 257, 509, 512, 1023):
            y = project(w, act[:m], accumulation=mode)
            assert y.shape == (m, n) and y.is_contiguous()
            # A ragged final CTA must never read past the prompt or change
            # any valid row. Different tiles preserve each dot-product order.
            assert torch.equal(y, full[:m])
            del y
        del full
    assert project(w, act[:63]) is None
    assert project(w, act[:, ::2]) is None
    assert project(w, act.flatten()[1 : 1 + 64 * k].view(64, k)) is None
    assert project(w, act[:64].float()) is None


def test_replay_and_segment_overflow():
    _cuda()
    # Exact result 128. Intermediate partial sums exceed the FP16 limit
    # even though the inputs, products, and strict output are finite.
    w = Q4Linear.from_fp(torch.ones((3584, 3584), dtype=torch.float16))
    x = torch.full((512, 3584), 4096.0, dtype=torch.float16, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for mode in _MODES:
            x.fill_(4096)
            x[:, 1792:] *= -1
            x[:, 0] += 128
            assert project(w, x, accumulation=mode) is not None
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = project(w, x, accumulation=mode)
            graph.replay()
            if mode == "fp32":
                assert torch.all(result == 128)
            else:
                # Explicitly preserve the overflow limitation. A future fix
                # should change this assertion along with the precision docs.
                assert not torch.isfinite(result).any()
            x.fill_(0.5)
            graph.replay()
            assert torch.all(result == 1792)
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.skipif(not os.getenv("QWEN_AWQ_DIR"), reason="requires local 7B AWQ checkpoint")
def test_first_block_activations():
    _cuda()
    from bench.prefill_linear import _checkpoint

    inputs = _checkpoint(os.environ["QWEN_AWQ_DIR"], 512)
    for op, x in inputs.values():
        rows = torch.arange(0, op.out_features, 89, device="cuda")
        selected = op.dequantize().index_select(0, rows).cpu().float()
        ref = x.cpu().float() @ selected.t()
        for mode, segment in _MODES.items():
            got = project(op, x, accumulation=mode).index_select(1, rows).cpu().float()
            rel = torch.linalg.vector_norm(got - ref) / torch.linalg.vector_norm(ref)
            assert torch.isfinite(got).all()
            assert rel < (0.0008 if not segment else 0.0015)
