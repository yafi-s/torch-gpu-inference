"""Quick, offline installation check. This does not load model weights."""

from __future__ import annotations

import platform
from pathlib import Path

import torch

from . import kernel_cache
from .attention import PagedKV
from .cuda import module
from .linear import Q4Linear
from .pages import PagePool
from .selection import greedy


def require(ok, detail):
    if not ok:
        raise RuntimeError(detail)


@torch.inference_mode()
def inspect_runtime():
    require(torch.cuda.is_available(), "A CUDA-enabled PyTorch build and NVIDIA GPU are required.")
    torch.set_num_threads(2)
    props = torch.cuda.get_device_properties(0)
    require(props.major >= 8, "This runtime uses Ampere tensor instructions. Select an SM80+ GPU.")
    root = Path(__file__).resolve().parent
    require(
        all(
            (root / "static" / f).is_file() for f in ("index.html", "dashboard.css", "dashboard.js")
        ),
        "Missing console assets",
    )
    with PagePool(8, 16) as pool:
        a = pool.reserve("doc", [5] * 64 + [1], 84)
        pool.publish(a)
        b = pool.reserve("doc", [5] * 64 + [2], 84)
        require(
            b.reused == 64 and a.pages[:4] == b.pages[:4] and pool.stats()["busy"] == 8,
            "Rust lease sharing failed",
        )
        pool.release(a)
        pool.release(b)
        require(pool.stats()["busy"] == 0, "Rust page leak")
    results = {}
    rng = torch.Generator(device="cuda").manual_seed(7)
    for source in sorted((root / "kernels").glob("*.cu")):
        module(source.name)
    x = torch.randn(4, 128, dtype=torch.float16, device="cuda", generator=rng)
    w = Q4Linear.from_fp(torch.randn(64, 128, dtype=torch.float16, device="cuda", generator=rng))
    actual = w(x)
    expected = (x.float() @ w.dequantize().float().t()).half()
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.002)
    require(greedy(actual) == actual.argmax(-1).tolist(), "Greedy token mismatch")
    slots = torch.arange(64, device="cuda", dtype=torch.int32)
    table = torch.tensor([[2, 0, 3, 1]], device="cuda", dtype=torch.int32)
    length = torch.tensor([57], device="cuda", dtype=torch.int32)
    k, v = torch.randn(2, 64, 2, 64, device="cuda", dtype=torch.half, generator=rng)
    q = torch.randn(1, 14, 64, device="cuda", dtype=torch.half, generator=rng)
    for fmt in ("fp16", "int8", "int4"):
        kv = PagedKV(1, 4, 16, 2, 64, fmt)
        kv.store(0, k, v, slots)
        kk, vv = kv.gather(0, table[0], 57)
        got = kv.decode(0, q, table, length)
        want = torch.nn.functional.scaled_dot_product_attention(
            q.reshape(2, 7, 64).float(), kk.transpose(0, 1).float(), vv.transpose(0, 1).float()
        )
        err = (got.float() - want.reshape_as(got)).abs().max().item()
        require(err < 0.005, f"{fmt} paged attention failed: {err}")
        results[fmt] = err
    return {
        "status": "ok",
        "device": props.name,
        "capability": f"{props.major}.{props.minor}",
        "device_mib": round(props.total_memory / 2**20),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "rust_page_reuse_tokens": 64,
        "q4_projection": "passed",
        "greedy": "passed",
        "max_abs_against_reconstructed_fp32": results,
        "model_loaded": False,
        "kernel_cache": {"enabled": kernel_cache.configured() is not None, **kernel_cache.events},
        "network_required": False,
    }
