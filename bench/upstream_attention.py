"""Single-layer comparison against historical vLLM v0.24.0 CUDA kernels.

This is not the vLLM engine, its current backend, or an end-to-end benchmark.
Run python -m bench.upstream_attention_source --fetch first.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import math
import platform
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch
import torch.nn.functional as F

from torch_gpu import cuda
from torch_gpu.attention import PagedKV, _parts

from . import upstream_attention_source as source
from .attention import _errors, _prepare
from .upstream_attention_source import PAGE, PARTITION, THREADS

V1, V2 = "vllm_0_24_0_v1_fp16", "vllm_0_24_0_v2_fp16"
FP16, INT8 = "paged_fp16", "paged_centered_int8"
ATOL = RTOL = 0.002
ALLOCATOR_MIB = 1850


class _Upstream(cuda.Module):
    """Load an in-memory CUBIN. Reuse the project's current-stream launcher."""

    def __init__(self, cubin, symbols):
        self.device = torch.cuda.current_device()
        self.driver, _ = cuda._backend()
        torch.cuda.current_stream(self.device)
        self.handle = cuda.ptr()
        cuda._check(
            self.driver.cuModuleLoadData(ct.byref(self.handle), cubin),
            "cuModuleLoadData",
        )
        self.functions = {}
        for key, lowered in symbols.items():
            self.functions[key] = self.function(lowered)


def _pack(x, slots, pages, key):
    # Source x is in logical token order. Move it to the SAME physical slots as
    # our cache. Upstream FP16 keys are vectorized in 16-byte packets.
    kv, d = x.shape[-2:]
    flat = x.new_zeros(pages * PAGE, kv, d)
    flat.index_copy_(0, slots.long(), x.flatten(0, 1))
    if key:
        return flat.view(pages, PAGE, kv, d // 8, 8).permute(0, 2, 3, 1, 4).contiguous()
    return flat.view(pages, PAGE, kv, d).permute(0, 2, 3, 1).contiguous()


def _upstream_calls(mod, q, k, v, slots, table, lengths):
    """Mirror the FP16, dense, no-ALiBi branches of paged_attention_v1/v2.cu."""
    b, h, d = q.shape
    _, n, kv, _ = k.shape
    pages = table.numel()
    key, value = _pack(k, slots, pages, True), _pack(v, slots, pages, False)
    # Unused FP8 scales and sparse arguments are present in both kernel ABIs.
    scales = torch.ones(2, dtype=torch.float32, device=q.device)
    common = (
        q,
        key,
        value,
        kv,
        1.0 / math.sqrt(d),
        table,
        lengths,
        table.size(1),
        None,
        q.stride(0),
        key.stride(0),
        key.stride(1),
        scales[0],
        scales[1],
        0,
        0,
        0,
        64,
        0,
    )
    out1, out2 = torch.empty_like(q), torch.empty_like(q)
    parts = math.ceil(n / PARTITION)
    sums = torch.empty((b, h, parts), device=q.device, dtype=torch.float32)
    maxima = torch.empty_like(sums)
    temp = q.new_empty((b, h, parts, d))
    grid, block = (h, b, 1), (THREADS, 1, 1)
    output_bytes = 4 * (THREADS // 32 // 2) * d
    smem1 = max(4 * table.size(1) * PAGE, output_bytes)
    smem2 = max(4 * PARTITION, output_bytes)
    # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES as set by upstream v1.
    cuda._check(
        mod.driver.cuFuncSetAttribute(mod.function(f"v1_{d}"), 8, smem1),
        "v1 shared memory",
    )

    def v1():
        mod.launch(f"v1_{d}", grid, block, (out1, *common), smem1)
        return out1

    def v2():
        mod.launch(f"v2_{d}", (h, b, parts), block, (sums, maxima, temp, *common), smem2)
        mod.launch(
            f"reduce_{d}",
            grid,
            block,
            (out2, sums, maxima, temp, lengths, parts),
            8 * parts,
        )
        return out2

    return {V1: v1, V2: v2}, {
        "kv_bytes": key.nbytes + value.nbytes,
        "v2_partitions": parts,
        "v2_scratch_bytes": sums.nbytes + maxima.nbytes + temp.nbytes,
        "dynamic_shared_bytes": {"v1": smem1, "v2": smem2, "reduce": 8 * parts},
    }


def _inputs(batch, n, d, seed):
    # Shape-local seeds make a one-case rerun reproduce its whole-sweep inputs.
    torch.manual_seed(seed + (d * 10 + batch) * 10000 + n)
    kv = 2 if d == 64 else 4
    opts = {"device": "cuda", "dtype": torch.float16}
    q = torch.randn(batch, kv * 7, d, **opts)
    k, v = torch.randn(2, batch, n, kv, d, **opts)
    bias = torch.randn(kv, d, **opts) * 0.5
    # Qwen2.5 unscaled split-half RoPE. Add a nonzero synthetic projection bias
    # BEFORE rotation so the centered-INT8 path must reconstruct it at decode.
    inv = 1.0 / (1_000_000.0 ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    phase = torch.outer(torch.arange(n, dtype=torch.float32), inv)
    trig = torch.cat((phase.cos(), phase.sin()), -1).to(q.device)
    cos, sin = trig[:, None].chunk(2, dim=-1)
    a, b = (k + bias).float().chunk(2, dim=-1)
    k = torch.cat((a * cos - b * sin, b * cos + a * sin), -1).half()
    blocks = math.ceil(n / PAGE)
    table = torch.randperm(batch * blocks, device=q.device, dtype=torch.int32).view(batch, blocks)
    lengths = torch.full((batch,), n, device=q.device, dtype=torch.int32)
    positions = torch.arange(n, device=q.device, dtype=torch.int32)
    slots = table[:, positions // PAGE] * PAGE + positions % PAGE
    return (
        q,
        k,
        v,
        bias.flatten(),
        trig,
        table,
        lengths,
        slots.flatten(),
        positions.repeat(batch),
    )


def _oracle(q, k, v):
    """Explicit FP32 QK, softmax and PV, independent of either page layout."""
    b, _, d = q.shape
    kv = k.size(2)
    query = q.view(b, kv, 7, d).float()
    logits = query @ k.permute(0, 2, 3, 1).float()
    weights = (logits / math.sqrt(d)).softmax(-1)
    return (weights @ v.transpose(1, 2).float()).reshape_as(q)


def _time(replays, args):
    # Cycle every implementation through every timing position. Reverse the
    # base ordering on alternate cycles to vary the preceding workload as well.
    raw = {name: [] for name in replays}
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for event in events:
        event.record()
    events[1].synchronize()
    for rep in range(args.repeats):
        names = list(replays)
        cycle, shift = divmod(rep, len(names))
        if cycle % 2:
            names.reverse()
        for name in names[shift:] + names[:shift]:
            events[0].record()
            replays[name]()
            events[1].record()
            events[1].synchronize()
            raw[name].append(events[0].elapsed_time(events[1]) * 1000 / args.iterations)
    return raw


def case(mod, batch, n, d, args):
    q, k, v, bias, trig, table, lengths, slots, positions = _inputs(batch, n, d, args.seed)
    kv, h = k.size(2), q.size(1)
    dense_k, dense_v = (x.transpose(1, 2).contiguous() for x in (k, v))

    def sdpa():
        # Seven independent queries see the entire prefix for their KV head.
        grouped = q.view(batch, kv, 7, d)
        return F.scaled_dot_product_attention(grouped, dense_k, dense_v).reshape_as(q)

    upstream, layout = _upstream_calls(mod, q, k, v, slots, table, lengths)
    calls = {"sdpa_fp16": sdpa, **upstream}
    caches = {}
    for name, dtype, extra in (
        (FP16, "fp16", {}),
        (INT8, "int8", {"key_bias": [bias], "trig": trig}),
    ):
        cache = PagedKV(1, table.numel(), PAGE, kv, d, dtype, **extra)
        cache.store(0, k.flatten(0, 1), v.flatten(0, 1), slots, positions)
        caches[name] = cache
        calls[name] = lambda cache=cache: cache.decode(0, q, table, lengths)

    reference = _oracle(q, k, v)
    # Gather each row separately to reset logical position to zero for RoPE.
    gathered = [caches[INT8].gather(0, row, n) for row in table]
    rounded = _oracle(q, *(torch.stack(xs) for xs in zip(*gathered)))
    del gathered
    replays, outputs = {}, {}
    for name, fn in calls.items():
        replays[name], outputs[name] = _prepare(fn, args)

    def verify():
        for name, output in outputs.items():
            target = rounded if name == INT8 else reference
            torch.testing.assert_close(
                output.float(),
                target,
                atol=ATOL,
                rtol=RTOL,
                msg=lambda m, name=name: f"{name}: {m}",
            )

    verify()
    for replay in replays.values():
        replay()
    raw = _time(replays, args)
    verify()
    med = {name: statistics.median(samples) for name, samples in raw.items()}
    fastest = min([V1, V2], key=med.get)
    parts = _parts(batch, kv, table.size(1) * PAGE, caches[FP16]._sms)
    print(
        f"B={batch} N={n} D={d} us " + " ".join(f"{k}={v:.2f}" for k, v in med.items()),
        file=sys.stderr,
        flush=True,
    )
    return {
        "batch": batch,
        "tokens": n,
        "head_dim": d,
        "q_heads": h,
        "kv_heads": kv,
        "page_table_and_lengths_bytes": table.nbytes + lengths.nbytes,
        "dense_kv_bytes": dense_k.nbytes + dense_v.nbytes,
        "upstream": layout,
        "paged_kv_bytes": {name: cache.nbytes for name, cache in caches.items()},
        "centered_bias_and_trig_bytes": bias.nbytes + trig.nbytes,
        "paged_splits": parts,
        "paged_scratch_bytes": 4 * batch * h * parts * (d + 2) if parts > 1 else 0,
        "total_vs_fp32": {name: _errors(x, reference) for name, x in outputs.items()},
        "centered_int8_vs_reconstructed_fp32": _errors(outputs[INT8], rounded),
        "median_us": med,
        "raw_us": raw,
        "faster_historical_kernel": fastest,
        "faster_historical_median_over_paged": {name: med[fastest] / med[name] for name in caches},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=source.CACHE)
    p.add_argument("--out", type=Path)
    p.add_argument("--batches", nargs="+", type=int, default=[1, 8])
    p.add_argument("--lengths", nargs="+", type=int, default=[64, 512, 513, 2048, 8192])
    p.add_argument("--dims", nargs="+", type=int, choices=[64, 128], default=[64, 128])
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--seed", type=int, default=947)
    p.set_defaults(graph=True, batch_graph=True)
    args = p.parse_args()
    if not all(1 <= b <= 8 for b in args.batches) or not all(1 <= t <= 8192 for t in args.lengths):
        p.error("This bounded benchmark supports 1–8 rows and 1–8192 tokens")
    if args.repeats <= 0 or args.repeats % 5 or args.iterations <= 0:
        p.error("Use a positive multiple of five repeats and positive iterations")
    if args.out and args.out.exists():
        raise FileExistsError(args.out)
    files = source.sources(args.cache)
    torch.set_float32_matmul_precision("highest")
    props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(ALLOCATOR_MIB * 2**20 / props.total_memory)
    sm = 10 * props.major + props.minor
    cubin, symbols, build = source.compile_kernels(files, sm)
    root = Path(__file__).resolve().parents[1]
    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "scope": "One-layer synthetic GQA decode. Historical CUDA kernels only, not current vLLM or serving.",
        "excludes": "KV writes, layout conversion, compile, graph capture, scheduler, other model operations",
        "upstream": {
            "repo": source.REPO,
            "version": source.VERSION,
            "commit": source.COMMIT,
            "sha256": source.SHA256,
            "build": build,
            "threads": THREADS,
            "partition": PARTITION,
        },
        "local_lf_sha256": {
            path: hashlib.sha256((root / path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for path in (
                "bench/upstream_attention.py",
                "bench/upstream_attention_source.py",
                "bench/attention.py",
                "torch_gpu/attention.py",
                "torch_gpu/cuda.py",
                "torch_gpu/kernels/attention.cu",
            )
        },
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": props.name,
        "sm": sm,
        "allocator_cap_mib": ALLOCATOR_MIB,
        "args": {k: v for k, v in vars(args).items() if k not in ("cache", "out")},
        "page": PAGE,
        "reference": "FP32 matmul (highest) and softmax. INT8 checked on reconstructed KV.",
        "atol": ATOL,
        "rtol": RTOL,
        "rows": [],
    }
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        mod = _Upstream(cubin, symbols)
        for d in args.dims:
            for batch in args.batches:
                for n in args.lengths:
                    record["rows"].append(case(mod, batch, n, d, args))
    record["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    record["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    result = json.dumps(record, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as fp:
            print(result, file=fp)
    else:
        print(result)


if __name__ == "__main__":
    main()
