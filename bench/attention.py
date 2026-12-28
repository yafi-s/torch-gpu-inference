"""One-layer decode benchmark. Run with python -m bench.attention from repo root."""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
from datetime import UTC, datetime

import torch
from torch.nn import functional as F

from torch_gpu.attention import PagedKV, _parts


def _prepare(fn, args):
    for _ in range(5):
        output = fn()
    if not args.graph:
        return fn, output
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(args.iterations if args.batch_graph else 1):
            output = fn()
    graph.replay()
    # Retain the graph and its captured inputs throughout timing.
    return graph.replay, output


def _timed(functions, args):
    samples = {name: [] for name in functions}
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for event in events:
        event.record()
    events[1].synchronize()
    for rep in range(args.repeats):
        # Alternate order to distribute clock / thermal drift between paths.
        names = list(functions)
        if rep % 2:
            names.reverse()
        for name in names:
            fn = functions[name]
            events[0].record()
            for _ in range(1 if args.graph and args.batch_graph else args.iterations):
                fn()
            events[1].record()
            events[1].synchronize()
            samples[name].append(events[0].elapsed_time(events[1]) * 1000 / args.iterations)
    return samples


def _errors(y, reference):
    diff = y.float() - reference.float()
    return {
        "max_abs": diff.abs().max().item(),
        "rmse": diff.square().mean().sqrt().item(),
    }


def case(batch, n, d, args):
    kv = 2 if d == 64 else 4
    h = 7 * kv
    ps = args.page_size
    blocks = math.ceil(n / ps)
    options = {"device": "cuda", "dtype": torch.float16}
    q = torch.randn(batch, h, d, **options)
    k, v = torch.randn(2, batch, n, kv, d, **options)
    table = torch.randperm(batch * blocks, device="cuda", dtype=torch.int32).view(batch, blocks)
    lengths = torch.full((batch,), n, device="cuda", dtype=torch.int32)
    offsets = torch.arange(ps, device="cuda", dtype=torch.int32)
    slots = (table[..., None] * ps + offsets).flatten(1)[:, :n].reshape(-1).contiguous()
    dense_k, dense_v = k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()

    def dense(key, val):
        if args.baseline == "folded":
            # Each query attends the full same prefix independently, so the
            # seven heads sharing one KV head can be the SDPA query dimension.
            grouped = q.view(batch, kv, h // kv, d)
            return F.scaled_dot_product_attention(grouped, key, val).reshape_as(q)
        return F.scaled_dot_product_attention(
            q.unsqueeze(2),
            key,
            val,
            enable_gqa=True,
        ).squeeze(2)

    baseline, reference = _prepare(lambda: dense(dense_k, dense_v), args)
    rows = []
    for dtype in args.formats:
        cache = PagedKV(1, batch * blocks, ps, kv, d, dtype)
        cache.store(0, k.flatten(0, 1), v.flatten(0, 1), slots)
        if n == blocks * ps:
            rounded = cache.gather(0, table.flatten(), batch * n)
            rounded = [x.view(batch, n, kv, d) for x in rounded]
        else:
            gathered = [cache.gather(0, row, n) for row in table]
            rounded = [torch.stack(rows) for rows in zip(*gathered)]
            del gathered
        expected = dense(*(x.transpose(1, 2).contiguous() for x in rounded))
        del rounded
        run, actual = _prepare(lambda cache=cache: cache.decode(0, q, table, lengths), args)
        metrics = _errors(actual, expected)
        drift = _errors(actual, reference)
        raw = _timed({"sdpa": baseline, "paged": run}, args)
        sdpa = statistics.median(raw["sdpa"])
        paged = statistics.median(raw["paged"])
        parts = _parts(batch, kv, blocks * ps, cache._sms)
        row = {
            "batch": batch,
            "tokens": n,
            "q_heads": h,
            "kv_heads": kv,
            "head_dim": d,
            "format": dtype,
            "splits": parts,
            "page_table_bytes": table.nbytes + lengths.nbytes,
            "split_scratch_bytes": 4 * batch * h * parts * (d + 2) if parts > 1 else 0,
            "projected_model_kv_bytes": cache.nbytes * (24 if d == 64 else 28),
            "projection_layers": 24 if d == 64 else 28,
            "allocated_kv_bytes": cache.nbytes,
            "dense_live_kv_bytes": k.nbytes + v.nbytes,
            "kernel_vs_rounded_sdpa": metrics,
            "total_vs_fp16_sdpa": drift,
            "sdpa_us": sdpa,
            "paged_us": paged,
            "speedup": sdpa / paged,
            "raw_us": raw,
        }
        rows.append(row)
        print(
            f"B={batch} T={n} D={d} {dtype} {sdpa:.2f} / {paged:.2f} us "
            f"({sdpa / paged:.2f}x) kernel max {metrics['max_abs']:.5f}",
            file=sys.stderr,
            flush=True,
        )
        del actual, expected, run, cache
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--lengths", type=int, nargs="+", default=[64, 512, 2048, 8192])
    parser.add_argument("--dims", type=int, nargs="+", choices=[64, 128], default=[64, 128])
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=["fp16", "int8", "int4"],
        default=["fp16", "int8", "int4"],
    )
    parser.add_argument("--page-size", type=int, choices=[16, 32], default=16)
    parser.add_argument("--graph", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch-graph", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--baseline", choices=["folded", "gqa"], default="folded")
    parser.add_argument("--seed", type=int, default=947)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if min(*args.batches, *args.lengths, args.iterations, args.repeats) <= 0:
        parser.error("batch, length, iterations and repeats must be positive")
    torch.manual_seed(args.seed)
    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "scope": "single-layer one-token decode, shuffled physical pages, uniform lengths",
        "excludes": "KV writes, dense layout conversion, gather, warmup, graph capture, model",
        "baseline": "torch.nn.functional.scaled_dot_product_attention FP16 "
        + (
            "q.view(batch, kv_heads, 7, head_dim)"
            if args.baseline == "folded"
            else "enable_gqa=True"
        ),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "capability": torch.cuda.get_device_capability(),
        "platform": platform.platform(),
        "command": ["python", "-m", "bench.attention", *sys.argv[1:]],
        "args": vars(args),
        "rows": [],
    }
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for d in args.dims:
            for b in args.batches:
                for n in args.lengths:
                    record["rows"].extend(case(b, n, d, args))
    record["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    print(json.dumps(record, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
