"""Offline, single-stream synthetic 7B attention benchmark. Excludes KV gather."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import torch

from torch_gpu.model import Model
from torch_gpu.prompt_attention import prompt_attention


def _sample_reference(q, k, v):
    """Bound reference storage independently of the number of query rows."""
    n, length = len(q), len(k)
    rows = sorted({0, min(n - 1, 63), min(n - 1, 64), n // 2, n - 1})
    idx = torch.tensor(rows, device=q.device)
    x = q[idx].float().view(len(rows), 4, 7, 128).transpose(0, 1).reshape(4, -1, 128)
    scores = x @ k.float().permute(1, 2, 0) / math.sqrt(128)
    future = torch.arange(length, device=q.device)[None, :] > (length - n + idx[:, None])
    scores.view(4, len(rows), 7, length).masked_fill_(future[None, :, None, :], -torch.inf)
    y = scores.softmax(-1) @ v.float().transpose(0, 1)
    return idx, y.reshape(4, len(rows), 7, 128).transpose(0, 1).reshape(-1, 28, 128)


def _measure(fn, inputs, ref, options):
    for _ in range(options.warmup):
        fn(*inputs)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn(*inputs)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    idx, expected = ref
    sampled = out[idx].float()
    torch.testing.assert_close(sampled, expected, atol=0.001, rtol=0.001)
    diff = (sampled - expected).abs()
    error = diff.amax().item()
    worst = (diff / (0.001 + 0.001 * expected.abs())).amax().item()
    relative_l2 = (diff.norm() / expected.norm().clamp_min(1e-30)).item()
    assert torch.isfinite(out).all()
    del out
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(options.repeats):
        start.record()
        for _ in range(options.inner):
            fn(*inputs)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / options.inner)
    return {
        "median_us": median(times),
        "samples_us": times,
        "peak_allocated_delta_bytes_including_output": peak,
        "sample_max_abs_vs_fp32": error,
        "sample_max_fraction_of_tolerance": worst,
        "sample_relative_l2_vs_fp32": relative_l2,
    }


def _case(n, length, options, reverse):
    kw = dict(device="cuda", dtype=torch.float16)
    q = torch.randn((n, 28, 128), **kw)
    k = torch.randn((length, 4, 128), **kw)
    v = torch.randn_like(k)
    ref = _sample_reference(q, k, v)
    row = dict(n=n, length=length, reference_rows=ref[0].tolist(), output_bytes=q.numel() * 2)
    paths = [("sdpa", Model._prompt_attention), ("tiled", prompt_attention)]
    if reverse:
        paths.reverse()
    row["timing_order"] = [name for name, _ in paths]
    for name, fn in paths:
        row[name] = _measure(fn, (q, k, v), ref, options)
    row["speedup"] = row["sdpa"]["median_us"] / row["tiled"]["median_us"]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--length", type=int, nargs="+", default=[512, 4096, 8192])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--inner", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    if min(options.warmup, options.repeats, options.inner) <= 0:
        parser.error("warmup, repeats, inner must all be positive")
    if not 1 <= min(options.batch) <= max(options.batch) <= min(512, min(options.length)):
        parser.error("choose 1 <= batch <= min(length, 512)")
    if max(options.length) > 32768:
        parser.error("length must be <= 32768")
    if options.output and options.output.exists():
        parser.error("output already exists")
    torch.manual_seed(options.seed)
    torch.set_float32_matmul_precision("highest")
    root = Path(__file__).resolve().parents[1] / "torch_gpu"
    config = dict(
        sha256={
            p: hashlib.sha256((root / p).read_bytes()).hexdigest()
            for p in ("kernels/prompt_attention.cu", "prompt_attention.py")
        },
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        timing="eager CUDA events, warm allocator, single stream, excludes gather",
        reference="FP32, TF32 disabled, atol=0.001, rtol=0.001, all heads on reference_rows",
        **{k: v for k, v in vars(options).items() if k != "output"},
    )
    print(json.dumps(config), flush=True)
    results = []
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for length in options.length:
            for n in options.batch:
                row = _case(n, length, options, reverse=bool(len(results) % 2))
                results.append(row)
                print(json.dumps(row, allow_nan=False), flush=True)
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
    if options.output:
        with options.output.open("x", encoding="utf-8") as f:
            json.dump(dict(config=config, cases=results), f, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
