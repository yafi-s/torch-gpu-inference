"""Compare vLLM's installed FlashAttention 2 paged decode with local GPU decode."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import pynvml as nv
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from torch_gpu.attention import PagedKV, _parts

from .attention import _errors, _prepare
from .upstream_attention import PAGE, _inputs, _oracle, _time

# The first generated token has just been appended to a prefilled prompt.
FIRST_DECODE = ((1, 129), (1, 513), (1, 2049), (4, 513), (8, 129))
STRESS = ((1, 64), (8, 64), (8, 2048), (1, 8192), (8, 8192))
FLASH = "vllm_fa2_fp16"
LOCAL = {"local_fp16": "fp16", "centered_int8": "int8", "centered_int4": "int4"}
CAP_MIB = 1344
ATOL = RTOL = 0.002


class _ObserveFA2(TorchDispatchMode):
    """Confirm that a separate untimed wrapper call reaches the requested CUDA op."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops._vllm_fa2_C.varlen_fwd.default:
            self.calls += 1
        return func(*args, **(kwargs or {}))


def _flash_cache(k, v, slots, pages):
    # vLLM 0.36.0 LBNHC physical layout, one layer, K and V adjacent per head.
    kv, d = k.shape[-2:]
    pool = k.new_zeros((pages, PAGE, kv, 2 * d))
    key, value = pool.split(d, dim=-1)
    for view, source in ((key, k), (value, v)):
        view.flatten(0, 1).index_copy_(0, slots.long(), source.flatten(0, 1))
    return pool


def _reference(q, k, v):
    # Per-row products bound peak memory on long contexts.
    return torch.cat([_oracle(q[i : i + 1], k[i : i + 1], v[i : i + 1]) for i in range(len(q))])


def _rounded(q, cache, table, n):
    rows = []
    for i, pages in enumerate(table):
        key, value = cache.gather(0, pages, n)
        rows.append(_oracle(q[i : i + 1], key[None], value[None]))
    return torch.cat(rows)


def _check(name, output, target):
    torch.testing.assert_close(
        output.float(), target, atol=ATOL, rtol=RTOL, msg=lambda m: f"{name}: {m}"
    )


def _case(wrapper, b, n, d, args):
    q, k, v, bias, trig, table, lengths, slots, positions = _inputs(b, n, d, args.seed)
    kv, h = k.size(2), q.size(1)
    reference = _reference(q, k, v)
    pool = _flash_cache(k, v, slots, table.numel())
    key, value = pool.split(d, dim=-1)
    query_starts = torch.arange(b + 1, dtype=torch.int32, device=q.device)
    out = torch.full_like(q, torch.nan)

    def flash():
        # Same call as the dense single-rank decoder in FlashAttentionImpl.forward.
        wrapper(
            q=q,
            k=key,
            v=value,
            out=out,
            cu_seqlens_q=query_starts,
            max_seqlen_q=1,
            seqused_k=lengths,
            max_seqlen_k=n,
            softmax_scale=d**-0.5,
            causal=True,
            window_size=[-1, -1],
            block_table=table,
            softcap=0.0,
            num_splits=0,
            fa_version=2,
        )
        return out

    with _ObserveFA2() as observed:
        flash()
    if observed.calls != 1:
        raise RuntimeError(f"Expected one FA2 varlen_fwd, observed {observed.calls}")
    _check(FLASH, out, reference)
    calls = {FLASH: flash}
    refs = {FLASH: reference}
    caches = {}
    for name, dtype in LOCAL.items():
        extra = {} if dtype == "fp16" else {"key_bias": [bias], "trig": trig}
        cache = PagedKV(1, table.numel(), PAGE, kv, d, dtype, **extra)
        cache.store(0, k.flatten(0, 1), v.flatten(0, 1), slots, positions)
        refs[name] = reference if not extra else _rounded(q, cache, table, n)
        calls[name] = lambda cache=cache: cache.decode(0, q, table, lengths)
        caches[name] = cache
        _check(name, calls[name](), refs[name])
    del k, v

    replays, outputs, graph_bytes = {}, {}, {}
    for name, fn in calls.items():
        before = torch.cuda.memory_allocated()
        replays[name], outputs[name] = _prepare(fn, args)
        graph_bytes[name] = torch.cuda.memory_allocated() - before
        # Reject stale output even if an eager warmup had the expected result.
        outputs[name].fill_(torch.nan)
        replays[name]()
        _check(name, outputs[name], refs[name])

    raw = _time(replays, args)
    for name, output in outputs.items():
        _check(name, output, refs[name])
    med = {name: statistics.median(samples) for name, samples in raw.items()}
    paired = {name: [f / t for f, t in zip(raw[FLASH], raw[name])] for name in LOCAL}
    parts = _parts(b, kv, table.size(1) * PAGE, cache._sms)
    print(
        f"B={b} N={n} D={d} us " + " ".join(f"{k}={v:.2f}" for k, v in med.items()),
        file=sys.stderr,
        flush=True,
    )
    return {
        "batch": b,
        "tokens": n,
        "head_dim": d,
        "q_heads": h,
        "kv_heads": kv,
        "group": "first_decode" if (b, n) in FIRST_DECODE else "stress",
        "observed_fa2_calls_in_probe": observed.calls,
        "fa2_key_shape": list(key.shape),
        "fa2_key_stride": list(key.stride()),
        "fa2_value_offset": value.storage_offset(),
        "kv_bytes": {FLASH: pool.nbytes, **{k: v.nbytes for k, v in caches.items()}},
        "common_table_and_lengths_bytes": table.nbytes + lengths.nbytes,
        "fa2_query_starts_bytes": query_starts.nbytes,
        "centering_bias_and_trig_bytes": bias.nbytes + trig.nbytes,
        "paged_splits": parts,
        "local_split_scratch_bytes": 4 * b * h * parts * (d + 2) if parts > 1 else 0,
        "graph_torch_allocated_delta_bytes": graph_bytes,
        "kernel_vs_stored_fp32": {k: _errors(x, refs[k]) for k, x in outputs.items()},
        "total_vs_original_fp32": {k: _errors(x, reference) for k, x in outputs.items()},
        "raw_us": raw,
        "median_us": med,
        "median_paired_fa2_over_local": {k: statistics.median(x) for k, x in paired.items()},
        "paired_local_faster_count": {k: sum(r > 1 for r in x) for k, x in paired.items()},
    }


def _state(device):
    return {
        "temp_c": nv.nvmlDeviceGetTemperature(device, nv.NVML_TEMPERATURE_GPU),
        "free_mib": nv.nvmlDeviceGetMemoryInfo(device).free // 2**20,
        "clock_mhz": nv.nvmlDeviceGetClockInfo(device, nv.NVML_CLOCK_GRAPHICS),
    }


def _hashes(interface):
    dist = metadata.distribution("vllm")
    origin = json.loads(dist.read_text("direct_url.json") or "{}")
    base = Path(interface.__file__).resolve().parents[1]
    root = Path(__file__).resolve().parents[1]
    files = (
        Path(interface.__file__),
        Path(interface._vllm_fa2_C.__file__),
        base / "v1/attention/backends/flash_attn.py",
        base / "v1/attention/backends/utils.py",
    )
    return {
        "vllm_version": dist.version,
        "wheel_sha256_from_install_metadata": origin.get("archive_info", {})
        .get("hashes", {})
        .get("sha256"),
        "installed_sha256": {
            p.relative_to(base).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
        },
        "local_lf_sha256": {
            p: hashlib.sha256((root / p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in (
                "bench/flash_compare.py",
                "bench/attention.py",
                "bench/upstream_attention.py",
                "bench/upstream_attention_source.py",
                "torch_gpu/cuda.py",
                "torch_gpu/attention.py",
                "torch_gpu/kernels/attention.cu",
            )
        },
    }


def _run(args, record):
    from vllm.vllm_flash_attn import flash_attn_interface as interface

    if not interface.FA2_AVAILABLE:
        raise RuntimeError(interface.FA2_UNAVAILABLE_REASON)
    record.update(_hashes(interface))
    torch.set_float32_matmul_precision("highest")
    props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(CAP_MIB * 2**20 / props.total_memory)
    device = nv.nvmlDeviceGetHandleByIndex(0)
    record.update(
        driver=nv.nvmlSystemGetDriverVersion(),
        device=props.name,
        sm=10 * props.major + props.minor,
        op_schema=str(torch.ops._vllm_fa2_C.varlen_fwd.default._schema),
        start=_state(device),
    )
    shapes = [(b, n, d) for d in (64, 128) for b, n in FIRST_DECODE + STRESS]
    if args.smoke:
        shapes = [(1, 513, 64), (8, 129, 128), (8, 8192, 128)]
    if args.reverse:
        shapes.reverse()
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for b, n, d in shapes:
            record["active_case"] = [b, n, d]
            before = _state(device)
            if before["temp_c"] >= 83 or before["free_mib"] < 2048:
                raise RuntimeError(f"GPU headroom guard: {before}")
            row = _case(interface.flash_attn_varlen_func, b, n, d, args)
            row.update(gpu_before=before, gpu_after=_state(device))
            record["rows"].append(row)
    del record["active_case"]
    record.update(
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        end=_state(device),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=947)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.set_defaults(iterations=32, repeats=16, graph=True, batch_graph=True)
    args = parser.parse_args()
    record = {
        "started": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "scope": "One-layer synthetic decode, installed vLLM FA2 wrapper and local CUDA kernels",
        "args": {k: v for k, v in vars(args).items() if k != "out"},
        "page": PAGE,
        "allocator_cap_mib": CAP_MIB,
        "atol": ATOL,
        "rtol": RTOL,
        "rows": [],
    }
    with args.out.open("x", encoding="utf-8", newline="\n") as fp:
        nv.nvmlInit()
        try:
            _run(args, record)
            record["status"] = "complete"
        except Exception as exc:
            record.update(status="rejected", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            nv.nvmlShutdown()
            record["finished"] = datetime.now(UTC).isoformat()
            print(json.dumps(record, indent=2, allow_nan=False), file=fp)


if __name__ == "__main__":
    main()
