"""Paired scheduling trials on a real model with a fixed-size physical page pool."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

import torch

from torch_gpu.engine import Engine, quantile
from torch_gpu.model import Model
from torch_gpu.runner import Runner


def documents(codec, scenario, seed, count):
    """Generate one trace. Equal lengths have the same total token cost."""
    rng = random.Random(seed)
    tenants = ["a", "b", "c", "d"]
    docs = {}
    rows = []
    for i in range(count):
        owner = tenants[i % 4] if scenario == "mixed" else "a"
        if scenario == "mixed":
            group = (i // 4) % 2 if owner in ["b", "c"] else 0
            size = 384 if owner == "a" else 128 if owner == "b" else 256
        else:
            group = 0 if scenario == "shared" else i
            size = 256
        # Tenant is never implicitly inferred from the text. An identical
        # document in different namespaces must still have disjoint leases.
        key = f"{group:03d}"
        if key not in docs:
            lines = [
                f"{key} {seed} item {j}, priority {j % 7}, queue {j % 3}, costs {100 + j}.\n"
                for j in range(50)
            ]
            docs[key] = codec.encode("".join(lines))
        suffix = codec.encode(
            f" Treat item {i + 21} as a new request. Write a detailed explanation.\n"
        )
        common = docs[key][: size - 16]
        tail = (
            suffix + codec.encode("Begin by outlining your reasoning and considering alternatives.")
        )[:16]
        assert len(tail) == 16
        tokens = common + tail
        rows.append((owner, tokens, (16, 32, 48, 64)[(i // 4 + i) % 4]))
    rng.shuffle(rows)
    return rows


def trial(runner, trace, policy, prepare, seed, scenario, share, age, pack=False):
    e = Engine(
        runner,
        policy=policy,
        sharing=share,
        chunk=256,
        max_pending=128,
        age_ms=age,
        pack_prompts=pack,
    )

    def once():
        torch.cuda.synchronize()
        e.reset_peaks()
        packed = e.count["packed_prompts"]
        start = time.perf_counter()
        requests = [
            e.submit(prompt, limit, tenant=tenant, ignore_eos=True, submitted=start)
            for tenant, prompt, limit in trace
        ]
        steps = 0
        while e.busy:
            e.step()
            steps += 1
        elapsed = time.perf_counter() - start
        assert all(len(r.output) == r.limit and r.reason == "length" for r in requests)
        assert e.pool.stats()["busy"] == 0
        details = []
        for r in requests:
            details.append(
                dict(
                    tenant=r.tenant,
                    prompt=len(r.prompt),
                    output=r.limit,
                    sha256=hashlib.sha256(json.dumps(r.output).encode()).hexdigest(),
                    wait_ms=1000 * (r.admitted - start),
                    ttft_ms=r.ttft_ms,
                    elapsed_ms=1000 * (r.finished - start),
                    reused=r.reused,
                )
            )
        return {
            "seconds": elapsed,
            "steps": steps,
            "peak_busy_pages": e.peaks["busy"],
            "peak_logical_pages": e.peaks["logical"],
            "max_saved_pages": e.peaks["saved"],
            "packed_prompts": e.count["packed_prompts"] - packed,
            "rows": details,
            "admissions": dict(e.controller.admissions),
        }

    try:
        if prepare:
            once()
        base = e.pool.stats()
        e.controller.admissions.clear()
        result = once()
        observed = e.pool.stats()
        rows = result["rows"]
        ttfts = [r["ttft_ms"] for r in rows]
        result.update(
            scenario=scenario,
            seed=seed,
            policy=policy if share else "no-share",
            warm=prepare,
            pages=e.pool.pages,
            evictions=observed["evictions"] - base["evictions"],
            reused=sum(r["reused"] for r in rows),
            prompt=sum(r["prompt"] for r in rows),
            output_tps=sum(r["output"] for r in rows) / result["seconds"],
            completions_s=len(trace) / result["seconds"],
            ttft_p50=statistics.median(ttfts),
            ttft_p95=quantile(ttfts, 0.95),
            ttft_worst=max(ttfts),
            max_admit_ms=max(r["wait_ms"] for r in rows),
            ttft_by_tenant={
                k: statistics.mean(r["ttft_ms"] for r in rows if r["tenant"] == k)
                for k in sorted(set(t[0] for t in trace))
            },
        )
        return result
    finally:
        e.close()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[5, 11, 23])
    p.add_argument(
        "--scenarios",
        nargs="+",
        choices=["shared", "distinct", "mixed"],
        default=["shared", "distinct", "mixed"],
    )
    p.add_argument("--pages", type=int, default=68)
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--age", type=float, default=750.0)
    p.add_argument("--math", default="fp16_64")
    p.add_argument("--pack", action="store_true")
    p.add_argument("--kv", choices=["int4", "int8", "fp16"], default="int8")
    p.add_argument(
        "--conditions",
        nargs="+",
        choices=["no-share", "fifo", "prefix", "adaptive"],
        default=["no-share", "fifo", "prefix", "adaptive"],
    )
    p.add_argument("--only-cold", action="store_true")
    a = p.parse_args()
    if not 4 <= a.count <= 64 or a.pages < 32 or a.out.exists():
        p.error("invalid count, too few pages or destination exists")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    model = Model(a.model, max_context=512, prefill_math=a.math)
    runner = Runner(model, pages=a.pages, page_size=16, dtype=a.kv, max_batch=8, graphs=True)
    torch.cuda.empty_cache()
    runner.warmup([1, 2, 4, 8])
    results = []
    record = {
        "model": a.model.name,
        "kv": a.kv,
        "head": model.head_type,
        "prefill_math": model.prefill_math,
        "pack": a.pack,
        "peak_accounting": "immediately after admission",
        "age_ms": a.age,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "start": datetime.now(UTC).isoformat(),
        "pages": a.pages,
        "count": a.count,
        "page_size": 16,
        "batch": 8,
        "traces": [],
        "results": results,
    }
    for seed in a.seeds:
        for scenario in a.scenarios:
            trace = documents(model.codec, scenario, seed, a.count)
            record["traces"].append(
                {
                    "scenario": scenario,
                    "seed": seed,
                    "hash": hashlib.sha256(json.dumps(trace).encode()).hexdigest(),
                }
            )
            for warm in [False] if a.only_cold else [False, True]:
                order = a.conditions.copy()
                random.Random(seed * 33 + len(results)).shuffle(order)
                for name in order:
                    policy = "fifo" if name == "no-share" else name
                    result = trial(
                        runner,
                        trace,
                        policy,
                        warm,
                        seed,
                        scenario,
                        name != "no-share",
                        a.age,
                        a.pack,
                    )
                    results.append(result)
                    a.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
                    print(
                        seed,
                        scenario,
                        warm,
                        name,
                        *[
                            round(result[k], 2)
                            for k in (
                                "output_tps",
                                "ttft_p50",
                                "ttft_p95",
                                "max_admit_ms",
                                "reused",
                            )
                        ],
                        flush=True,
                    )
    record["finish"] = datetime.now(UTC).isoformat()
    a.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
