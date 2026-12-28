"""Test whether prefill time saved exceeds host copy costs under cache churn."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

import torch

from torch_gpu.engine import Engine
from torch_gpu.model import Model
from torch_gpu.runner import Runner

from .client import prompt


def experiment(runner, requests, mode, mib):
    e = Engine(
        runner,
        host_mib=(0 if mode == "gpu" else mib),
        host_mode="adaptive" if mode == "gpu" else mode,
    )
    rows = []
    start = time.perf_counter()
    try:
        for i, (ident, seq) in enumerate(requests):
            tenant = "work"
            req = e.submit(seq, 16, tenant=tenant, ignore_eos=True)
            e.run()
            rows.append(
                {
                    "index": i,
                    "text": ident,
                    "prompt": len(seq),
                    "ttft_ms": req.ttft_ms,
                    "elapsed_ms": 1000 * (req.finished - req.submitted),
                    "reused": req.reused,
                    "restored": req.restored,
                    "output": req.output,
                }
            )
        elapsed = time.perf_counter() - start
        stats = e.snapshot()
        assert not stats["pool"]["busy"] and not stats["stats"]["failed"]
        return {
            "mode": mode,
            "seconds": elapsed,
            "requests": rows,
            "gpu_pages": stats["pool"],
            "archive": stats["archive"],
            "median_ms": statistics.median(r["ttft_ms"] for r in rows),
        }
    finally:
        e.close()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mib", type=int, default=128)
    p.add_argument("--kv", default="int8")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--docs", type=int, default=4)
    p.add_argument("--passes", type=int, default=4)
    p.add_argument("--pages", type=int, default=64)
    p.add_argument("--length", type=int, default=513)
    a = p.parse_args()
    if a.out.exists() or a.docs < 2 or a.passes < 3:
        p.error("choose a fresh output and at least two documents and three passes")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    model = Model(a.model, a.pages * 16)
    runner = Runner(model, pages=a.pages, page_size=16, dtype=a.kv, max_batch=1)
    runner.warmup([1], long_context=a.pages * 16 > 512)
    traces = {}
    for name in ["churn", "unique", "resident"]:
        trace = []
        for i in range(a.passes * a.docs):
            ident = 1 + ({"churn": i % a.docs, "unique": i, "resident": 0}[name])
            _, ids = prompt(model.codec.tokenizer, a.length, ident)
            trace.append((ident, ids))
        traces[name] = trace
    # Exclude startup, graph creation, first use of the host allocation and NVRTC.
    experiment(runner, traces["resident"][:2], "always", a.mib)
    rows = []
    record = {
        "model": a.model.name,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "head": model.head_type,
        "kv": a.kv,
        "rounds": a.rounds,
        "docs": a.docs,
        "passes": a.passes,
        "pages": a.pages,
        "gpu_kv_bytes": runner.kv.nbytes,
        "host_budget_mib": a.mib,
        "length": a.length,
        "trace_sha256": hashlib.sha256(json.dumps(traces).encode()).hexdigest(),
        "results": rows,
    }
    rng = random.Random(1231)
    out = a.out
    for k in range(a.rounds):
        for name, trace in traces.items():
            order = ["gpu", "adaptive", "always"]
            rng.shuffle(order)
            reference = None
            for mode in order:
                r = experiment(runner, trace, mode, a.mib)
                tokens = [s["output"] for s in r["requests"]]
                if reference is None:
                    reference = mode, tokens
                r.update(
                    round=k,
                    scenario=name,
                    compared_to=reference[0],
                    identical=sum(u == v for u, v in zip(tokens, reference[1])),
                )
                rows.append(r)
                out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
                print(
                    k,
                    name,
                    mode,
                    round(r["seconds"], 2),
                    round(r["median_ms"], 2),
                    (r["archive"] or {}).get("recall_tokens"),
                    r["identical"],
                    flush=True,
                )


if __name__ == "__main__":
    main()
