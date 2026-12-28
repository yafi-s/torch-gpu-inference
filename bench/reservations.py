"""Compare full and elastic KV reservations on the same GPU workload."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

from .direct import digest

CASES = (
    ("short", 16, 48, 384),
    ("roomy", 16, 256, 384),
    ("mixed", 16, 48, 256),
    ("saturated", 8, 48, 144),
)
MODES = ("full", "elastic")
TOPICS = (
    "a CPU cache",
    "a page table",
    "a write-ahead log",
    "a hash map",
    "an inverted index",
    "a branch predictor",
    "a ring buffer",
    "a condition variable",
    "a GPU warp",
    "a binary heap",
    "a semaphore",
    "a mutex",
    "a tensor core",
    "a radix tree",
    "an operating system scheduler",
    "a memory allocator",
)


def prompts(codec, scenario, rep, n):
    questions = []
    for i in range(n):
        x = (i + 7 * rep) % len(TOPICS)
        a, b = 13 + 7 * i + 107 * rep, 28 + 11 * i + 19 * rep
        if scenario == "mixed" and i % 4 == 0:
            question = f"Explain how {TOPICS[x]} works in three short sentences. Give one concrete example."
        elif scenario == "saturated":
            question = f"Write a detailed technical tutorial about {TOPICS[x]}. Include worked examples and implementation notes."
        else:
            question = f"What is {a} plus {b}? Write just the final number."
        questions.append(codec.chat([{"role": "user", "content": question}]))
    return questions


def execute(runner, inputs, cap, mode, scenario):
    from torch_gpu.engine import Engine

    engine = Engine(
        runner,
        policy="fifo",
        sharing=True,
        chunk=512,
        max_output=512,
        pack_prompts=True,
        reservation=mode,
    )
    try:
        steps = []
        start = time.perf_counter()
        jobs = [
            engine.submit(t, cap, submitted=start, ignore_eos=scenario == "saturated")
            for t in inputs
        ]
        while engine.busy:
            emitted = engine.step()
            steps.append([len(engine.active), len(engine.waiting), len(emitted)])
            if len(steps) > sum(j.total for j in jobs):
                raise RuntimeError("the engine stopped making progress")
        end = time.perf_counter()
        rows = []
        for j in jobs:
            stamps = [1000 * (v - start) for v in j.token_times]
            require(j.reason in ("length", "stop") and len(j.output) == len(stamps) > 0, "failed")
            rows.append(
                {
                    "prompt": len(j.prompt),
                    "input": digest(j.prompt),
                    "reason": j.reason,
                    "ids": j.output,
                    "ms": stamps,
                    "reused": j.reused,
                    "admission_ms": 1000 * (j.admitted - start),
                }
            )
        snapshot = engine.snapshot()
        require(snapshot["pool"]["busy"] == 0 and not engine.failed, "leak or failed worker")
        count = sum(len(r["ids"]) for r in rows)
        return {
            "mode": mode,
            "rows": rows,
            "steps": steps,
            "elapsed_s": end - start,
            "tokens": count,
            "output_tps": count / (end - start),
            "median_first_ms": statistics.median(r["ms"][0] for r in rows),
            "worst_first_ms": max(r["ms"][0] for r in rows),
            "longest_gap_ms": max(
                (b - a for r in rows for a, b in zip(r["ms"], r["ms"][1:])), default=0
            ),
            "peak": snapshot["page_peaks"],
            "reservation": snapshot["reservation"],
            "pool": snapshot["pool"],
            "stats": snapshot["stats"],
        }
    finally:
        engine.close()


def require(value, text):
    if not value:
        raise RuntimeError(text)


def run(a):
    import pynvml as nv
    import torch

    from torch_gpu.model import Model
    from torch_gpu.runner import Runner

    nv.nvmlInit()
    dev = nv.nvmlDeviceGetHandleByIndex(0)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    config = {
        "version": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "model": a.model.name,
        "vocab_source": a.vocab_source,
        "math": a.math,
        "kv": "int8",
        "head": "refine",
        "batch": 8,
        "policy": "fifo",
        "page_size": 16,
        "packing": True,
        "sharing": True,
        "host": 0,
        "lookahead": 0,
        "chunk": 512,
    }
    a.dest.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        model = Model(a.model, 768, "refine", prefill_math=a.math, vocab_source=a.vocab_source)
        torch.cuda.empty_cache()
        try:
            runner = Runner(model, a.pages, 16, "int8", max_batch=8)
            runner.warmup([1, 2, 4, 8], long_context=True)
            torch.cuda.empty_cache()
            print(
                "warm",
                a.math,
                a.pages,
                len(runner.captures),
                torch.cuda.memory_reserved() // 2**20,
                flush=True,
            )
            for rep in range(3):
                for j, (scenario, n, pages, cap) in enumerate(CASES):
                    if pages != a.pages:
                        continue
                    path = a.dest / f"{a.math}-{scenario}-{rep}.json"
                    if path.exists():
                        prev = json.loads(path.read_text())
                        require(
                            prev["config"] == config and prev["complete"],
                            "incompatible existing run",
                        )
                        continue
                    inputs = prompts(model.codec, scenario, rep, n)
                    item = {
                        "config": config,
                        "repeat": rep,
                        "scenario": scenario,
                        "cap": cap,
                        "pages": pages,
                        "requests": n,
                        "kv_bytes": runner.kv.nbytes,
                        "trials": [],
                    }
                    for mode in MODES[::-1] if (rep + j) % 2 else MODES:
                        if nv.nvmlDeviceGetTemperature(dev, nv.NVML_TEMPERATURE_GPU) >= 78:
                            while nv.nvmlDeviceGetTemperature(dev, nv.NVML_TEMPERATURE_GPU) > 69:
                                time.sleep(2)
                        torch.cuda.synchronize()
                        retries = model.precision_retries
                        trial = execute(runner, inputs, cap, mode, scenario)
                        trial["retries"] = model.precision_retries - retries
                        item["trials"].append(trial)
                        print(
                            rep,
                            scenario,
                            mode,
                            round(trial["elapsed_s"], 3),
                            round(trial["median_first_ms"], 2),
                            trial["reservation"],
                            flush=True,
                        )
                    pairs = zip(*(t["rows"] for t in item["trials"]), strict=True)
                    item["identical"] = sum(x["ids"] == y["ids"] for x, y in pairs)
                    item["complete"] = True
                    temp = path.with_suffix(f".{time.time_ns()}.pending")
                    temp.write_text(
                        json.dumps(item, separators=(",", ":"), allow_nan=False) + "\n",
                        encoding="utf8",
                    )
                    temp.rename(path)
        finally:
            model.close()
            nv.nvmlShutdown()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--vocab-source", choices=["pinned", "checkpoint"], default="pinned")
    p.add_argument("--math", choices=["stable", "fp16_64"], required=True)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--pages", type=int, choices=[48, 256], required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
