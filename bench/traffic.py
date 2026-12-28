"""Serve a predetermined timeline with prefix caching enabled. See docs/TRAFFIC.md."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import subprocess
import time
from pathlib import Path

from .direct import VAL, TorchEngine, VllmEngine, digest

SCENARIOS = ("independent", "shared", "arrivals")
ARMS = ("vllm", "bounded", "torch")


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def trace(tokens, scenario, rep):
    """Choose nonoverlapping source excerpts within each trace.

    The shared case changes only the 640-token prefix. Each burst keeps the
    same distinct suffix in the independent and shared conditions.
    """
    rng = random.Random(720042 + rep)
    starts = rng.sample(range(0, len(tokens) - 2048, 2048), 32)

    def excerpt(idx, count, skip=0):
        start = starts[idx] + skip
        return tokens[start : start + count]

    if scenario == "warmup":
        return [(0, excerpt(28, 128) + excerpt(i, 32)) for i in range(4)]
    if scenario in ("independent", "shared"):
        return [
            (0, excerpt(30 if scenario == "shared" else i, 640) + excerpt(i, 128, 640))
            for i in range(16)
        ]
    check(scenario == "arrivals", "unknown trace")
    items = []
    for i in range(24):
        size = (128, 512, 768, 256, 1024, 384)[i % 6]
        common = 384 if size >= 512 else 0
        corpus = excerpt(28 + (i // 6) % 2, common)
        items.append((i * 150, corpus + excerpt(i, size - common, 832)))
    return items


def reset(driver, external):
    e = driver.engine
    if external:
        check(not e.has_unfinished_requests(), "vLLM still busy")
        check(e.reset_prefix_cache(), "vLLM could not clear idle prefixes")
    else:
        check(not e.busy and not e.pool.stats()["busy"], "torch still busy")
        e.clear()
        e.reset_peaks()
        check(e.pool.stats()["cached"] == 0, "prefix clear failed")


def serve(driver, external, arrival_trace, uid, budget=64):
    import torch

    rows = []
    for i, (due, tokens) in enumerate(arrival_trace):
        rows.append(
            {
                "request": i,
                "due": due,
                "tokens": len(tokens),
                "input_hash": digest(tokens),
                "output": [],
                "stamps": [],
                "reused": None,
            }
        )
    reset(driver, external)
    e = driver.engine
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    active = {}
    cursor = 0
    step_count = 0
    start = time.perf_counter()
    while active or cursor < len(rows):
        # The same single-threaded driver enqueues every request due at the
        # start of this iteration, then advances exactly one scheduler step.
        now = time.perf_counter()
        elapsed = (now - start) * 1000
        if not active and elapsed < rows[cursor]["due"]:
            time.sleep((rows[cursor]["due"] - elapsed) / 1000)
            continue
        while cursor < len(rows) and rows[cursor]["due"] <= elapsed:
            row = rows[cursor]
            due, tokens = arrival_trace[cursor]
            row["enqueued"] = (time.perf_counter() - start) * 1000
            if external:
                request_id = f"{uid}-{cursor}"
                e.add_request(request_id, driver.tokens_input(tokens), driver.params)
            else:
                r = e.submit(tokens, budget, ignore_eos=True, submitted=start + due / 1000)
                request_id = r.key
            active[request_id] = row
            cursor += 1
        step_count += 1
        if external:
            outs = e.step()
            returned = (time.perf_counter() - start) * 1000
            for response in outs:
                row = active[response.request_id]
                hit = response.num_cached_tokens
                if hit is not None:
                    row["reused"] = max(hit, row["reused"] or 0)
                if response.outputs:
                    ids = response.outputs[0].token_ids
                    row["output"].extend(ids)
                    row["stamps"].extend([returned] * len(ids))
                if response.finished:
                    del active[response.request_id]
        else:
            outs = e.step()
            returned = (time.perf_counter() - start) * 1000
            for r in outs:
                row = active[r.key]
                row["output"].append(r.output[-1])
                row["stamps"].append(returned)
                row["reused"] = r.reused
                if r.reason:
                    del active[r.key]
        check(step_count <= budget * len(rows) * 4, "incomplete scheduler")
    seconds = time.perf_counter() - start
    torch.cuda.synchronize()
    for row in rows:
        check(len(row["output"]) == len(row["stamps"]) == budget, "wrong completion budget")
        check(
            row["reused"] is not None and 0 <= row["reused"] <= row["tokens"],
            "cache accounting unavailable",
        )
    return {
        "requests": rows,
        "elapsed": seconds,
        "steps": step_count,
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
    }


def main():
    import psutil
    import pynvml as nv
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--engine", choices=ARMS, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    src = json.loads(a.inputs.read_text())
    check(src["source"] == VAL, "expected WikiText validation file")
    a.context = 2560
    a.tokens = 64
    a.compiled = a.pread = a.tile_loader = a.map_vocab = a.pack = True
    a.head = "refine"
    a.kv = "int8"
    a.math = "fp16_64"
    external = a.engine == "vllm"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(2)
    nv.nvmlInit()
    gpu = nv.nvmlDeviceGetHandleByIndex(0)
    d = {
        "engine": a.engine,
        "pilot": a.pilot,
        "run": a.run,
        "budget": 64,
        "version": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "gpu": torch.cuda.get_device_name(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "driver": nv.nvmlSystemGetDriverVersion(),
        "model": a.model.name,
        "affinity": psutil.Process().cpu_affinity(),
        "source": digest(src["tokens"]),
        "cases": {},
    }
    start = time.perf_counter()
    driver = VllmEngine(a, traffic=True) if external else TorchEngine(a, traffic=True)
    d["settings"] = driver.settings
    d["startup_s"] = time.perf_counter() - start
    try:
        import gc

        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        print("options", driver.settings, flush=True)
        d["warmup"] = serve(driver, external, trace(src["tokens"], "warmup", a.run), "warm")
        print("warmup hits", [r["reused"] for r in d["warmup"]["requests"]], flush=True)
        if not a.pilot:
            check(
                d["settings"]["page_size"] == 16 and d["settings"]["physical_pages"] == 160,
                "unmatched block size or capacity",
            )
        order = SCENARIOS[a.run % 3 :] + SCENARIOS[: a.run % 3]
        if a.pilot:
            order = ("shared",)
        for key in order:
            requests = trace(src["tokens"], key, a.run)
            if a.pilot:
                requests = requests[:6]
            trial = serve(driver, external, requests, key)
            trial["end_temp"] = nv.nvmlDeviceGetTemperature(gpu, nv.NVML_TEMPERATURE_GPU)
            d["cases"][key] = trial
            print(
                key,
                round(trial["elapsed"], 3),
                "hits",
                sum(r["reused"] for r in trial["requests"]),
                "first",
                [round(r["stamps"][0] - r["due"]) for r in trial["requests"]],
                flush=True,
            )
            a.out.write_text(
                json.dumps(d, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf8"
            )
    finally:
        driver.close()
        nv.nvmlShutdown()
    d["finished"] = True
    a.out.write_text(json.dumps(d, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
