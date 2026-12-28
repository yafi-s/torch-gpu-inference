"""Bursts changing between terse and detailed questions. See docs/DEMAND.md."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path

from .answers import DIGEST
from .direct import digest

SEED = 865301
PHASES = ("short", "short", "detail", "detail", "short", "short")
POLICIES = ("full", "elastic", "adaptive")
RULES = {
    "short": "Solve the math question. Reply with just the final numeric answer. Do not include any explanation.",
    "detail": "Solve the math question. Explain your reasoning step by step, then give the final numerical answer.",
}


def require(value, message):
    if not value:
        raise RuntimeError(message)


def prepare(a):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    with a.data.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == DIGEST["train"], "incorrect corpus")
    questions = pq.read_table(a.data, columns=["question"], use_threads=False)[
        "question"
    ].to_pylist()
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))

    def ids(text, rule):
        return tok.encode(
            f"<|im_start|>system\n{rule}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n",
            add_special_tokens=False,
        ).ids

    pool = list(range(32, len(questions)))
    random.Random(SEED).shuffle(pool)
    rows = []
    for index in pool:
        variants = {name: ids(questions[index], rule) for name, rule in RULES.items()}
        if max(map(len, variants.values())) > 256:
            continue
        phase = PHASES[(len(rows) // 8) % 6]
        rows.append({"id": index, "phase": phase, "tokens": variants[phase]})
        if len(rows) == 144:
            break
    require(len(rows) == 144, "insufficient samples")
    with a.inputs.open("x", encoding="utf8") as f:
        json.dump(
            {
                "dataset": DIGEST["train"],
                "model": a.model.name,
                "seed": SEED,
                "instructions": RULES,
                "rows": rows,
            },
            f,
            separators=(",", ":"),
        )
    print("Prepared", len(rows), "requests", max(len(r["tokens"]) for r in rows), "longest prompt")


def burst(engine, rows):
    engine.reset_peaks()
    initial = engine.count.copy()
    start = time.perf_counter()
    jobs = [engine.submit(r["tokens"], 192, submitted=start, tenant="math") for r in rows]
    steps = 0
    while engine.busy:
        engine.step()
        steps += 1
        require(steps <= 8 * 193, "no progress")
    stop = time.perf_counter()
    counts = engine.count - initial
    requests = []
    for job, item in zip(jobs, rows, strict=True):
        require(job.reason in ("stop", "length") and not job.reused, "incorrect stop or reuse")
        requests.append(
            {
                "id": item["id"],
                "input": digest(job.prompt),
                "n": len(job.prompt),
                "output": digest(job.output),
                "reason": job.reason,
                "initial_pages": job.initial_pages,
                "admitted_ms": 1000 * (job.admitted - start),
                "stamps": [1000 * (t - start) for t in job.token_times],
            }
        )
    require(not engine.failed and not engine.pool.stats()["busy"], "page leak")
    return {
        "phase": rows[0]["phase"],
        "duration_s": stop - start,
        "rows": requests,
        "steps": steps,
        "peak": engine.peaks.copy(),
        "changes": dict(counts),
    }


def run(a):
    import pynvml as nv
    import torch

    from torch_gpu.engine import Engine
    from torch_gpu.model import Model
    from torch_gpu.runner import Runner

    data = json.loads(a.inputs.read_text(encoding="utf8"))
    require(
        data["dataset"] == DIGEST["train"]
        and data["model"] == a.model.name
        and data["instructions"] == RULES
        and data["seed"] == SEED,
        "wrong request file",
    )
    inputs = data.pop("rows")
    require(len(inputs) == len(set(r["id"] for r in inputs)) == 144, "need 144 unique tasks")
    data.update(
        version=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        kv="int8",
        head="refine",
        math="stable",
        max_tokens=192,
        policy="fifo",
        slots=8,
        chunk=512,
        context=512,
        pages=48,
        page_size=16,
        sharing=False,
        packing=True,
        vocabulary_source="checkpoint",
    )
    path = a.dest
    path.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    nv.nvmlInit()
    gpu = nv.nvmlDeviceGetHandleByIndex(0)
    with torch.inference_mode():
        m = Model(a.model, 512, "refine", prefill_math="stable", vocab_source="checkpoint")
        torch.cuda.empty_cache()
        try:
            runner = Runner(m, 48, 16, "int8", max_batch=8)
            runner.warmup([1, 2, 4, 8])
            torch.cuda.empty_cache()
            for trace in range(3):
                for position in range(3):
                    mode = POLICIES[(position + trace) % 3]
                    dest = path / f"trace-{trace}-{mode}.json"
                    if dest.exists():
                        existing = json.loads(dest.read_text(encoding="utf-8"))
                        require(
                            existing["config"] == data and existing["complete"], "cannot resume"
                        )
                        continue
                    engine = Engine(
                        runner,
                        policy="fifo",
                        chunk=512,
                        sharing=False,
                        pack_prompts=True,
                        reservation=mode,
                    )
                    records = []
                    try:
                        for idx, phase in enumerate(PHASES):
                            i = trace * 48 + 8 * idx
                            rows = inputs[i : i + 8]
                            require(all(t["phase"] == phase for t in rows), "request order changed")
                            if nv.nvmlDeviceGetTemperature(gpu, nv.NVML_TEMPERATURE_GPU) >= 78:
                                while (
                                    nv.nvmlDeviceGetTemperature(gpu, nv.NVML_TEMPERATURE_GPU) > 69
                                ):
                                    time.sleep(2.0)
                            block = burst(engine, rows)
                            print(
                                trace,
                                mode,
                                idx,
                                phase,
                                round(block["duration_s"], 3),
                                block["changes"]["generated"],
                                [item["initial_pages"] for item in block["rows"]],
                                flush=True,
                            )
                            records.append(block)
                        require(
                            engine.count["completed"] == 48 and not engine.count["cancelled"],
                            "wrong request count",
                        )
                        record = {
                            "config": data,
                            "trace": trace,
                            "position": position,
                            "mode": mode,
                            "groups": records,
                            "complete": True,
                        }
                        tmp = dest.with_suffix(f".{time.time_ns()}.pending")
                        tmp.write_text(
                            json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n",
                            encoding="utf-8",
                        )
                        tmp.rename(dest)
                    finally:
                        engine.close()
        finally:
            m.close()
            nv.nvmlShutdown()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "run"])
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data", type=Path)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--dest", type=Path)
    a = p.parse_args()
    if a.action == "prepare":
        prepare(a)
    else:
        run(a)


if __name__ == "__main__":
    main()
