"""Paired loopback streaming benchmark. Real server processes, no paid APIs."""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

import psutil
import pynvml as nv
from tokenizers import Tokenizer

from .client import prompt, stream
from .servers import launch, llama_server, torch_server


def file_sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def clock():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def gpu_info():
    h = nv.nvmlDeviceGetHandleByIndex(0)
    return {
        "memory_mib": round(nv.nvmlDeviceGetMemoryInfo(h).used / 2**20),
        "temp_c": nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
        "core_clock_mhz": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_GRAPHICS),
        "memory_clock_mhz": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM),
        "power_w": nv.nvmlDeviceGetPowerUsage(h) / 1000,
    }


def options(command):
    return [Path(str(x)).name if Path(str(x)).is_absolute() else str(x) for x in command]


def describe(rows):
    by = collections.defaultdict(list)
    for row in rows:
        if not row["warmup"]:
            by[(row["engine"], row["target_prompt"])].append(row)
    summaries = []
    for (name, length), group in sorted(by.items()):
        complete = [r for r in group if r["valid"]]
        item = {"engine": name, "prompt": length, "n": len(group), "valid": len(complete)}
        if complete:
            for k in ["ttft_ms", "decode_tps", "elapsed_ms", "end_to_end_tps"]:
                values = [r[k] for r in complete]
                item[k] = {
                    "median": statistics.median(values),
                    "min": min(values),
                    "max": max(values),
                }
        summaries.append(item)
    return summaries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--gguf", type=Path, required=True, help="first shard of the matching GGUF")
    p.add_argument("--llama", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--logs", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--per-round", type=int, default=4)
    p.add_argument("--sizes", nargs="+", type=int, default=[128, 512])
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--kv", choices=["int8", "fp16", "int4"], default="int8")
    p.add_argument("--other-kv", choices=["f16", "q8_0", "q4_0"], default="f16")
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--head", default="auto")
    p.add_argument("--math", default="fp16_64")
    a = p.parse_args()
    for f in (a.model, a.gguf, a.llama):
        if not f.exists():
            p.error(f"missing input {f}")
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    commands = {
        "torch-gpu": torch_server(
            a.model, kv=a.kv, head=a.head, chunk=a.chunk, args=("--prefill-math", a.math)
        ),
        "llama.cpp": llama_server(a.llama, a.gguf, kv=a.other_kv),
    }
    nv.nvmlInit()
    h = nv.nvmlDeviceGetHandleByIndex(0)
    record = {
        "started": clock(),
        "model": a.model.name,
        "gguf": a.gguf.name,
        "torch_engine_source": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "llama_exe_sha256": file_sha(a.llama),
        "protocol": "cold SSE, TTFT to first nonempty text, n-1 intervals to last text, total through DONE",
        "args": {name: options(cmd) for name, cmd in commands.items()},
        "gpu": nv.nvmlDeviceGetName(h),
        "driver": nv.nvmlSystemGetDriverVersion(),
        "system": platform.platform(),
        "cpu_affinity": psutil.Process().cpu_affinity(),
        "kv": a.kv,
        "other_kv": a.other_kv,
        "rounds": a.rounds,
        "per_round": a.per_round,
        "sizes": a.sizes,
        "tokens": a.tokens,
        "servers": [],
        "trials": rows,
    }

    def write():
        record["summary"] = describe(rows)
        a.out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf8")

    for run in range(a.rounds):
        order = list(commands)
        if run % 2:
            order.reverse()
        for engine in order:
            log = a.logs / f"{a.out.stem}-{run}-{engine}.log"
            started = time.monotonic()
            with launch(commands[engine], log) as client:
                print(run, engine, "started", flush=True)
                server = {
                    "round": run,
                    "engine": engine,
                    "startup_s": time.monotonic() - started,
                    "start_device": gpu_info(),
                }
                record["servers"].append(server)
                for j in range(-1, a.per_round):
                    for length in list(reversed(a.sizes)) if (j + run) % 2 else a.sizes:
                        index = 777 if j < 0 else j + run * a.per_round
                        text, ids = prompt(tok, length, index)
                        metrics, _ = stream(client, text, a.tokens)
                        timing = metrics.get("timings") or {}
                        if timing.get("cache_n", 0) != 0:
                            raise RuntimeError("llama.cpp unexpectedly reused its cache")
                        valid = (
                            metrics["prompt"] == length
                            and metrics["tokens"] == a.tokens
                            and metrics["events"] == a.tokens
                            and metrics["finish"] == "length"
                        )
                        rows.append(
                            {
                                "round": run,
                                "engine": engine,
                                "repeat": j,
                                "warmup": j < 0,
                                "target_prompt": length,
                                "prompt_index": index,
                                "token_ids_sha256": hashlib.sha256(
                                    json.dumps(ids).encode()
                                ).hexdigest(),
                                "valid": valid,
                                "device_after": gpu_info(),
                                **metrics,
                            }
                        )
                        write()
                        print(
                            length,
                            j,
                            valid,
                            round(metrics["ttft_ms"], 2),
                            round(metrics["decode_tps"] or 0, 2),
                            flush=True,
                        )
                if engine == "torch-gpu":
                    # Statistics can lag by one publication interval.
                    time.sleep(0.3)
                    state = client.get("/api/state").json()
                    assert state["healthy"] and not state["stats"]["reused"]
                    server["gpu"] = state["gpu"]
                    server["stats"] = state["stats"]
            lines = log.read_text(encoding="utf8", errors="replace").splitlines()
            if engine == "llama.cpp":
                server["load_evidence"] = [
                    s.strip().split(" I ")[-1]
                    for s in lines
                    if any(
                        key in s
                        for key in (
                            "offloaded ",
                            "CUDA0 model buffer",
                            "CUDA0 KV buffer",
                            "flash_attn   =",
                            "flash_attn =",
                            "CUDA0 compute buffer",
                        )
                    )
                ]
            else:
                server["load_evidence"] = json.loads(
                    next(s for s in lines if s.startswith('{"model":'))
                )
            write()
    record["finished"] = clock()
    write()
    for row in record["summary"]:
        print(row)
    nv.nvmlShutdown()


if __name__ == "__main__":
    main()
