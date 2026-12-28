"""Paired full-model prefill and retrieval for the two single-sequence attention paths."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

from .direct import digest
from .retrieval import available_commit, build_case

LENGTHS = (512, 4096, 8192, 16384, 32000)
DEPTHS = (0.1, 0.5, 0.9)


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def run(a):
    import pynvml as nv
    import torch

    from torch_gpu.engine import Engine
    from torch_gpu.model import Model
    from torch_gpu.runner import Runner

    nv.nvmlInit()
    device = nv.nvmlDeviceGetHandleByIndex(0)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    a.out.mkdir(parents=True, exist_ok=True)
    model = Model(a.model, 32016, "gather", prefill_math="fp16_64")
    torch.cuda.empty_cache()
    runner = Runner(model, 2001, 16, "int8", max_batch=1, graphs=False)
    config = {
        "version": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "checkpoint": model.path.name,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "kv": "int8",
        "kv_bytes": runner.kv.nbytes,
        "head": model.head_type,
        "math": model.prefill_math,
        "graphs": runner.graphs,
        "pages": runner.pages,
        "page_size": runner.page_size,
        "context": runner.max_context,
        "layers": model.cfg.layers,
        "chunk": 512,
        "limit": 16,
        "sharing": False,
        "lookahead": 0,
    }

    def run_one(method, ids):
        model.prompt_attention = method
        engine = Engine(runner, sharing=False, chunk=512)
        try:
            before = model.tiled_attention_calls
            retries = model.precision_retries
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            start_used = torch.cuda.memory_allocated()
            headroom = available_commit()
            if headroom is not None and headroom < 700:
                raise RuntimeError("insufficient commit headroom")
            start = time.perf_counter()
            job = engine.submit(ids, 16, submitted=start)
            engine.run()
            stop = time.perf_counter()
            require(
                not job.reused and not engine.failed and not engine.pool.stats()["busy"],
                "bad lease",
            )
            require(
                job.reason in ("length", "stop") and 0 < len(job.output) <= 16, "not a completion"
            )
            return dict(
                method=method,
                ttft_ms=job.ttft_ms,
                elapsed_ms=1000 * (stop - start),
                ids=job.output,
                output=model.codec.decode(job.output).strip(),
                finish=job.reason,
                base_bytes=start_used,
                peak_bytes=torch.cuda.max_memory_allocated(),
                reserved_bytes=torch.cuda.max_memory_reserved(),
                tiled_calls=model.tiled_attention_calls - before,
                retries=model.precision_retries - retries,
                end_temp=nv.nvmlDeviceGetTemperature(device, nv.NVML_TEMPERATURE_GPU),
            )
        finally:
            engine.close()

    try:
        # Warm both paths on the same untimed 4,096-token prompt. Every timed
        # pair starts without any published prefix or reserved scratch blocks.
        _, short, _ = build_case(model.codec, 4096, 0.5, 0)
        for mode in ("sdpa", "tiled"):
            run_one(mode, short)
        for i, length in enumerate(LENGTHS):
            for j, depth in enumerate(DEPTHS):
                index = i * 3 + j
                label, ids, at = build_case(model.codec, length, depth, index)
                file = a.out / f"case-{index:02d}.json"
                if file.is_file():
                    cached = json.loads(file.read_text())
                    require(
                        cached["complete"]
                        and cached["config"] == config
                        and cached["input"] == digest(ids),
                        "incompatible earlier pair",
                    )
                    continue
                order = ["sdpa", "tiled"]
                if index % 2:
                    order.reverse()
                trials = {}
                for mode in order:
                    if nv.nvmlDeviceGetTemperature(device, nv.NVML_TEMPERATURE_GPU) >= 78:
                        while nv.nvmlDeviceGetTemperature(device, nv.NVML_TEMPERATURE_GPU) > 69:
                            time.sleep(2)
                    trial = run_one(mode, ids)
                    trial["exact"] = trial["output"] == label
                    trials[mode] = trial
                    print(
                        length,
                        depth,
                        mode,
                        round(trial["ttft_ms"], 1),
                        trial["output"][:30],
                        round(trial["peak_bytes"] / 2**20),
                        flush=True,
                    )
                item = {
                    "config": config,
                    "length": length,
                    "depth": depth,
                    "at": at,
                    "input": digest(ids),
                    "label": label,
                    "order": order,
                    "results": trials,
                    "complete": True,
                }
                tmp = file.with_suffix(f".{time.time_ns()}.pending")
                tmp.write_text(json.dumps(item, indent=2, allow_nan=False) + "\n", encoding="utf8")
                tmp.rename(file)
        for length in LENGTHS:
            pairs = [json.loads(p.read_text()) for p in a.out.glob("case-*.json")]
            ratios = [
                r["results"]["sdpa"]["ttft_ms"] / r["results"]["tiled"]["ttft_ms"]
                for r in pairs
                if r["length"] == length
            ]
            require(len(ratios) == 3, "missing pair")
            print(length, "median TTFT ratio", round(statistics.median(ratios), 3))
    finally:
        model.close()
        nv.nvmlShutdown()


def main():
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    with torch.inference_mode():
        run(args)


if __name__ == "__main__":
    main()
