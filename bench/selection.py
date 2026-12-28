"""Paired top-token validation and latency. No model or download."""

import argparse
import json
import random
import time
from pathlib import Path
from statistics import median

import torch

from torch_gpu.selection import greedy


def plain(x):
    finite = torch.isfinite(x).all(-1)
    predicted = torch.where(finite, x.argmax(-1), -1).tolist()
    if any(t < 0 for t in predicted):
        raise FloatingPointError("non-finite logits")
    return predicted


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--iterations", type=int, default=200)
    p.add_argument("--rounds", type=int, default=15)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    torch.manual_seed(4732)
    rng = random.Random(65112)
    rows = []
    for n in (151936, 152064):
        for b in (1, 4, 8, 16):
            bank = torch.randn((16, b, n), device="cuda", dtype=torch.half)
            samples = list(bank.unbind(0))
            for x in samples:
                assert greedy(x) == plain(x)
            trials = {"torch": [], "fused": []}
            functions = [("torch", plain), ("fused", greedy)]
            for _ in range(a.rounds):
                rng.shuffle(functions)
                for label, fn in functions:
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    for i in range(a.iterations):
                        fn(samples[i % len(samples)])
                    end = time.perf_counter()
                    trials[label].append((end - start) / a.iterations * 1e6)
            row = {
                "vocab": n,
                "batch": b,
                "raw_us": trials,
                "medians": {k: median(v) for k, v in trials.items()},
            }
            rows.append(row)
            print(b, n, row["medians"], flush=True)
    a.out.write_text(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "scope": "synthetic FP16 logits, including eager dispatch and CPU IDs",
                "iterations": a.iterations,
                "rounds": a.rounds,
                "seed": 4732,
                "rows": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
