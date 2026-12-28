"""Evaluate verified prompt lookup on matching and deliberately mismatched workloads."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch

from torch_gpu.engine import Engine
from torch_gpu.model import Model
from torch_gpu.runner import Runner

from .client import prompt


def examples(codec):
    tasks = {}

    def chat(s):
        return codec.chat([{"role": "user", "content": s}])

    tasks["general"] = chat("Explain why sunsets look red to a curious child. Give two examples.")
    tasks["code"] = chat(
        "Implement a sorted linked list in Python with insert and remove methods. Include tests."
    )
    tasks["math"] = chat(
        "A train leaves at 7:35 and travels 132 miles at 48 miles per hour. At what time does it arrive? Show your calculation."
    )
    tasks["summarize"] = chat(
        "Summarize the following in three short sentences. "
        + "A datacenter has three kinds of jobs. The first must finish in less than a second. "
        "The second runs every hour to update an archive. The third is a long training run. "
        "When an hourly update collides with the training job, two workers must be shifted away from training. "
        "This delays the final report by an average of eleven minutes. Spot tests on Saturday "
        "showed a different pattern, with customer requests creating five times the weekday load."
    )
    tasks["verbatim"] = chat(
        "Repeat the following text exactly, without any explanation:\n\n"
        + "A useful performance report records more than an average. It identifies the input size, "
        "the test machine, its memory load and the command used to run the workload. "
        "A baseline helps readers compare equivalent tasks on the same hardware. "
        "Record the version, preserve failed trials, and report the tails of the distribution."
    )
    code = "\n".join(
        f"def sample_{i}(left, right):\n    delta = left - right\n    return delta * delta + {i}\n"
        for i in range(10)
    )
    tasks["edit"] = chat(
        "Return this complete program as code. Change sample_9 to sample_final and leave everything else unchanged:\n"
        + code
    )
    tasks["inventory"] = prompt(codec.tokenizer, 512, 3)[1]
    tasks["json"] = chat(
        'Return an array with 25 objects shaped like {"id":1,"state":"accepted","reason":"available"}. Increment only the id.'
    )
    return tasks


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tokens", type=int, default=96)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--widths", type=int, nargs="+", default=[0, 7])
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    m = Model(a.model, 2048)
    r = Runner(m, pages=128, dtype="int8", max_batch=8)
    r.warmup([1, 2, 4, 8], long_context=True)
    cases = examples(m.codec)
    rows = []
    rec = {
        "model": a.model.name,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "math": m.prefill_math,
        "head": m.head_type,
        "kv": r.kv.dtype,
        "limit": a.tokens,
        "repeats": a.repeats,
        "widths": a.widths,
        "rows": rows,
    }
    rng = random.Random(245)
    for trial in range(a.repeats):
        order = list(cases)
        rng.shuffle(order)
        for name in order:
            values = {}
            widths = a.widths.copy()
            rng.shuffle(widths)
            for w in widths:
                e = Engine(r, sharing=False, lookahead=w, chunk=512)
                try:
                    tokens = cases[name]
                    item = e.submit(tokens, a.tokens)
                    e.run()
                    duration = item.finished - item.submitted
                    n = len(item.output)
                    decode = (
                        (n - 1) / (item.token_times[-1] - item.token_times[0]) if n > 1 else None
                    )
                    row = {
                        "category": name,
                        "prompt_length": len(tokens),
                        "prompt_sha256": hashlib.sha256(str(tokens).encode()).hexdigest(),
                        "repeat": trial,
                        "width": w,
                        "wall_s": duration,
                        "tps": n / duration,
                        "decode_tps": decode,
                        "first_ms": item.ttft_ms,
                        "tokens": n,
                        "end": item.reason,
                        "proposed": e.count["proposed"],
                        "accepted": e.count["accepted"],
                        "blocks": e.count["verified_blocks"],
                        "output_ids": item.output,
                    }
                    rows.append(row)
                    values[w] = row
                finally:
                    e.close()
            ref = values[0]
            for w, v in values.items():
                first = next(
                    (
                        i
                        for i, (a1, a2) in enumerate(zip(v["output_ids"], ref["output_ids"]))
                        if a1 != a2
                    ),
                    None,
                )
                if first is None and v["tokens"] != ref["tokens"]:
                    first = min(v["tokens"], ref["tokens"])
                v.update(identical=first is None, first_mismatch=first)
            print(
                name,
                trial,
                [
                    (w, round(v["decode_tps"] or 0, 2), v["identical"], v["accepted"])
                    for w, v in sorted(values.items())
                ],
                flush=True,
            )
            a.out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
