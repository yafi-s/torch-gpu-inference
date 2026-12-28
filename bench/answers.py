"""Resumable paired GSM8K evaluation. See docs/ANSWERS_PROTOCOL.md."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import struct
import subprocess
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path

DIGEST = {
    "train": "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d",
    "test": "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
}
INSTRUCTION = (
    "Solve the math problem carefully. Give a concise solution. "
    "End with a separate line containing exactly #### followed by the final numeric answer. "
    "Do not put units or anything else on that line."
)
RULE = re.compile(r"####[ \t]*\$?[ \t]*([+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?)")
BLOCK = 32


def extract(text):
    lines = text.strip().splitlines()
    match = RULE.fullmatch(lines[-1].strip()) if lines else None
    return str(Decimal(match.group(1).replace(",", ""))) if match else None


def last_number(text):
    """Secondary, format-tolerant check. Never changes the primary score."""
    lines = text.strip().splitlines()
    if not lines:
        return None
    values = re.findall(r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?", lines[-1])
    return str(Decimal(values[-1].replace(",", ""))) if values else None


def same(a, b):
    return a is not None and b is not None and Decimal(a) == Decimal(b)


def hashed(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def summary(rows):
    return dict(
        n=len(rows),
        correct=sum(r["correct"] for r in rows),
        malformed=sum(r["answer"] is None and r["end"] == "stop" for r in rows),
        truncated=sum(r["end"] == "length" for r in rows),
        tokens=sum(r["count"] for r in rows),
    )


def raw_rows(folder, profile, split, n):
    values = []
    setting = None
    fast = profile == "speed"
    expected = {
        "model": "Qwen2.5-7B-Instruct-AWQ",
        "kv": "int8" if fast else "fp16",
        "head": "refine" if fast else "fp16",
        "math": "fp16_64" if fast else "fp32",
        "active": 8,
        "chunk": 512,
        "limit": 512,
        "pages": 384,
        "block": BLOCK,
        "prefix_sharing": False,
        "packing": True,
        "policy": "fifo",
        "lookahead": 0,
    }
    for begin in range(0, n, BLOCK):
        file = folder / f"{split}-{profile}-{begin:04d}.json"
        item = json.loads(file.read_text(encoding="utf8"))
        config = item["config"]
        if setting is None:
            setting = config
        if (
            setting != config
            or item["begin"] != begin
            or item["seconds"] <= 0
            or not re.fullmatch("[a-f0-9]{40}", config["version"])
            or any(config.get(k) != v for k, v in expected.items())
        ):
            raise ValueError(f"configuration or block identity mismatch {file}")
        if (
            config["dataset_sha256"] != DIGEST[split]
            or config["profile"] != profile
            or config["instruction"] != INSTRUCTION
        ):
            raise ValueError(f"incompatible evidence {file}")
        rows = item["rows"]
        if summary(rows) != item["summary"] or [r["id"] for r in rows] != list(
            range(begin, min(n, begin + BLOCK))
        ):
            raise ValueError(f"bad accounting {file}")
        for r in rows:
            if (
                not 0 < r["input"] <= 512
                or not re.fullmatch("[a-f0-9]{64}", r["prompt_hash"])
                or not re.fullmatch("[a-f0-9]{64}", r["output_hash"])
            ):
                raise ValueError(f"invalid input count or digest {file}")
            if (
                r["end"] not in ("stop", "length")
                or not 0 < r["count"] <= 512
                or (r["end"] == "length" and r["count"] != 512)
            ):
                raise ValueError(f"invalid length {file}")
            if r["correct"] != (r["end"] == "stop" and same(r["answer"], r["gold"])):
                raise ValueError(f"score mismatch {file}")
        values += rows
    return values


def check_profiles(folder, split):
    common = []
    for arm in ["control", "speed"]:
        d = json.loads((folder / f"{split}-{arm}-0000.json").read_text(encoding="utf8"))["config"]
        common.append({k: v for k, v in d.items() if k not in {"profile", "kv", "head", "math"}})
    if common[0] != common[1]:
        raise ValueError("engine revision, software or workload differs across answer runs")


def aggregate(folder, split="test", *, relaxed=False, bootstrap=True):
    count = 1319 if split == "test" else BLOCK
    base = raw_rows(folder, "control", split, count)
    fast = raw_rows(folder, "speed", split, count)
    check_profiles(folder, split)
    if relaxed:
        for rec in [*base, *fast]:
            rec["answer"] = rec["last_number"]
            rec["correct"] = rec["end"] == "stop" and same(rec["answer"], rec["gold"])
    delta = []
    joint = Counter()
    for a, b in zip(base, fast, strict=True):
        if (a["prompt_hash"], a["gold"], a["input"]) != (b["prompt_hash"], b["gold"], b["input"]):
            raise ValueError("unmatched question")
        delta.append(int(b["correct"]) - int(a["correct"]))
        joint[
            ("both_wrong", "speed_only", "control_only", "both_correct")[
                int(a["correct"]) * 2 + int(b["correct"])
            ]
        ] += 1
        joint["answer_equal"] += int(
            same(a["answer"], b["answer"]) and a["end"] == b["end"] == "stop"
        )
        joint["continuation_equal"] += int(a["output_hash"] == b["output_hash"])
    result = {
        "split": split,
        "dataset": DIGEST[split],
        "control": summary(base),
        "speed": summary(fast),
        "joint": dict(joint),
        "speed_minus_control_pp": 100 * sum(delta) / count,
    }
    if bootstrap:
        import numpy as np

        v = np.asarray(delta, dtype=np.int8)
        rng = np.random.default_rng(774913)
        draws = np.concatenate(
            [v[rng.integers(0, count, (100, count))].mean(1) * 100 for _ in range(100)]
        )
        result["ci95_pp"] = np.percentile(draws, [2.5, 97.5]).tolist()
    return result


def run(args):
    import pyarrow.parquet as pq
    import pynvml as nv
    import torch

    from torch_gpu.engine import Engine
    from torch_gpu.model import Model
    from torch_gpu.runner import Runner

    path = args.data / "main" / f"{args.split}-00000-of-00001.parquet"
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST[args.split]:
            raise ValueError("wrong data file")
    rows = pq.read_table(path, use_threads=False).to_pylist()
    if args.split == "train":
        rows = rows[:BLOCK]
    elif len(rows) != 1319:
        raise ValueError("incomplete test split")
    answers = [extract(x["answer"]) for x in rows]
    if any(x is None for x in answers):
        raise ValueError("unexpected answer format")
    fast = args.profile == "speed"
    if args.profile not in ("speed", "control"):
        raise ValueError("supply --profile speed or control")
    config = {
        "model": args.model.name,
        "profile": args.profile,
        "dataset_sha256": DIGEST[args.split],
        "instruction": INSTRUCTION,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(),
        "kv": "int8" if fast else "fp16",
        "head": "refine" if fast else "fp16",
        "math": "fp16_64" if fast else "fp32",
        "active": 8,
        "chunk": 512,
        "limit": 512,
        "pages": 384,
        "block": BLOCK,
        "prefix_sharing": False,
        "packing": True,
        "policy": "fifo",
        "lookahead": 0,
        "version": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    dest = args.out
    dest.mkdir(parents=True, exist_ok=True)
    pending = []
    for start in range(0, len(rows), BLOCK):
        file = dest / f"{args.split}-{args.profile}-{start:04d}.json"
        if file.is_file():
            prior = json.loads(file.read_text(encoding="utf8"))
            if prior["config"] != config or len(prior["rows"]) != min(BLOCK, len(rows) - start):
                raise ValueError("incompatible checkpoint")
        else:
            pending.append((start, file))
    if not pending:
        print("already complete")
        return
    nv.nvmlInit()
    device = nv.nvmlDeviceGetHandleByIndex(0)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    with torch.inference_mode():
        m = Model(args.model, 1024, head=config["head"], prefill_math=config["math"])
        torch.cuda.empty_cache()
        runner = Runner(m, 384, 16, config["kv"], 8)
        runner.warmup([1, 2, 4, 8], long_context=True)
        prompts = [
            m.codec.chat(
                [
                    {"role": "system", "content": INSTRUCTION},
                    {"role": "user", "content": r["question"]},
                ]
            )
            for r in rows
        ]
        if max(map(len, prompts)) + 512 > runner.max_context:
            raise ValueError("prompt does not fit")
        for idx, (start, file) in enumerate(pending):
            if args.max_blocks and idx >= args.max_blocks:
                break
            # Only pace between complete, independently scored blocks.
            if nv.nvmlDeviceGetTemperature(device, nv.NVML_TEMPERATURE_GPU) >= 79:
                while nv.nvmlDeviceGetTemperature(device, nv.NVML_TEMPERATURE_GPU) > 68:
                    time.sleep(2.0)
            engine = Engine(runner, policy="fifo", chunk=512, sharing=False, pack_prompts=True)
            try:
                begin = time.perf_counter()
                retries = m.precision_retries
                jobs = [engine.submit(tok, 512) for tok in prompts[start : start + BLOCK]]
                engine.run()
                elapsed = time.perf_counter() - begin
                if engine.failed or engine.pool.stats()["busy"] or engine.count["reused"]:
                    raise RuntimeError("invalid trial")
                records = []
                for j, job in enumerate(jobs, start):
                    response = m.codec.decode(job.output)
                    ans = extract(response)
                    records.append(
                        dict(
                            id=j,
                            prompt_hash=hashed(job.prompt),
                            input=len(job.prompt),
                            count=len(job.output),
                            end=job.reason,
                            output_hash=hashed(job.output),
                            answer=ans,
                            last_number=last_number(response),
                            gold=answers[j],
                            correct=job.reason == "stop" and same(ans, answers[j]),
                        )
                    )
                item = dict(
                    config=config,
                    begin=start,
                    seconds=elapsed,
                    summary=summary(records),
                    retries=m.precision_retries - retries,
                    rows=records,
                )
                part = file.with_suffix(f".{time.time_ns()}.pending")
                part.write_text(json.dumps(item, separators=(",", ":")) + "\n", encoding="utf8")
                part.rename(file)
                print(start, round(elapsed, 2), item["summary"], flush=True)
            finally:
                engine.close()
    nv.nvmlShutdown()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--split", choices=["train", "test"], default="test")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--profile", choices=["control", "speed"])
    p.add_argument("--score", action="store_true")
    p.add_argument("--relaxed", action="store_true")
    p.add_argument("--max-blocks", type=int, default=0)
    args = p.parse_args()
    if args.score:
        print(json.dumps(aggregate(args.out, args.split, relaxed=args.relaxed), indent=2))
    else:
        run(args)


if __name__ == "__main__":
    main()
