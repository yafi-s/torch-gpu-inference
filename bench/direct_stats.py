"""Recompute matched engine metrics from request-level trials, without a GPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from .direct import SHAPES


def require(condition, why):
    if not condition:
        raise ValueError(why)


def groups(root, label, engines, rounds):
    by = {}
    for tag in engines:
        for n in rounds:
            p = root / f"direct-{label}-{tag}-{n}.json"
            item = json.loads(p.read_text(encoding="utf8"))
            require(item.get("finished") and item["round"] == n and item["engine"] == tag, p.name)
            require(item["requested_output"] == 96, "unexpected requested output")
            opts = item["settings"]
            if tag == "vllm":
                require(
                    not opts["enable_prefix_caching"]
                    and opts["max_num_seqs"] == 8
                    and opts["max_num_batched_tokens"] == 512
                    and opts["dtype"] == "float16"
                    and opts["tensor_parallel_size"] == 1,
                    "unexpected external runtime options",
                )
                if "7B" in item["model"]:
                    require(opts["chunked_projections"] == 112, "conversion count")
            else:
                require(not opts["precision_retries"], "a mixed trial retried a chunk")
            seen = set()
            for r in item["trials"]:
                key = (r["batch"], r["length"], r["repeat"])
                require(key not in seen, "duplicate group")
                seen.add(key)
                b = r["batch"]
                require(r["tokens"] == b * 96 and len(r["token_ids"]) == b, "wrong group size")
                require(all(len(a) == 96 for a in r["token_ids"]), "wrong request size")
                require(
                    0 < r["elapsed_ms"]
                    and abs(r["output_tps"] - 1000 * r["tokens"] / r["elapsed_ms"]) < 1e-5,
                    "throughput mismatch",
                )
                require(
                    len(r["ttft_ms"]) == len(r["row_tps"]) == b
                    and all(0 < x < r["elapsed_ms"] for x in r["ttft_ms"]),
                    "invalid first-token timing",
                )
                if r["repeat"] >= 0:
                    by[(tag, n, *key)] = r
            require(
                seen == {(b, length, i) for b, length in SHAPES for i in range(-1, 4)},
                "missing or unexpected cells",
            )
    return by


def summarize(root, label, engines, rounds=range(3)):
    data = groups(root, label, engines, rounds)
    rows = []
    for b, length in SHAPES:
        for tag in engines:
            first = exact = total = 0
            lengths = []
            trials = []
            ratios = []
            per_run = []
            for n in rounds:
                run = []
                for rep in range(4):
                    gold = data[("vllm", n, b, length, rep)]
                    other = data[(tag, n, b, length, rep)]
                    require(other["input_hashes"] == gold["input_hashes"], "prompt mismatch")
                    for u, v in zip(gold["token_ids"], other["token_ids"], strict=True):
                        first += int(u[0] == v[0])
                        exact += int(u == v)
                        total += 1
                        lengths.append(
                            next((j for j, (x, y) in enumerate(zip(u, v)) if x != y), len(u))
                        )
                    trials.append(other)
                    run.append(other["output_tps"] / gold["output_tps"])
                ratios.extend(run)
                per_run.append(median(run))
            rows.append(
                {
                    "engine": tag,
                    "batch": b,
                    "length": length,
                    "trials": len(trials),
                    "requests": total,
                    "out_tps": median(x["output_tps"] for x in trials),
                    "decode_tps": median(y for x in trials for y in x["row_tps"]),
                    "median_first_ms": median(y for x in trials for y in x["ttft_ms"]),
                    "median_last_first_ms": median(max(x["ttft_ms"]) for x in trials),
                    "time_ms": median(x["elapsed_ms"] for x in trials),
                    "peak_allocated_mib": max(x["peak_allocated_mib"] for x in trials),
                    "peak_reserved_mib": max(x["peak_reserved_mib"] for x in trials),
                    "peak_device_used_mib": max(x["gpu_used_mib"] for x in trials),
                    "ratio": median(ratios),
                    "wins": sum(r > 1 for r in ratios),
                    "round_ratios": per_run,
                    "first_equal": first,
                    "identical": exact,
                    "same_prefix_mean": sum(lengths) / len(lengths),
                }
            )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("evidence/direct"))
    p.add_argument("--label", default="7b-build7")
    p.add_argument("--engines", nargs="+", default=["vllm", "control", "torch"])
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--start", type=int, help="index of first independent launch")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    start = (3 if a.label in ("7b-build7", "small-build3") else 0) if a.start is None else a.start
    rows = summarize(a.root, a.label, a.engines, range(start, start + a.rounds))
    for r in rows:
        print(
            "{engine:>8} {batch} × {length:4}  {out_tps:7.2f} tok/s   {median_first_ms:7.1f} ms  "
            "ratio {ratio:.3f}   exact {identical}/{requests}   first {first_equal}/{requests}".format(
                **r
            )
        )
    if a.out:
        a.out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
