"""Recompute the four-arm greedy serving study from the timed groups.

Standard library only. Reads the original per-request IDs instead of any
previously computed aggregates. See docs/BOUNDED_HEAD.md for the protocol.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

from .direct import SHAPES
from .direct_stats import groups, require, summarize

ARMS = ("vllm", "control", "bounded", "torch")
ROUNDS = range(6, 10)
LABEL = "7b-wave"


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def validate(root, label):
    versions = set()
    for i in ROUNDS:
        for arm in ARMS:
            f = root / f"direct-{label}-{arm}-{i}.json"
            v = load(f)
            opts = v["settings"]
            versions.add(
                tuple(
                    v[k]
                    for k in [
                        "version",
                        "model",
                        "source_tokens",
                        "gpu",
                        "driver",
                        "python",
                        "torch",
                        "cuda",
                    ]
                )
            )
            require(v["affinity"] == [0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 14, 15], f"affinity in {f}")
            require(
                v["model"] == "Qwen2.5-7B-Instruct-AWQ" and opts["max_model_len"] == 2560,
                "incorrect model or context",
            )
            if arm == "vllm":
                cfg = opts["compilation_config"]
                require(
                    opts["vllm"] == "0.36.0"
                    and cfg["mode"] == 3
                    and cfg["cudagraph_mode"] == "FULL_DECODE_ONLY"
                    and cfg["cudagraph_capture_sizes"] == [1, 2, 4, 8]
                    and opts["loader_pread"]
                    and opts["map_vocab_during_load"]
                    and opts["chunked_projections"] == 112
                    and opts["kv_cache_memory_bytes"] == 160 * 2**20,
                    "changed vLLM settings",
                )
            else:
                kv, head, math_mode = {
                    "torch": ("int8", "refine", "fp16_64"),
                    "control": ("fp16", "fp16", "fp32"),
                    "bounded": ("fp16", "bounded", "fp32"),
                }[arm]
                require(
                    (opts["kv"], opts["head"], opts["prefill_math"]) == (kv, head, math_mode),
                    f"unexpected settings in {f}",
                )
                require(
                    opts["packed"] and opts["packed_prompts"] > 0 and not opts["precision_retries"],
                    "unexpected fallback",
                )
                require(
                    opts["paged_kv_bytes"] == 2560 * (29568 if kv == "int8" else 57344),
                    f"wrong payload in {f}",
                )
                require(
                    opts["graph_buckets"] == [[b, w] for b in [1, 2, 4, 8] for w in [32, 160]],
                    "absent graph bucket",
                )
                require(
                    opts["host_head_bytes"] == (0 if arm == "control" else 152064 * 3584 * 2),
                    "wrong mapped head",
                )
            for t in v["trials"]:
                b = t["batch"]
                require(
                    len(t["input_hashes"]) == b
                    and all(re.fullmatch(r"[0-9a-f]{64}", x) for x in t["input_hashes"]),
                    "bad input hash",
                )
                require(
                    all(
                        type(tok) is int and 0 <= tok < 152064
                        for seq in t["token_ids"]
                        for tok in seq
                    ),
                    "invalid token ID",
                )
                require(
                    math.isfinite(t["elapsed_ms"])
                    and all(math.isfinite(r) and r > 0 for r in t["row_tps"]),
                    "invalid timing",
                )
    require(len(versions) == 1, "different engine revisions, software or host")
    src = next(iter(versions))
    return dict(
        zip(
            ["version", "model", "source_tokens", "gpu", "driver", "python", "torch", "cuda"],
            src,
            strict=True,
        )
    )


def compare(left, right):
    require(left["input_hashes"] == right["input_hashes"], "mismatched prompts")
    lengths = []
    for a, b in zip(left["token_ids"], right["token_ids"], strict=True):
        lengths.append(
            next((i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y), len(a))
        )
    return {
        "output_ratio": left["output_tps"] / right["output_tps"],
        "first_token_ms_ratio": median(left["ttft_ms"]) / median(right["ttft_ms"]),
        "common_prefix_tokens": lengths,
    }


def study(root, label=LABEL):
    record = validate(root, label)
    raw = groups(root, label, ARMS, ROUNDS)
    record["summary"] = summarize(root, label, ARMS, ROUNDS)
    record["paired"] = []
    for other in ("vllm", "control"):
        for arm in ARMS:
            if arm == other:
                continue
            for b, length in SHAPES:
                pairs = []
                rounds = []
                for r in ROUNDS:
                    local = []
                    for rep in range(4):
                        k = (r, b, length, rep)
                        pair = compare(raw[(arm, *k)], raw[(other, *k)])
                        pairs.append({"round": r, "repeat": rep, **pair})
                        local.append(pair["output_ratio"])
                    rounds.append(median(local))
                ratios = [p["output_ratio"] for p in pairs]
                same = [n for p in pairs for n in p["common_prefix_tokens"]]
                record["paired"].append(
                    {
                        "engine": arm,
                        "reference": other,
                        "batch": b,
                        "length": length,
                        "trials": pairs,
                        "launch_ratios": rounds,
                        "ratio": median(ratios),
                        "wins": sum(x > 1 for x in ratios),
                        "requests": len(same),
                        "first_equal": sum(n > 0 for n in same),
                        "identical": sum(n == 96 for n in same),
                        "mean_prefix": sum(same) / len(same),
                    }
                )
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("evidence/direct"))
    p.add_argument("--label", default=LABEL)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    record = study(a.root, a.label)
    for row in record["summary"]:
        print(
            "{batch} x {length:<4} {engine:>9} {out_tps:7.2f} tok/s  first {median_first_ms:6.1f} ms   vLLM {ratio:.3f}x  {wins:2d}/16 wins   first {first_equal}/{requests}   full {identical}/{requests}".format(
                **row
            )
        )
    for target in ("vllm", "control"):
        for arm in ARMS:
            if arm == target:
                continue
            data = [p for p in record["paired"] if p["engine"] == arm and p["reference"] == target]
            counts = {
                key: sum(r[key] for r in data)
                for key in ("wins", "requests", "first_equal", "identical")
            }
            print(arm, "vs", target, counts, "ratios", [round(r["ratio"], 4) for r in data])
    if a.out:
        with a.out.open("x", encoding="utf8") as f:
            json.dump(record, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
