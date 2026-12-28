"""Audit two FA2 sweeps and recompute paired statistics. Python standard library only."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median

FLASH = "vllm_fa2_fp16"
LOCAL = ("local_fp16", "centered_int8", "centered_int4")
FIRST = [(1, 129), (1, 513), (1, 2049), (4, 513), (8, 129)]
STRESS = [(1, 64), (8, 64), (8, 2048), (1, 8192), (8, 8192)]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _validate(record, reverse):
    args = record["args"]
    require(record["status"] == "complete" and not args["smoke"], "need a complete sweep")
    require(args["reverse"] == reverse and args["graph"] and args["batch_graph"], "run mode")
    require(args["iterations"] == 32 and args["repeats"] == 16, "timing counts")
    require(record["op_schema"].startswith("_vllm_fa2_C::varlen_fwd("), "wrong operator")
    require(record["page"] == 16 and record["atol"] == record["rtol"] == 0.002, "settings")
    shapes = [(d, b, n) for d in (64, 128) for b, n in FIRST + STRESS]
    if reverse:
        shapes.reverse()
    for (d, b, n), row in zip(shapes, record["rows"], strict=True):
        require((d, b, n) == (row["head_dim"], row["batch"], row["tokens"]), "shape order")
        require(row["group"] == ("first_decode" if (b, n) in FIRST else "stress"), "group")
        kv = d // 32
        pages = b * math.ceil(n / 16)
        require(row["observed_fa2_calls_in_probe"] == 1, "FA2 dispatch")
        require(row["kv_heads"] == kv and row["q_heads"] == 7 * kv, "GQA")
        require(row["fa2_key_shape"] == [pages, 16, kv, d], "page layout")
        require(
            row["fa2_key_stride"] == [32 * kv * d, 2 * kv * d, 2 * d, 1]
            and row["fa2_value_offset"] == d,
            "interleaving",
        )
        raw = row["raw_us"]
        require(set(raw) == {FLASH, *LOCAL}, "timing paths")
        for name, width in zip((FLASH, *LOCAL), (2 * d, 2 * d, d + 4, d // 2 + 4), strict=True):
            require(row["kv_bytes"][name] == 2 * pages * 16 * kv * width, "cache accounting")
            times = raw[name]
            require(
                len(times) == 16 and all(math.isfinite(t) and t > 0 for t in times), "invalid time"
            )
            require(median(times) == row["median_us"][name], "median time")
            for key in ("kernel_vs_stored_fp32", "total_vs_original_fp32"):
                err = row[key][name]
                require(0 <= err["rmse"] <= err["max_abs"] < math.inf, "invalid error")
            if name == FLASH:
                continue
            ratios = [a / t for a, t in zip(raw[FLASH], times, strict=True)]
            require(row["median_paired_fa2_over_local"][name] == median(ratios), "paired ratio")
            require(
                row["paired_local_faster_count"][name] == sum(x > 1 for x in ratios), "win count"
            )


def summarize(primary, repeat):
    _validate(primary, False)
    _validate(repeat, True)
    require(primary["args"]["seed"] != repeat["args"]["seed"], "repeat must use fresh inputs")
    for key in (
        "torch",
        "cuda",
        "driver",
        "device",
        "vllm_version",
        "installed_sha256",
        "local_lf_sha256",
    ):
        require(primary[key] == repeat[key], f"different {key}")
    pairs = list(zip(primary["rows"], reversed(repeat["rows"]), strict=True))
    result = {}
    for name in LOCAL:
        summary = {}
        for group in ("all", "first_decode", "stress", 64, 128):
            cells = [
                (a["median_paired_fa2_over_local"][name], b["median_paired_fa2_over_local"][name])
                for a, b in pairs
                if group in ("all", a["group"], a["head_dim"])
            ]
            runs = list(zip(*cells, strict=True))
            summary[group] = {
                "shapes": len(cells),
                "median_ratio": list(map(median, runs)),
                "wins": [sum(x > 1 for x in run) for run in runs],
                "wins_both": sum(min(x) > 1 for x in cells),
                "above_1.05_both": sum(min(x) > 1.05 for x in cells),
            }
        result[name] = summary
    result["worst_max_abs"] = {
        name: {
            key: max(row[key][name]["max_abs"] for pair in pairs for row in pair)
            for key in ("kernel_vs_stored_fp32", "total_vs_original_fp32")
        }
        for name in (FLASH, *LOCAL)
    }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--primary", type=Path, default=Path("evidence/flash-rtx3070.json"))
    p.add_argument("--repeat", type=Path, default=Path("evidence/flash-rtx3070-reverse.json"))
    args = p.parse_args()
    print(
        json.dumps(
            summarize(
                *(json.loads(p.read_text(encoding="utf-8")) for p in (args.primary, args.repeat))
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
