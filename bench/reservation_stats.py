"""Audit the full/elastic pressure experiment using the recorded timelines."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median

from .reservations import CASES, MODES, require


def close(a, b):
    require(math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-7), f"{a} vs {b}")


def validate_trial(t, pages, n, cap, scenario):
    mode = t["mode"]
    require(mode in MODES and len(t["rows"]) == n, "missing request")
    total = 0
    gaps = []
    first = []
    for row in t["rows"]:
        stamps = row["ms"]
        require(0 < len(stamps) == len(row["ids"]) <= cap, "wrong output size")
        require(row["reason"] in ("stop", "length"), "unfinished request")
        if row["reason"] == "length" or scenario == "saturated":
            require(len(stamps) == cap, "truncated output")
        require(
            0 <= row["admission_ms"] <= stamps[0] <= stamps[-1] <= t["elapsed_s"] * 1000,
            "invalid admission or finish",
        )
        require(stamps == sorted(stamps) and 0 <= row["reused"] < row["prompt"], "noncausal trace")
        require(0 < row["prompt"] <= 768 - cap and row["reused"] % 16 == 0, "wrong prompt")
        require(all(0 <= tok < 152064 for tok in row["ids"]), "bad output ID")
        total += len(stamps)
        gaps.extend(b - a for a, b in zip(stamps, stamps[1:]))
        first.append(stamps[0])
    require(t["pool"]["busy"] == 0 and t["pool"]["free"] + t["pool"]["idle"] == pages, "page leak")
    require(
        0 < t["peak"]["busy"] <= pages and t["peak"]["logical"] >= t["peak"]["busy"], "bad peaks"
    )
    r = t["reservation"]
    require(mode == r["mode"] and 1 <= r["peak_active"] <= 8, "wrong policy")
    require(
        sum(i[2] for i in t["steps"]) == total == t["tokens"] == t["stats"]["generated"],
        "lost output",
    )
    require(
        all(0 <= a <= 8 and 0 <= q <= n and 0 <= k <= 8 and a + q <= n for a, q, k in t["steps"]),
        "queue metrics",
    )
    require(t["steps"][-1][:2] == [0, 0] and t["stats"]["completed"] == n, "unserved request")
    require(
        not any(t["stats"][x] for x in ("failed", "cancelled", "rejected", "restored", "proposed")),
        "failed or ineligible request",
    )
    require(t["stats"]["reused"] == sum(x["reused"] for x in t["rows"]), "reuse mismatch")
    require(not t["retries"], "precision fallback")
    if mode == "full":
        require(
            not any(
                r[k]
                for k in (
                    "growth_calls",
                    "growth_pages",
                    "growth_waits",
                    "holds",
                    "peak_unreserved_pages",
                )
            ),
            "full mode grew",
        )
    else:
        # With drafting off, a job starts with prompt plus at most one
        # consumed output. It never needs a page for the final emitted ID.
        needed = sum(
            math.ceil((row["prompt"] + len(row["ids"]) - 1) / 16)
            - math.ceil((row["prompt"] + min(1, cap - 1)) / 16)
            for row in t["rows"]
            if len(row["ids"]) >= 2
        )
        require(r["growth_calls"] == r["growth_pages"] == needed, "unexpected growth")
    close(total / t["elapsed_s"], t["output_tps"])
    close(median(first), t["median_first_ms"])
    close(max(first), t["worst_first_ms"])
    close(max(gaps, default=0), t["longest_gap_ms"])


def compute(root):
    rows = []
    traces = {}
    versions = set()
    for precision in ("stable", "fp16_64"):
        for j, (scenario, n, pages, cap) in enumerate(CASES):
            pairs = []
            same = 0
            for rep in range(3):
                path = root / f"{precision}-{scenario}-{rep}.json"
                item = json.loads(path.read_text(encoding="utf8"))
                cfg = item["config"]
                require(
                    item.get("complete")
                    and item["pages"] == pages
                    and item["scenario"] == scenario
                    and item["repeat"] == rep
                    and item["requests"] == n
                    and item["cap"] == cap,
                    "inconsistent trial definition",
                )
                require(
                    cfg["math"] == precision
                    and cfg["kv"] == "int8"
                    and cfg["policy"] == "fifo"
                    and cfg["packing"]
                    and cfg["sharing"]
                    and cfg["head"] == "refine"
                    and cfg["batch"] == 8
                    and cfg["host"] == cfg["lookahead"] == 0
                    and item["kv_bytes"] == pages * 16 * 29568,
                    "different backend",
                )
                versions.add(
                    json.dumps({k: v for k, v in cfg.items() if k != "math"}, sort_keys=True)
                )
                order = MODES[::-1] if (rep + j) % 2 else MODES
                require(tuple(t["mode"] for t in item["trials"]) == order, "trial order")
                pair = {t["mode"]: t for t in item["trials"]}
                for mode in MODES:
                    trial = pair[mode]
                    validate_trial(trial, pages, n, cap, scenario)
                    trace = [(r["input"], r["prompt"]) for r in trial["rows"]]
                    key = ("short" if scenario == "roomy" else scenario, rep)
                    require(traces.setdefault(key, trace) == trace, "different inputs")
                matched = sum(
                    x["ids"] == y["ids"]
                    for x, y in zip(pair["full"]["rows"], pair["elastic"]["rows"], strict=True)
                )
                require(matched == item["identical"], "mismatched count")
                same += matched
                pairs.append(pair)
            result = {
                "arithmetic": precision,
                "case": scenario,
                "pages": pages,
                "requests": n * 3,
                "identical": same,
            }
            for mode in MODES:
                entries = [p[mode] for p in pairs]
                result[mode] = {
                    **{
                        key: median(t[key] for t in entries)
                        for key in ("elapsed_s", "output_tps", "median_first_ms", "worst_first_ms")
                    },
                    "max_gap_ms": max(t["longest_gap_ms"] for t in entries),
                    "peak_busy": max(t["peak"]["busy"] for t in entries),
                    "peak_active": max(t["reservation"]["peak_active"] for t in entries),
                    "growth_pages": sum(t["reservation"]["growth_pages"] for t in entries),
                    "waits": sum(t["reservation"]["growth_waits"] for t in entries),
                    "tokens": sum(t["tokens"] for t in entries),
                }
            result["elapsed_ratios"] = [
                p["full"]["elapsed_s"] / p["elastic"]["elapsed_s"] for p in pairs
            ]
            result["median_ratio"] = median(result["elapsed_ratios"])
            rows.append(result)
    require(len(versions) == 1, "measurement configuration drift")
    return {"common": json.loads(versions.pop()), "rows": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("evidence/reservations"))
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = compute(args.root)
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    for v in result["rows"]:
        a, b = v["full"], v["elastic"]
        print(
            v["arithmetic"],
            v["case"],
            f"{v['identical']}/{v['requests']} equal",
            f"{a['elapsed_s']:.3f} vs {b['elapsed_s']:.3f}s, ratio {v['median_ratio']:.3f}",
            f"first {a['median_first_ms']:.1f} vs {b['median_first_ms']:.1f} ms",
            f"max gap {a['max_gap_ms']:.1f} vs {b['max_gap_ms']:.1f} ms",
            f"peak active {a['peak_active']} vs {b['peak_active']}",
        )


if __name__ == "__main__":
    main()
