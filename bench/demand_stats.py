"""Reproduce the allocation forecast at every admission using event timestamps."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

from .answers import DIGEST
from .demand import PHASES, POLICIES, RULES, SEED, require


def audit_trace(item):
    mode = item["mode"]
    c = item["config"]
    require(
        (c["math"], c["kv"], c["head"], c["policy"], c["pages"], c["slots"])
        == ("stable", "int8", "refine", "fifo", 48, 8),
        "wrong system settings",
    )
    require(
        not c["sharing"] and c["packing"] and c["max_tokens"] == 192 and c["seed"] == SEED,
        "different serving configuration",
    )
    require(c["instructions"] == RULES and c["dataset"] == DIGEST["train"], "different task")
    observations = []
    ids = []
    for phase, group in zip(PHASES, item["groups"], strict=True):
        rows = group["rows"]
        stats = group["changes"]
        require(
            len(rows) == 8 and group["phase"] == phase and group["peak"]["busy"] <= 48, "bad group"
        )
        require(
            stats["completed"] == 8 and stats["generated"] == sum(len(r["stamps"]) for r in rows),
            "completion count",
        )
        require(
            all(
                stats.get(k, 0) == 0
                for k in ("cancelled", "rejected", "failed", "reused", "restored")
            ),
            "unexpected request outcome",
        )
        initial_short = 0
        growth = 0
        for i, r in enumerate(rows):
            full = r["n"] + 191
            stamps = r["stamps"]
            require(
                0 < len(stamps) <= 192
                and stamps == sorted(stamps)
                and 0 <= r["admitted_ms"] <= stamps[0] <= stamps[-1] <= 1000 * group["duration_s"],
                "timeline",
            )
            require(
                0 < r["n"] <= 256 and r["id"] >= 32 and r["reason"] in ("length", "stop"),
                "prompt or answer",
            )
            require(r["reason"] != "length" or len(stamps) == 192, "short capped answer")
            require(all(re.fullmatch("[0-9a-f]{64}", r[k]) for k in ("input", "output")), "digest")
            ids.append(r["id"])
            if mode == "full":
                planned = full
            elif mode == "elastic":
                planned = r["n"] + 1
            else:
                # Read only responses that had finished at admission.
                # Dict insertion order breaks ties within an emission batch.
                earlier = [
                    p
                    for _, p in sorted(
                        (
                            (p["stamps"][-1], p)
                            for p in rows[:i]
                            if p["stamps"][-1] <= r["admitted_ms"]
                        ),
                        key=lambda t: t[0],
                    )
                ]
                window = (observations + earlier)[-8:]
                planned = full
                if len(window) >= 2 and all(x["reason"] == "stop" for x in window):
                    planned = min(
                        full, r["n"] + math.ceil(1.25 * max(len(x["stamps"]) for x in window))
                    )
            require(
                math.ceil(planned / 16) == r["initial_pages"],
                "allocation inconsistent with history",
            )
            initial_short += int(r["initial_pages"] < math.ceil(full / 16))
            growth += max(0, math.ceil((r["n"] + len(stamps) - 1) / 16) - r["initial_pages"])
        if mode == "adaptive":
            require(
                stats.get("predicted_short", 0) == initial_short
                and stats.get("predicted_full", 0) == 8 - initial_short,
                "bad estimation count",
            )
        require(stats.get("growth_pages", 0) == growth, "bad growth count")
        observations.extend(sorted(rows, key=lambda x: x["stamps"][-1]))
    return ids


def summarize(root):
    data = {}
    all_ids = []
    common = []
    for trace in range(3):
        for pos in range(3):
            arm = POLICIES[(trace + pos) % 3]
            d = json.loads((root / f"trace-{trace}-{arm}.json").read_text(encoding="utf8"))
            require(
                (d["trace"], d["mode"], d["position"], d["complete"]) == (trace, arm, pos, True),
                "rotation",
            )
            common.append(d["config"])
            ids = audit_trace(d)
            data[trace, arm] = d["groups"]
            if arm == "full":
                all_ids += ids
    require(
        len(all_ids) == len(set(all_ids)) == 144 and all(c == common[0] for c in common),
        "unmatched traces",
    )
    report = {"config": common[0], "profiles": {}, "matched": 0, "questions": 144}
    for trace in range(3):
        for i in range(6):
            for requests in zip(*(data[trace, p][i]["rows"] for p in POLICIES), strict=True):
                require(
                    len({(r["id"], r["input"], r["n"]) for r in requests}) == 1, "unmatched inputs"
                )
                report["matched"] += int(len({r["output"] for r in requests}) == 1)
    for arm in POLICIES:
        groups = [g for t in range(3) for g in data[t, arm]]
        requests = [q for g in groups for q in g["rows"]]
        totals = [sum(g["duration_s"] for g in data[t, arm]) for t in range(3)]
        curves = []
        for j, phase in enumerate(PHASES):
            samples = [data[t, arm][j] for t in range(3)]
            qs = [r for g in samples for r in g["rows"]]
            curves.append(
                dict(
                    phase=phase,
                    median_s=median(r["duration_s"] for r in samples),
                    median_first_ms=median(q["stamps"][0] for q in qs),
                    longest_gap_ms=max(
                        b - a for q in qs for a, b in zip(q["stamps"], q["stamps"][1:])
                    ),
                    short=sum(q["initial_pages"] < math.ceil((q["n"] + 191) / 16) for q in qs),
                    capped=sum(q["reason"] == "length" for q in qs),
                )
            )
        report["profiles"][arm] = dict(
            trace_seconds=totals,
            median_seconds=median(totals),
            seconds=sum(totals),
            generated=sum(len(r["stamps"]) for r in requests),
            median_first_ms=median(r["stamps"][0] for r in requests),
            peak_gap_ms=max(g["longest_gap_ms"] for g in curves),
            waits=sum(g["changes"].get("growth_waits", 0) for g in groups),
            curve=curves,
        )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("evidence/demand"))
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    report = summarize(args.root)
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    print("All-policy exact IDs", report["matched"], "/", report["questions"])
    for k, v in report["profiles"].items():
        print(k, {f: out for f, out in v.items() if f != "curve"})
        print(k, "seconds", [round(g["median_s"], 3) for g in v["curve"]])
        print(k, "smaller reservations", [g["short"] for g in v["curve"]])


if __name__ == "__main__":
    main()
