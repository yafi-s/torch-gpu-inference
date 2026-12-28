"""Recompute all paired switch effects from the eight complete internal runs."""

from __future__ import annotations

import argparse
import itertools
import json
import random
from pathlib import Path
from statistics import median

from .direct import SHAPES
from .direct_stats import groups, require

ARMS = ["".join(p) for p in itertools.product("01", repeat=3)]
LABELS = ("head", "kv", "prefill")
ORDER = ARMS.copy()
random.Random(1342).shuffle(ORDER)


def compare(active, reference):
    require(active["input_hashes"] == reference["input_hashes"], "unmatched prompt")
    pairs = list(zip(active["token_ids"], reference["token_ids"], strict=True))
    return {
        "ratio": active["output_tps"] / reference["output_tps"],
        "first_ratio": median(reference["ttft_ms"]) / median(active["ttft_ms"]),
        "requests": len(pairs),
        "first_equal": sum(a[0] == b[0] for a, b in pairs),
        "identical": sum(a == b for a, b in pairs),
    }


def summary(entries):
    return {
        "pairs": len(entries),
        "faster": sum(row["ratio"] > 1 for row in entries),
        "ratio": median(row["ratio"] for row in entries),
        "first_ratio": median(row["first_ratio"] for row in entries),
        "requests": sum(row["requests"] for row in entries),
        "first_equal": sum(row["first_equal"] for row in entries),
        "identical": sum(row["identical"] for row in entries),
    }


def audit(root):
    prompts = {}
    manifest = []
    settings = {}
    for arm in ORDER:
        label = "factor" + arm
        name = root / f"direct-7b-{label}-torch-10.json"
        rec = json.loads(name.read_text(encoding="utf8"))
        manifest.append(
            {
                k: rec[k]
                for k in (
                    "source_tokens",
                    "model",
                    "version",
                    "affinity",
                    "driver",
                    "python",
                    "gpu",
                    "torch",
                    "cuda",
                )
            }
        )
        cfg = rec["settings"]
        expected = (
            "refine" if arm[0] == "1" else "fp16",
            "int8" if arm[1] == "1" else "fp16",
            "fp16_64" if arm[2] == "1" else "fp32",
        )
        require((cfg["head"], cfg["kv"], cfg["prefill_math"]) == expected, "bad factor values")
        require(
            cfg["max_model_len"] == 2560 and cfg["packed"] and cfg["packed_prompts"] > 0,
            "changed workload settings",
        )
        require(cfg["paged_kv_bytes"] == 2560 * (29568 if arm[1] == "1" else 57344), "cache size")
        require(
            cfg["host_head_bytes"] == (152064 * 3584 * 2 if arm[0] == "1" else 0), "head placement"
        )
        settings[arm] = cfg
        data = groups(root, "7b-" + label, ["torch"], [10])
        for (_, _, batch, n, idx), row in data.items():
            prompts[arm, batch, n, idx] = row
    require(all(x == manifest[0] for x in manifest), "host or software drift")
    require(
        manifest[0]["version"].startswith("d9309ad")
        and manifest[0]["affinity"] == [0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 14, 15],
        "revision or processor mismatch",
    )
    return prompts, manifest[0], settings


def analyze(root):
    data, environment, settings = audit(root)
    cells = {}
    edges = {}
    for arm in ARMS:
        rows = []
        per_shape = []
        for b, n in SHAPES:
            run = [data[arm, b, n, i] for i in range(4)]
            pairs = [compare(t, data["000", b, n, i]) for i, t in enumerate(run)]
            rows += pairs
            per_shape.append(
                dict(batch=b, length=n, **summary(pairs), tps=median(t["output_tps"] for t in run))
            )
        cells[arm] = dict(**summary(rows), shapes=per_shape, packed=settings[arm]["packed_prompts"])
    for j, variable in enumerate(LABELS):
        all_rows = []
        measures = []
        for b, n in SHAPES:
            rows = []
            for off in ARMS:
                if off[j] == "1":
                    continue
                on = off[:j] + "1" + off[j + 1 :]
                for idx in range(4):
                    pair = compare(data[on, b, n, idx], data[off, b, n, idx])
                    rows.append(dict(off=off, on=on, index=idx, **pair))
            measures.append(dict(batch=b, length=n, **summary(rows), raw=rows))
            all_rows += rows
        edges[variable] = dict(**summary(all_rows), shapes=measures)
    return dict(environment=environment, order=ORDER, cells=cells, effects=edges)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("evidence/factors"))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    result = analyze(a.root)
    if a.out:
        with a.out.open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    for kind in ("cells", "effects"):
        for name, v in result[kind].items():
            print(
                name,
                "vs control" if kind == "cells" else "paired on/off",
                f"{v['ratio'] - 1:+.2%}, identical {v['identical']}/{v['requests']}",
                "rate changes",
                [f"{r['ratio'] - 1:+.2%}" for r in v["shapes"]],
            )


if __name__ == "__main__":
    main()
