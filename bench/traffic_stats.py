"""Request-timeline audit for the three-engine prefix comparison. No CUDA imports."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

from .traffic import ARMS, SCENARIOS, check


def percentile(numbers, fraction):
    ordered = sorted(numbers)
    pos = (len(ordered) - 1) * fraction
    i = int(pos)
    diff = pos - i
    return ordered[i] + diff * (ordered[min(i + 1, len(ordered) - 1)] - ordered[i])


def check_case(case, scenario):
    rows = case["requests"]
    n = 24 if scenario == "arrivals" else 16
    check(
        len(rows) == n and 0 < case["elapsed"] < math.inf and case["steps"] >= 64,
        "trace dimensions",
    )
    for i, r in enumerate(rows):
        check((r["request"], r["due"]) == (i, 150 * i if n == 24 else 0), "bad schedule")
        expected = (128, 512, 768, 256, 1024, 384)[i % 6] if n == 24 else 768
        check(r["tokens"] == expected and re.fullmatch(r"[a-f0-9]{64}", r["input_hash"]), "prompt")
        check(0 <= r["reused"] <= r["tokens"] and r["reused"] % 16 == 0, "prefix count")
        times = r["stamps"]
        check(
            0 <= r["due"] <= r["enqueued"] <= times[0] <= times[-1] <= 1000 * case["elapsed"],
            "time outside trial",
        )
        check(times == sorted(times) and len(times) == len(r["output"]) == 64, "token timestamps")
        check(all(0 <= t < 152064 for t in r["output"]), "wrong output ID")


def validate(root):
    trials = {}
    setups = {}
    meta = []
    for r in (1, 2, 3):
        for arm in ARMS:
            file = root / f"traffic-{arm}-{r}.json"
            d = json.loads(file.read_text(encoding="utf8"))
            check(
                d.get("finished") and not d["pilot"] and d["run"] == r and d["engine"] == arm,
                "invalid launch",
            )
            check(
                d["budget"] == 64 and d["affinity"] == [0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 14, 15],
                "wrong host",
            )
            meta.append(
                {
                    k: d[k]
                    for k in (
                        "version",
                        "gpu",
                        "python",
                        "torch",
                        "cuda",
                        "driver",
                        "model",
                        "source",
                    )
                }
            )
            conf = d["settings"]
            check(
                (conf["max_model_len"], conf["physical_pages"], conf["page_size"])
                == (2560, 160, 16),
                "unequal usable physical capacity",
            )
            if arm == "vllm":
                check(
                    conf["compilation_config"]["mode"] == 3
                    and conf["enable_prefix_caching"]
                    and conf["kv_cache_memory_bytes"] == 161 * 16 * 57344
                    and conf["null_blocks"] == 1
                    and conf["scheduling_policy"] == "fcfs"
                    and conf["block_size"] == 16
                    and conf["max_num_batched_tokens"] == 512
                    and conf["max_num_seqs"] == 8
                    and conf["chunked_projections"] == 112
                    and conf["total_blocks"] == 161,
                    "baseline settings",
                )
            else:
                expected = (
                    ("int8", "refine", "fp16_64") if arm == "torch" else ("fp16", "bounded", "fp32")
                )
                check(
                    (conf["kv"], conf["head"], conf["prefill_math"]) == expected, "Torch precision"
                )
                check(
                    conf["sharing"]
                    and conf["policy"] == "fifo"
                    and conf["reservation"] == "full"
                    and conf["prompt_attention"] == "tiled"
                    and conf["packed"]
                    and not conf["precision_retries"],
                    "Torch options",
                )
            setups[arm] = conf
            order = SCENARIOS[r % 3 :] + SCENARIOS[: r % 3]
            check(tuple(d["cases"]) == order, "trace rotation")
            for scenario, case in d["cases"].items():
                check_case(case, scenario)
                trials[scenario, arm, r] = case
    check(all(item == meta[0] for item in meta), "software, checkpoint or device changed")
    check(
        meta[0]["torch"] == "2.14.1+cu132" and meta[0]["cuda"] == "13.2", "wrong library versions"
    )
    return meta[0], trials


def summarize(root):
    meta, trials = validate(root)
    summary = []
    for scenario in SCENARIOS:
        for arm in ARMS:
            items = []
            rates = []
            ratios = []
            first = identical = 0
            for r in range(1, 4):
                base = trials[scenario, "vllm", r]
                run = trials[scenario, arm, r]
                rates.append(64 * len(run["requests"]) / run["elapsed"])
                ratios.append(base["elapsed"] / run["elapsed"])
                for a, b in zip(base["requests"], run["requests"], strict=True):
                    check(
                        (a["due"], a["input_hash"], a["tokens"])
                        == (b["due"], b["input_hash"], b["tokens"]),
                        "unpaired input",
                    )
                    first += int(a["output"][0] == b["output"][0])
                    identical += int(a["output"] == b["output"])
                    items.append(b)
            prompts = sum(r["tokens"] for r in items)
            reused = sum(r["reused"] for r in items)
            ttft = [r["stamps"][0] - r["due"] for r in items]
            tpot = [(r["stamps"][-1] - r["stamps"][0]) / 63 for r in items]
            gaps = [b - a for r in items for a, b in zip(r["stamps"], r["stamps"][1:])]
            meeting = sum(x <= 1000 and y <= 20 for x, y in zip(ttft, tpot, strict=True))
            summary.append(
                dict(
                    scenario=scenario,
                    engine=arm,
                    requests=len(items),
                    rates=rates,
                    tokens_per_s=median(rates),
                    ratios=ratios,
                    paired_ratio=median(ratios),
                    first_equal=first,
                    identical=identical,
                    ttft_ms=median(ttft),
                    ttft_p95_ms=percentile(ttft, 0.95),
                    max_submit_delay=max(r["enqueued"] - r["due"] for r in items),
                    tpot_ms=median(tpot),
                    max_gap_ms=max(gaps),
                    meets_target=meeting,
                    prompt_tokens=prompts,
                    hit_tokens=reused,
                    hit_rate=reused / prompts,
                )
            )
    return {"config": meta, "summary": summary}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("evidence/traffic"))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    result = summarize(a.root)
    for r in result["summary"]:
        print(
            "{scenario:12} {engine:8} {tokens_per_s:6.1f} tok/s {paired_ratio:.3f}x  "
            "TTFT p50/p95 {ttft_ms:4.0f}/{ttft_p95_ms:4.0f} ms  gap {max_gap_ms:.1f}  "
            "target {meets_target}/{requests}, hits {hit_rate:.1%}, identity {identical}/{requests}".format(
                **r
            )
        )
    if a.out:
        with a.out.open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
