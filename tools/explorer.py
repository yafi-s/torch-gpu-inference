"""Build the offline explorer with Python's standard library. Run from any directory."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from decimal import Decimal
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "tools" / "explorer"
OUTPUT = ROOT / "artifacts" / "benchmarks.html"
SHAPES = [(1, 128), (1, 512), (1, 2048), (4, 512), (8, 128)]


def check(ok, context):
    if not ok:
        raise ValueError(f"Benchmark evidence mismatch in {context}")


def read(name):
    return json.loads((ROOT / "evidence" / f"{name}.json").read_text(encoding="utf-8-sig"))


def fields(obj, keys):
    return {key: obj[key] for key in keys.split()}


class IncompleteRun(Exception):
    """A partially written comparison cannot replace the original data."""


def complete(ok, context):
    if not ok:
        raise IncompleteRun(context)


def validate_summary(summary, observations, engine):
    records = [item[engine] for item in observations]
    ratios = [
        a["output_tps"] / pair["vllm"]["output_tps"] for a, pair in zip(records, observations)
    ]
    lengths = []
    for obs in observations:
        for a, b in zip(obs[engine]["token_ids"], obs["vllm"]["token_ids"], strict=True):
            lengths.append(next((i for i in range(96) if a[i] != b[i]), 96))
    expected = {
        "trials": len(records),
        "requests": len(lengths),
        "out_tps": median(r["output_tps"] for r in records),
        "time_ms": median(r["elapsed_ms"] for r in records),
        "median_first_ms": median(t for r in records for t in r["ttft_ms"]),
        "ratio": median(ratios),
        "wins": sum(r > 1 for r in ratios),
        "first_equal": sum(n > 0 for n in lengths),
        "identical": lengths.count(96),
    }
    for k, v in expected.items():
        equal = summary[k] == v if isinstance(v, int) else math.isclose(summary[k], v, rel_tol=1e-9)
        check(equal, (engine, k, v))
    check(len(summary["round_ratios"]) * 4 == len(records), engine)
    for i in range(len(records) // 4):
        check(math.isclose(summary["round_ratios"][i], median(ratios[i * 4 : i * 4 + 4])), engine)


def bounded_audit():
    audit = read("bounded-7b")
    blocks = audit["blocks"]
    check(len(blocks) == 64 and audit["n"] == 16384, "bounded sample")
    changes = 0
    for block in blocks:
        ids = block["top_ids"]
        check(len(ids["fixed_order"]) == 256 and ids["fixed_order"] == ids["bounded"], "winner")
        check(block["changed_score"] == block["bad_intervals"] == 0, "bounded scores")
        changes += sum(a != b for a, b in zip(ids["fixed_order"], ids["int8"], strict=True))
    check(changes == audit["checks"]["unrefined_id_changes"], "INT8 audit")
    return {"n": audit["n"], "changes": changes}


def direct(size, label=None, *, wave=False):
    matched = label is None
    rounds = [3, 4, 5] if matched else [0, 1, 2]
    engines = ["vllm", "control", "torch"] if size == "7b" else ["vllm", "torch"]
    source = f"matched-{size}" if matched else f"summary-{size}"
    if wave:
        from bench.sweep import ARMS, LABEL, ROUNDS, study

        engines, rounds, label = list(ARMS), list(ROUNDS), LABEL
        source = "wave-summary"
    document = read(f"direct/{source}")
    if matched:
        if wave:
            check(document == study(ROOT / "evidence" / "direct"), source)
            processes = read("direct/wave-launches")["processes"]
            for p in processes:
                position = (engines.index(p["engine"]) - rounds.index(p["round"])) % len(engines)
                check(p["position"] == position, "four-profile rotation")
        else:
            label = document["label"]
            check(re.fullmatch(r"[A-Za-z0-9_-]+", label), source)
            processes = document.get("processes", [])
        launches = {(p["engine"], p["round"]) for p in processes}
        expected_launches = {(engine, launch) for engine in engines for launch in rounds}
        complete(launches == expected_launches and len(processes) == len(launches), source)
        summary = document.get("summary", [])
    else:
        summary = document
    complete(len(summary) == len(SHAPES) * len(engines), source)
    setups, trials = {}, {}
    expected = {(b, length, rep) for b, length in SHAPES for rep in range(-1, 4)}
    for engine in engines:
        for launch in rounds:
            name = f"direct/direct-{label}-{engine}-{launch}"
            data = read(name)
            complete(data.get("finished") is True, name)
            check(data["engine"] == engine and data["round"] == launch, name)
            check(data["requested_output"] == 96, name)
            setup = fields(
                data, "gpu driver python torch cuda model version source_tokens settings"
            )
            if matched:
                check((setup["torch"], setup["cuda"]) == ("2.14.1+cu132", "13.2"), name)
                check(setup["python"] == setups.get("vllm", setup)["python"], name)
            if engine != "vllm":
                config = setup["settings"]
                check(config.get("packed", False) is matched, name)
                check((config.pop("packed_prompts", 0) > 0) == matched, name)
            check(setups.setdefault(engine, setup) == setup, name)
            for k in ["gpu", "driver", "model", "source_tokens", "version"]:
                check(setups["vllm"][k] == setup[k], (name, k))
            rows = {(r["batch"], r["length"], r["repeat"]): r for r in data["trials"]}
            complete(set(rows) == expected and len(data["trials"]) == len(expected), name)
            trials[engine, launch] = rows
    port = setups["vllm"]["settings"]
    capacity = 2560 if size == "7b" and matched else 4096
    check(port["vllm"] == "0.36.0", label)
    check(port["compilation_config"]["mode"] == (3 if matched else 0), label)
    check(port["compilation_config"]["cudagraph_mode"] == "FULL_DECODE_ONLY", label)
    check(port["max_model_len"] == capacity and not port["enable_prefix_caching"], label)
    if size == "7b":
        check(port["chunked_projections"] == 112, label)
        check(port["kv_cache_memory_bytes"] == (160 if matched else 256) * 2**20, label)
    for engine in engines[1:]:
        options = setups[engine]["settings"]
        check(not options["precision_retries"], engine)
        check(options.get("max_model_len", capacity) == capacity, engine)
        if engine in ("control", "bounded"):
            check(options["prefill_math"] == "fp32", engine)
        if size == "7b" and engine == "torch":
            check(
                (options["kv"], options["head"], options["prefill_math"])
                == ("int8", "refine", "fp16_64"),
                label,
            )
        else:
            head = "bounded" if engine == "bounded" else "fp16"
            check((options["kv"], options["head"]) == ("fp16", head), label)
    cells = []
    for batch, length in SHAPES:
        totals = {r["engine"]: r for r in summary if (r["batch"], r["length"]) == (batch, length)}
        check(set(totals) == set(engines), (batch, length))
        pairs = []
        for launch in rounds:
            for repeat in range(4):
                key = batch, length, repeat
                hashes = trials["vllm", launch][key]["input_hashes"]
                pair = {"launch": launch, "repeat": repeat, "inputs": hashes}
                for engine in engines:
                    row = trials[engine, launch][key]
                    check(row["input_hashes"] == hashes and len(hashes) == batch, key)
                    check(row["tokens"] == batch * 96 and len(row["token_ids"]) == batch, key)
                    check(all(len(ids) == 96 for ids in row["token_ids"]), key)
                    check(
                        len(row["ttft_ms"]) == batch
                        and all(0 < x <= row["elapsed_ms"] for x in row["ttft_ms"]),
                        key,
                    )
                    check(
                        math.isclose(row["tokens"] * 1000 / row["elapsed_ms"], row["output_tps"]),
                        key,
                    )
                    pair[engine] = fields(row, "output_tps elapsed_ms ttft_ms token_ids")
                pairs.append(pair)
        for engine in engines:
            validate_summary(totals[engine], pairs, engine)
        cell = {"batch": batch, "length": length, "summary": totals, "pairs": pairs}
        if wave:
            cell["vsControl"] = {
                r["engine"]: fields(r, "wins requests first_equal identical")
                for r in document["paired"]
                if r["reference"] == "control" and (r["batch"], r["length"]) == (batch, length)
            }
        cells.append(cell)
    return {
        "engines": engines,
        "setups": setups,
        "cells": cells,
        "label": label,
        "rounds": rounds,
        "source": source,
        "matched": matched,
    }


def quality(size):
    profiles = ["7b-control", "7b-speed"] if size == "7b" else ["small-all"]
    variants = []
    teacher = None
    for profile in profiles:
        source = read(f"confirm-{profile}")
        t = source["teacher"]
        meta = fields(t, "model reference count length windows_sha256 transformers ppl")
        check(t["confirmation"] and (teacher is None or teacher == meta), profile)
        teacher = meta
        for variant in source["variants"]:
            for phase, steps in [("prefill", t["length"]), ("decode", source["decode_steps"])]:
                metric = variant[phase]
                check(metric["n"] == steps * t["count"], profile)
                change = 100 * (metric["ppl"] / metric["teacher_ppl"] - 1)
                check(math.isclose(metric["ppl_pct"], change, abs_tol=1e-8), profile)
            variants.append(fields(variant, "kv head prefill_math kv_bytes_token prefill decode"))
    return {"teacher": teacher, "profiles": variants, "sources": profiles, "torch": source["torch"]}


def lookup():
    data = read("lookahead-7b")
    result = []
    for name in dict.fromkeys(row["category"] for row in data["rows"]):
        group = [r for r in data["rows"] if r["category"] == name]
        check(len({r["prompt_sha256"] for r in group}) == 1, name)
        plain, enabled = [[r for r in group if r["width"] == w] for w in (0, 7)]
        check(len(plain) == len(enabled) == data["repeats"], name)
        other = {r["repeat"]: r for r in plain}
        same = sum(other[r["repeat"]]["output_ids"] == r["output_ids"] for r in enabled)
        result.append(
            {
                "name": name,
                "length": group[0]["prompt_length"],
                "off": median(r["tps"] for r in plain),
                "on": median(r["tps"] for r in enabled),
                "matched": same,
                "n": len(enabled),
                "proposed": sum(r["proposed"] for r in enabled),
                "accepted": sum(r["accepted"] for r in enabled),
            }
        )
    return result


def answers():
    # Reuse the offline scorer without loading NumPy or the inference runtime.
    from bench.answers import aggregate, raw_rows

    folder = ROOT / "evidence" / "answers"
    scores = read("answers/summary")
    for rule in ("strict", "diagnostic"):
        actual = aggregate(folder, relaxed=rule == "diagnostic", bootstrap=False)
        expected = scores[rule]
        check(actual == {k: v for k, v in expected.items() if k != "ci95_pp"}, rule)
        low, high = expected["ci95_pp"]
        check(-2 <= low < actual["speed_minus_control_pp"] < high <= 2, "answer plot bounds")
        check(all(actual[p]["truncated"] == 0 for p in ("control", "speed")), rule)

    def number(value):
        # Canonical decimal strings keep exact equality in JavaScript, including 2.00 == 2.
        if value is None:
            return None
        n = Decimal(value)
        check(n.is_finite(), "nonfinite answer")
        text = format(n, "f")
        if not n:
            return "0"
        return text.rstrip("0").rstrip(".") if "." in text else text

    arms = [raw_rows(folder, p, "test", 1319) for p in ("control", "speed")]
    rows = []
    for control, speed in zip(*arms, strict=True):
        rows.append(
            {
                "id": control["id"],
                "gold": number(control["gold"]),
                "strict": [number(r["answer"]) for r in (control, speed)],
                "diagnostic": [number(r["last_number"]) for r in (control, speed)],
                "identical": control["output_hash"] == speed["output_hash"],
            }
        )
    return {"scores": scores, "rows": rows}


def build():
    sys.path.insert(0, str(ROOT))
    try:
        return assemble()
    finally:
        sys.path.pop(0)


def traffic():
    from bench.traffic_stats import ARMS, SCENARIOS, summarize, validate

    root = ROOT / "evidence" / "traffic"
    report = read("traffic/summary")
    check(summarize(root) == report, "traffic summary")
    _, runs = validate(root)
    result = {}
    for scenario in SCENARIOS:
        summary = {r["engine"]: r for r in report["summary"] if r["scenario"] == scenario}
        rounds = []
        for launch in (1, 2, 3):
            arms = [runs[scenario, arm, launch]["requests"] for arm in ARMS]
            rows = []
            for requests in zip(*arms, strict=True):
                row = fields(requests[0], "due tokens reused")
                check(all(r["reused"] == row["reused"] for r in requests), "traffic prefix hits")
                for arm, request in zip(ARMS, requests, strict=True):
                    stamps = request["stamps"]
                    row[arm] = {
                        "first": stamps[0],
                        "finish": stamps[-1],
                        "gap": max(b - a for a, b in zip(stamps, stamps[1:])),
                    }
                rows.append(row)
            rounds.append(rows)
        result[scenario] = {"summary": summary, "rounds": rounds}
    return result


def prompt_pairs():
    pairs = []
    for index in range(15):
        case = read(f"long-prompt/case-{index:02d}")
        length = [512, 4096, 8192, 16384, 32000][index // 3]
        depth = [0.1, 0.5, 0.9][index % 3]
        check(case["complete"] and (case["length"], case["depth"]) == (length, depth), index)
        cfg = case["config"]
        check(cfg["head"] == "gather" and not cfg["graphs"] and cfg["kv"] == "int8", index)
        result = case["results"]
        check(result["sdpa"]["ids"] == result["tiled"]["ids"], index)
        pair = fields(case, "length depth label")
        for arm in ("sdpa", "tiled"):
            r = result[arm]
            check(r["exact"] and r["output"] == case["label"] and not r["retries"], index)
            check(0 < r["ttft_ms"] <= r["elapsed_ms"], index)
            check(
                r["tiled_calls"] == (28 * math.ceil(length / 512) if arm == "tiled" else 0), index
            )
            pair[arm] = fields(r, "ttft_ms peak_bytes")
        pairs.append(pair)
    return pairs


def assemble():
    report = {}
    for size, label in [("7b", "7b-sliced"), ("small", "small-main")]:
        series = {"original": direct(size, label), "quality": quality(size)}
        checkpoint = series["quality"]["teacher"]["model"]
        check(series["original"]["setups"]["torch"]["model"] == checkpoint, size)
        if (ROOT / "evidence" / "direct" / f"matched-{size}.json").is_file():
            try:
                candidate = direct(size)
            except (IncompleteRun, FileNotFoundError, json.JSONDecodeError) as exc:
                print(f"Skipping incomplete matched {size} evidence ({exc})", file=sys.stderr)
            else:
                check(candidate["setups"]["torch"]["model"] == checkpoint, size)
                series["matched"] = candidate
        report[size] = series
    report["retrieval"] = read("retrieval-7b-v2")
    retrieval = report["retrieval"]["results"]
    check(
        len(retrieval) == 15 and len({(r["length"], r["depth"]) for r in retrieval}) == 15,
        "retrieval grid",
    )
    check(all(r["exact"] == (r["output"] == r["expected"]) for r in retrieval), "retrieval answers")
    report["7b"]["wave"] = direct("7b", wave=True)
    report["audit"] = bounded_audit()
    report["traffic"] = traffic()
    report["promptPairs"] = prompt_pairs()
    report["answers"] = answers()
    report["lookup"] = lookup()
    report["http"] = fields(read("paired-7b-tiled"), "summary rounds per_round tokens gguf")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Verify evidence and compare the HTML without writing"
    )
    args = parser.parse_args()
    data = json.dumps(build(), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    html = (ASSETS / "index.html").read_text(encoding="utf-8-sig")
    for marker, file in [("@STYLE@", "report.css"), ("@SCRIPT@", "report.js")]:
        html = html.replace(marker, (ASSETS / file).read_text(encoding="utf-8-sig").strip())
    html = html.replace("@DATA@", data.replace("<", r"\u003c"))
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_bytes() != html.encode("utf-8"):
            raise SystemExit("Missing or stale explorer. Rebuild with python tools/explorer.py")
        print("Verified paired measurements and benchmark explorer.")
        return
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(html, encoding="utf-8", newline="\n")
    print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
