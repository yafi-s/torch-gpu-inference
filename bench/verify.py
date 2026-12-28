"""Audit published measurements from raw evidence. No CUDA or network."""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from .direct_stats import require, summarize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evidence"


def read(name):
    return json.loads((DATA / name).read_text(encoding="utf8"))


def close(a, b, tolerance=1e-7):
    if not math.isclose(a, b, rel_tol=tolerance, abs_tol=tolerance):
        raise ValueError(f"{a} vs {b}")


def direct():
    count = 0
    for size, key, engines in (
        ("7b", "7b-sliced", ["vllm", "control", "torch"]),
        ("small", "small-main", ["vllm", "torch"]),
    ):
        rows = summarize(DATA / "direct", key, engines)
        cached = read(f"direct/summary-{size}.json")
        require(rows == cached, f"{size} summary changed")
        manifest = set()
        for p in (DATA / "direct").glob(f"direct-{key}-*.json"):
            d = read(p)
            manifest.add((d["source_tokens"], d["model"], d["gpu"], tuple(d["affinity"])))
            require(set(d["affinity"]).isdisjoint({4, 5, 12, 13}), "unexcluded cores")
            require(
                all(
                    0 <= token < 152064
                    for item in d["trials"]
                    for ids in item["token_ids"]
                    for token in ids
                ),
                "invalid output ID",
            )
        require(len(manifest) == 1, "direct groups do not share the same inputs and device")
        count += sum(r["trials"] for r in rows)
    info = read("direct/loader.json")
    for server in info:
        lines = "\n".join(server["evidence"])
        require(
            "FlashAttention version 2" in lines and "Graph capturing finished" in lines,
            "backend missing",
        )
        if "7b" in server["tag"]:
            require("MarlinLinearKernel" in lines, "Marlin missing")
    report = read("direct/repack.json")
    require(
        len(report["tests"]) == 4 and all(x["identical"] for x in report["tests"]), "repack differs"
    )
    for size, engines in [("7b", ["vllm", "control", "torch"]), ("small", ["vllm", "torch"])]:
        manifest = DATA / "direct" / f"matched-{size}.json"
        if not manifest.is_file():
            continue
        spec = read(manifest)
        label = spec["label"]
        baseline = read(f"direct/direct-{size}-{'sliced' if size == '7b' else 'main'}-torch-0.json")
        versions = set()
        keys = set()
        for round_id in range(3, 6):
            for engine in engines:
                trial = read(f"direct/direct-{label}-{engine}-{round_id}.json")
                require(
                    trial["source_tokens"] == baseline["source_tokens"],
                    "tokenizer or dataset drift",
                )
                versions.add(
                    (trial["torch"], trial["cuda"], trial["python"], trial["gpu"], trial["driver"])
                )
                require(set(trial["affinity"]).isdisjoint({4, 5, 12, 13}), "unexcluded cores")
                conf = trial["settings"]
                if engine == "vllm":
                    require(conf["compilation_config"]["mode"] == 3, "uncompiled vLLM")
                else:
                    require(conf["packed"] and conf["packed_prompts"] > 0, "packing disabled")
                keys.add(trial["version"])
        require(len(versions) == 1 and len(keys) == 1, "mismatched software or host")
        rows = summarize(DATA / "direct", label, engines, range(3, 6))
        require(rows == spec["summary"], "matched stack summary changed")
        count += sum(r["trials"] for r in rows)
    return f"{count} timed groups, including controls. Input hashes, counts, times and token agreement verified."


def http():
    pairs = identical = 0
    for p in sorted(DATA.glob("paired-*.json")):
        d = read(p)
        require(d.get("finished"), "interrupted HTTP trial")
        by = collections.defaultdict(list)
        groups = collections.defaultdict(dict)
        for t in d["trials"]:
            if t["warmup"]:
                continue
            require(
                t["valid"]
                and t["prompt"] == t["target_prompt"]
                and t["events"] == t["tokens"] == d["tokens"]
                and t["finish"] == "length",
                "unmatched text stream",
            )
            close(t["end_to_end_tps"], 1000 * t["tokens"] / t["elapsed_ms"])
            close(t["decode_tps"], 1000 * (t["tokens"] - 1) / (t["last_text_ms"] - t["ttft_ms"]))
            if t["timings"]:
                require(t["timings"].get("cache_n") == 0, "warm prompt in cold trial")
            by[t["engine"], t["prompt"]].append(t)
            k = t["round"], t["repeat"], t["prompt"]
            require(t["engine"] not in groups[k], "duplicate HTTP trial")
            groups[k][t["engine"]] = t
        require(len(groups) == d["rounds"] * d["per_round"] * len(d["sizes"]), "missing group")
        for pair in groups.values():
            a, b = pair["llama.cpp"], pair["torch-gpu"]
            require(a["token_ids_sha256"] == b["token_ids_sha256"], "different prompts")
            pairs += 1
            identical += int(a["text_sha256"] == b["text_sha256"])
        for s in d["summary"]:
            rows = by[s["engine"], s["prompt"]]
            for k in ("ttft_ms", "elapsed_ms", "decode_tps", "end_to_end_tps"):
                close(s[k]["median"], median(x[k] for x in rows))
    return f"{pairs} paired streaming trials, {identical} identical text digests. Warmups excluded."


def quality(full=False):
    if full:
        import numpy as np
    pos = 0
    inputs = set()
    from .factors import ARMS

    paths = [*sorted(DATA.glob("confirm-*.json")), DATA / "tiled-quality-7b.json"]
    paths.extend(DATA / "factors" / f"fidelity-{profile}.json" for profile in ARMS)
    for p in paths:
        d = read(p)
        teacher = d["teacher"]
        require(teacher["confirmation"] and len(set(teacher["block_indices"])) == 64, "sample")
        inputs.add(teacher["windows_sha256"])
        for v in d["variants"]:
            if p.name.startswith("fidelity-"):
                profile = p.stem[-3:]
                expected = (
                    "refine" if profile[0] == "1" else "fp16",
                    "int8" if profile[1] == "1" else "fp16",
                    "fp16_64" if profile[2] == "1" else "fp32",
                )
                require(
                    (v["head"], v["kv"], v["prefill_math"]) == expected
                    and v["measure_block"] == 16
                    and v["prompt_attention"] == "sdpa",
                    "wrong factorial fidelity setting",
                )
            if p.name == "tiled-quality-7b.json":
                require(
                    v["prompt_attention"] == "tiled"
                    and v["tiled_attention_calls"] == 64 * 28
                    and v["measure_block"] == 16
                    and v["head"] == "refine"
                    and v["kv"] == "int8",
                    "tiled quality path missing",
                )
            for key, records in (("prefill", "rows"), ("decode", "decode_rows")):
                s = v[key]
                rows = v[records]
                n = sum(r["count"] for r in rows)
                require(n == s["n"] == (16384 if key == "prefill" else 1024), "target count")
                require(len(rows) == 64 and len(set(r["count"] for r in rows)) == 1, "block count")
                for name in ("top1", "ref_top1", "argmax_equal"):
                    close(sum(r[name] for r in rows) / n, s[name])
                ll = [r["nll"] for r in rows]
                ref = [r["reference_nll"] for r in rows]
                close(math.exp(math.fsum(ll) / len(ll)), s["ppl"])
                close(math.exp(math.fsum(ref) / len(ref)), s["teacher_ppl"])
                close(100 * (s["ppl"] / s["teacher_ppl"] - 1), s["ppl_pct"])
                close(math.fsum(r["kl_ref_to_engine"] for r in rows) / len(rows), s["mean_kl_nats"])
                if key == "prefill":
                    close(s["teacher_ppl"], teacher["ppl"], 1e-5)
                    pos += n
                if full:
                    draws = np.random.default_rng(61703).integers(0, 64, (10000, 64))
                    diffs = (np.asarray(ll) - np.asarray(ref))[draws].mean(1)
                    for x, y in zip(
                        np.percentile(100 * np.expm1(diffs), [2.5, 97.5]),
                        s["ppl_pct_block_ci95"],
                        strict=True,
                    ):
                        close(float(x), y)
            require(v["graph_replays"] == 256, "incomplete graph suffix")
            require(v["precision_retries"] == 0, "unexpected strict fallback")
    require(
        len(inputs) == 1 and pos == 15 * 16384,
        "expected identical confirmation sample and 15 runs",
    )
    return "15 scoring runs on the same 16,384 targets, plus 1,024 replayed suffixes per run." + (
        " Bootstrap intervals recomputed." if full else ""
    )


def kernels():
    total = 0
    for p in DATA.glob("upstream-attention-*.json"):
        rows = read(p)["rows"]
        require(len(rows) == 20, "historical kernel sweep")
        for r in rows:
            for k, values in r["raw_us"].items():
                require(len(values) == 10, "historical kernel samples")
                close(r["median_us"][k], median(values))
                total += len(values)
    for p in DATA.glob("attention-rtx3070*.json"):
        rows = read(p)["rows"]
        require(len(rows) == 48, "attention sweep")
        for r in rows:
            for key in ("paged", "sdpa"):
                values = r["raw_us"][key]
                close(median(values), r[key + "_us"])
                total += len(values)
            close(r["sdpa_us"] / r["paged_us"], r["speedup"])
    for name in ["linear-rtx3070.json", "prefill-linear-rtx3070.json"]:
        for trial in read(name)["runs"]:
            for r in trial["rows"]:
                values = r.get("measurements_us", r.get("samples_us"))
                close(median(values), r["median_us"], 0.001)
                total += len(values)
    from .flash_compare_stats import _validate

    for reverse in (False, True):
        suffix = "-reverse" if reverse else ""
        record = read(f"flash-rtx3070{suffix}.json")
        _validate(record, reverse)
        total += sum(len(v) for r in record["rows"] for v in r["raw_us"].values())
    for row in read("selection-rtx3070.json")["rows"]:
        for name, times in row["raw_us"].items():
            close(median(times), row["medians"][name])
            total += len(times)
    return f"{total} individual timing samples checked against reported kernel medians."


def features():
    look = read("lookahead-7b.json")
    paired = collections.defaultdict(dict)
    for r in look["rows"]:
        k = (r["category"], r["repeat"], r["prompt_sha256"])
        require(
            len(r["output_ids"]) == r["tokens"] and 0 <= r["accepted"] <= r["proposed"],
            "draft accounting",
        )
        paired[k][r["width"]] = r
    require(len(paired) == 24, "draft trials")
    for trial in paired.values():
        require(
            (trial[0]["output_ids"] == trial[7]["output_ids"]) == trial[7]["identical"],
            "draft outputs",
        )
    retrieval = read("retrieval-7b-v2.json")
    rrows = retrieval["results"]
    require(
        {(r["length"], r["depth"]) for r in rrows}
        == {(n, d) for n in [512, 4096, 8192, 16384, 32000] for d in [0.1, 0.5, 0.9]},
        "retrieval grid",
    )
    require(all(r["exact"] == (r["output"] == r["expected"]) for r in rrows), "retrieval scores")
    with gzip.open(DATA / "dashboard" / "frames.json.gz", "rt", encoding="utf8") as f:
        frames = json.load(f)
    demo = read("dashboard/run.json")
    require(
        len(frames) == demo["frames"] and frames[-1]["stats"] == demo["final"], "stale dashboard"
    )
    require(
        all(
            sum(fr["pool"][k] for k in ("idle", "busy", "free")) == len(fr["pages"])
            for fr in frames
        ),
        "unbalanced memory map",
    )
    require(not demo["browser_checks"]["page_errors"], "dashboard errors")
    return f"{len(paired)} paired draft runs, {len(rrows)} retrieval runs, {len(frames)} recorded frames."


def queues():
    comparisons = {}
    traces = None
    for mode in ("stable", "fp16_64"):
        d = read(f"queue-{mode}.json")
        require(
            d["finish"] and d["prefill_math"] == mode and d["pack"], "incomplete controller trace"
        )
        if traces is not None:
            require(d["traces"] == traces, "input traces changed")
        traces = d["traces"]
        outputs = collections.defaultdict(dict)
        require(len(d["results"]) == 72, "controller grid")
        for group in d["results"]:
            rows = group["rows"]
            require(len(rows) == 16 and group["peak_busy_pages"] <= group["pages"], "page limit")
            require(group["peak_logical_pages"] >= group["peak_busy_pages"], "page accounting")
            require(sum(group["admissions"].values()) == len(rows), "missing admission")
            require(group["reused"] == sum(x["reused"] for x in rows), "reuse accounting")
            close(group["output_tps"], sum(r["output"] for r in rows) / group["seconds"])
            close(group["ttft_p50"], median(r["ttft_ms"] for r in rows))
            close(group["ttft_worst"], max(r["ttft_ms"] for r in rows))
            for i, r in enumerate(rows):
                require(0 <= r["reused"] < r["prompt"] and r["reused"] % 16 == 0, "unaligned reuse")
                key = (group["seed"], group["scenario"], group["warm"], i)
                outputs[key][group["policy"]] = r["sha256"]
        require(
            len(outputs) == 288 and all(len(t) == 4 for t in outputs.values()), "missing policies"
        )
        comparisons[mode] = sum(len(set(o.values())) == 1 for o in outputs.values())
    require(comparisons["stable"] == 288, "stable profile changed outputs")
    archive = read("tier-7b.json")
    require(len(archive["results"]) == 27, "archive grid")
    replay = collections.defaultdict(dict)
    for g in archive["results"]:
        require(len(g["requests"]) == 16, "incomplete host replay")
        if g["archive"]:
            require(
                g["archive"]["recall_tokens"] == sum(r["restored"] for r in g["requests"]),
                "restored count mismatch",
            )
        for r in g["requests"]:
            replay[g["scenario"], g["round"], r["index"]][g["mode"]] = tuple(r["output"])
    require(len(replay) == 144 and all(len(v) == 3 for v in replay.values()), "missing tier")
    same = sum(len(set(v.values())) == 1 for v in replay.values())
    return (
        f"Four-policy agreement {comparisons['stable']}/288 stable, "
        f"{comparisons['fp16_64']}/288 fast. Host-tier agreement {same}/144."
    )


def mixed(bootstrap=False):
    if bootstrap:
        import numpy as np
    for model in ("small", "7b"):
        source = read(f"layer-scores-{model}.json")
        d = read(f"layer-eval-{model}.json")
        rank = d["rank"]
        profile = json.loads(
            (
                ROOT / "torch_gpu" / "profiles" / f"qwen2-{rank['layers']}-{rank['hidden']}.json"
            ).read_text()
        )
        require(profile == rank and source["window_count"] == 8, "bad layer calibration")
        layers = rank["layers"]
        means = [math.fsum(values) / len(values) for values in source["per_layer"]]
        require(
            sorted(range(layers), key=means.__getitem__) == rank["order"], "layer ranking changed"
        )
        for expected, stored in zip(means, rank["kl"], strict=True):
            close(expected, stored)
        old = read("confirm-small-all.json" if model == "small" else "confirm-7b-speed.json")
        test = d["teacher"]
        require(test["seed"] == 846317 and len(set(test["block_indices"])) == 64, "test selection")
        require(
            set(old["teacher"]["block_indices"]).isdisjoint(test["block_indices"]), "reused data"
        )
        variants = {item["plan"]: item for item in d["variants"]}
        require(len(variants) == 9, "allocation sweep missing")
        for key, item in variants.items():
            require(
                len(item["formats"]) == layers and set(item["formats"]) <= {"int8", "int4"},
                "invalid allocation",
            )
            payload = sum(
                2 * rank["kv_heads"] * (rank["head_dim"] * int(t[3:]) // 8 + 4)
                for t in item["formats"]
            )
            require(payload == item["kv_bytes_token"], "actual cache payload mismatch")
            if key.startswith("ranked"):
                k = int(key[6:]) * layers // 100
                require(
                    {i for i, v in enumerate(item["formats"]) if v == "int4"}
                    == set(rank["order"][:k]),
                    "wrong layers",
                )
            for section, name in (("prefill", "rows"), ("decode", "decode_rows")):
                rows = item[name]
                scored = item[section]
                require(
                    len(rows) == 64 and sum(r["count"] for r in rows) == scored["n"],
                    "target counts",
                )
                close(math.exp(math.fsum(r["nll"] for r in rows) / 64), scored["ppl"])
                close(sum(r["argmax_equal"] for r in rows) / scored["n"], scored["argmax_equal"])
                close(math.fsum(r["kl_ref_to_engine"] for r in rows) / 64, scored["mean_kl_nats"])
        for key, cmp in d["ranked50_minus_fixed"].items():
            left, right = variants["ranked50"], variants[key]
            require(left["kv_bytes_token"] == right["kv_bytes_token"], "different memory budget")
            diffs = [a["nll"] - b["nll"] for a, b in zip(left["rows"], right["rows"], strict=True)]
            close(math.expm1(math.fsum(diffs) / 64) * 100, cmp["ppl_delta_pct"])
            require(sum(e < 0 for e in diffs) == cmp["blocks_improved"], "wrong number of wins")
            if bootstrap:
                draws = np.random.default_rng(61703).integers(0, 64, (10000, 64))
                pct = 100 * np.expm1(np.asarray(diffs)[draws].mean(1))
                for x, y in zip(np.percentile(pct, [2.5, 97.5]), cmp["ci95_pct"], strict=True):
                    close(float(x), y)
    return (
        "Both layer orders, 18 allocations, payloads, agreement, losses and paired deltas verified."
    )


def stress():
    count = cancelled = 0
    for key in ("7b", "small"):
        t = read(f"stress-{key}.json")
        end = t["end"]
        stats = end["stats"]
        require(stats["completed"] == 20 + 8 * len(t["rounds"]), "lost completion")
        require(stats["failed"] == 0 and stats["cancelled"] == 2, "unexpected terminal counts")
        require(
            end["pool"]["free"] == end["pool"]["pages"] and not end["archive"]["cached_pages"],
            "page ownership left over",
        )
        require(
            t["stream_equivalence"][0]["digest"] == t["stream_equivalence"][1]["digest"],
            "SSE differed from synchronous output",
        )
        count += stats["completed"]
        cancelled += stats["cancelled"]
    return (
        f"{count} successful requests and {cancelled} cancellations, no busy pages after shutdown."
    )


def answers(bootstrap=False):
    from .answers import aggregate

    folder = DATA / "answers"
    saved = read("answers/summary.json")
    require(len(list(folder.glob("test-*.json"))) == 84, "missing or extra answer blocks")
    for key in ("strict", "diagnostic"):
        actual = aggregate(folder, relaxed=key == "diagnostic", bootstrap=bootstrap)
        expected = saved[key]
        if not bootstrap:
            expected.pop("ci95_pp")
        require(actual == expected, f"changed {key} answer summary")
    strict = saved["strict"]
    return (
        f"1,319 matched questions. Control {strict['control']['correct']}, "
        f"speed {strict['speed']['correct']} strict correct. "
        f"{strict['joint']['continuation_equal']} matching continuations."
    )


def staging():
    records = {}
    for key, layers, resident, repeat in (
        ("resident-7b", 28, 28, 2),
        ("staged-7b", 28, 23, 2),
        ("staging-14b", 48, 24, 3),
    ):
        d = read(key + ".json")
        records[key] = d
        require(d["complete"] and (d["layers"], d["resident"]) == (layers, resident), "residency")
        require(
            d["retries"] == 0 and d["head"] == "gather" and d["kv"] == "int8", "staged settings"
        )
        first, second = d["repeated_logits"]
        require(first == second and len(first) == 7, "changed logits after reuse")
        require(len(d["checks"]) == 4 and len(d["trials"]) == repeat * 2, "missing trials")
        stream = d["stream_end"]
        traffic = 0
        if layers > resident:
            require(
                stream["file_layers"] == layers - resident
                and stream["file_bytes"] == stream["file_layers"] * stream["page_bytes"],
                "staging layout",
            )
            require(
                stream["pinned_staging_bytes"]
                == stream["device_staging_bytes"]
                == stream["page_bytes"] * 2,
                "wrong slot sizes",
            )
            require(
                stream["h2d_projection_bytes"] == stream["forward_calls"] * stream["file_bytes"],
                "inconsistent traffic",
            )
            traffic = 16 * stream["file_bytes"]
        else:
            require(stream is None, "unexpected staging")
        seen = set()
        for trial in d["trials"]:
            n = trial["batch"]
            seen.add((n, trial["index"]))
            require(trial["projection_upload_bytes"] == traffic, "timed staging bytes")
            require(
                len(trial["ids"]) == len(trial["ttft_ms"]) == len(trial["prompt_sha256"]) == n,
                "wrong staged trial size",
            )
            require(
                trial["prompt"] == 128
                and all(len(x) == trial["output"] == 16 for x in trial["ids"]),
                "wrong trial length",
            )
            close(16 * n / trial["seconds"], trial["total_tps"])
        require(
            seen == {(n, t) for n in (1, 4) for t in range(repeat)}, "missing staged measurement"
        )
    base, staged, big = records.values()
    for k in ("version", "model", "head", "kv", "prefill", "repeated_logits", "checks"):
        require(base[k] == staged[k], "staged or resident results differ")
    for before, after in zip(base["trials"], staged["trials"], strict=True):
        for key in ("batch", "index", "ids", "prompt_sha256"):
            require(before[key] == after[key], "staging changed the result")
    q = big["quality"]
    for key, name, n in (("prefill", "rows", 1024), ("decode", "decode_rows", 64)):
        rows = q[name]
        require(sum(r["count"] for r in rows) == q[key]["n"] == n, "14B target count")
        close(sum(r["argmax_equal"] for r in rows) / n, q[key]["argmax_equal"])
        for field, stat in (("ppl", "nll"), ("teacher_ppl", "reference_nll")):
            close(math.exp(math.fsum(r[stat] * r["count"] for r in rows) / n), q[key][field])
        close((q[key]["ppl"] / q[key]["teacher_ppl"] - 1) * 100, q[key]["ppl_pct"])
    close(big["teacher"]["ppl"], q["prefill"]["teacher_ppl"], 1e-5)
    return "Identical staged and resident 7B output hashes, 14B traffic and 1,024 next-token scores verified."


def bounded(bootstrap=False, file="bounded-7b.json"):
    d = read(file)
    collection = d["collection"]
    n, vocab = 16384, 152064
    require(
        d["n"] == n and d["vocab"] == vocab and d["rows_evaluated"] == n * vocab,
        "missing vocabulary positions",
    )
    ids = collection["indices"]
    require(
        collection["shape"] == [64, 256, 3584]
        and collection["math"] == "fp32"
        and collection["kv"] == "fp16"
        and collection["seed"] == 184679
        and len(ids) == len(set(ids)) == 64,
        "bounded head sample",
    )
    for name in ("confirm-7b-control.json", "layer-eval-7b.json"):
        prev = read(name)["teacher"]
        require(
            set(ids).isdisjoint(prev["block_indices"])
            and collection["corpus_sha256"] == prev["corpus_sha256"],
            "overlapping test windows",
        )
    for i in read("staging-14b.json")["teacher"]["block_indices"]:
        require(set(ids).isdisjoint((i * 129 // 257, (i * 129 + 128) // 257)), "overlap with 14B")
    if bootstrap:
        import numpy as np

        total = collection["token_count"]
        candidates = np.arange(total // 257)
        for seed, count in [(27401, 32), (630409, 64), (846317, 64)]:
            old = np.random.default_rng(seed).choice(candidates, count, replace=False)
            candidates = np.setdiff1d(candidates, old)
        for i in np.random.default_rng(27401).choice(total // 129, 8, replace=False):
            candidates = np.setdiff1d(candidates, [i * 129 // 257, (i * 129 + 128) // 257])
        expected = np.random.default_rng(184679).choice(candidates, 64, replace=False).tolist()
        require(ids == expected, "bounded sample selection")
    require(len(d["blocks"]) == 64, "missing bounded head blocks")
    counts = []
    for i, block in enumerate(d["blocks"]):
        require(i == block["block"] and len(block["candidate_counts"]) == 256, "wrong block")
        counts += block["candidate_counts"]
        top = block["top_ids"]
        for v in top.values():
            require(len(v) == 256 and all(0 <= idx < vocab for idx in v), "output id")
        for name, key in [
            ("pytorch", "dense_id_changes"),
            ("bounded", "changed_id"),
            ("int8", "unrefined_id_changes"),
        ]:
            changes = sum(a != b for a, b in zip(top["fixed_order"], top[name], strict=True))
            require(block[key] == changes, "wrong decision count")
    require(all(0 < c <= vocab for c in counts), "invalid candidate count")
    for key, v in d["checks"].items():
        require(v == sum(b[key] for b in d["blocks"]), "unbalanced head checks")
        if key not in ("dense_id_changes", "unrefined_id_changes"):
            require(v == 0, "bounded projection failed")
    sel = d["selected"]
    require(
        sel["rows"] == sum(counts)
        and sel["max"] == max(counts)
        and sel["median"] == median(counts),
        "selection summary mismatch",
    )
    close(sel["mean"], sum(counts) / n)
    close(sel["fraction"], sum(counts) / (n * vocab))
    sorted_counts = sorted(counts)
    for p in (95, 99):
        i, frac = divmod((len(counts) - 1) * p / 100, 1)
        close(sel[f"p{p}"], sorted_counts[int(i)] * (1 - frac) + sorted_counts[int(i) + 1] * frac)
    require(
        d["dense_gpu_bytes"] == d["pinned_host_bytes"] == vocab * 3584 * 2, "missing original rows"
    )
    require(
        d["bounded_gpu_bytes"] == vocab * (3584 + 28 * 2 + 4) + 8 * math.ceil(vocab * 3584 / 2**23),
        "bounded payload mismatch",
    )
    for width, block in zip([1, 2, 4, 8], d["timing"], strict=True):
        trials = block["raw"]
        require(
            block["batch"] == width and len({r["start"] for r in trials}) == len(trials) == 64,
            "timing sample",
        )
        for j, row in enumerate(trials):
            require(
                0 <= row["start"] <= n - width
                and row["first"] == ("bounded" if j % 2 else "dense"),
                "head timing order",
            )
        for method in ("bounded", "dense"):
            require(all(0 < r["us"][method] < math.inf for r in trials), "nonpositive time")
            close(median(r["us"][method] for r in trials), block["medians"][method])
        rates = [r["us"]["dense"] / r["us"]["bounded"] for r in trials]
        close(median(rates), block["paired_ratio"])
        require(sum(v > 1 for v in rates) == block["faster"], "wrong number of faster calls")
    return (
        f"{n:,} exhaustive greedy decisions, {n * vocab:,} recorded bounds, "
        f"{sum(counts):,} full-weight rows selected. 256 paired timings."
    )


def sweep():
    from .sweep import ARMS, ROUNDS, study

    trials = study(DATA / "direct")
    saved = read("direct/wave-summary.json")
    require(saved == trials, "four-way report changed")
    manifest = read("direct/wave-launches.json")
    calls = manifest["processes"]
    require(len(calls) == 16, "missing comparative launch")
    for pos, entry in enumerate(calls):
        r = ROUNDS[pos // 4]
        arm = ARMS[(pos // 4 + pos % 4) % 4]
        require(
            (entry["round"], entry["engine"], entry["position"]) == (r, arm, pos % 4),
            "incomplete rotation",
        )
        if arm == "vllm":
            log = "\n".join(entry["loading"])
            for marker in (
                "Graph capturing finished",
                "Starting torch.compile",
                "MarlinLinearKernel",
                "Using FlashAttention version 2",
                "2,880 tokens",
            ):
                require(marker in log, "missing vLLM configuration evidence")
    for entry in manifest["interruptions"]:
        partial = read("direct/" + entry["record"])
        require(
            not partial.get("finished")
            and partial["engine"] == entry["engine"]
            and sum(t["repeat"] >= 0 for t in partial["trials"]) == entry["timed_groups"],
            "interrupted launch accounting",
        )
    k = sum(row["trials"] for row in trials["summary"])
    require(k == 320, "unexpected launch count")
    data = [r for r in trials["paired"] if r["reference"] == "control" and r["engine"] == "bounded"]
    same = sum(r["identical"] for r in data)
    return f"{k} additional timed groups. Bounded vs control full-output agreement {same}/240."


def prompt_kernels():
    count = 0
    samples = 0
    for group in ("7b", "tails"):
        d = read(f"prompt-attention-{group}.json")
        cfg = d["config"]
        for name, sha in cfg["sha256"].items():
            require(
                name in ("kernels/prompt_attention.cu", "prompt_attention.py"),
                "unrecognized operator path",
            )
            path = ROOT / "torch_gpu" / name
            require(hashlib.sha256(path.read_bytes()).hexdigest() == sha, "operator source differs")
        require(len(cfg["sha256"]) == 2, "missing operator source")
        cases = {(r["n"], r["length"]) for r in d["cases"]}
        require(
            cases == {(n, seq) for n in cfg["batch"] for seq in cfg["length"]},
            "incomplete case grid",
        )
        require(len(cases) == len(d["cases"]) == (18 if group == "7b" else 28), "case count")
        for i, row in enumerate(d["cases"]):
            require(
                row["timing_order"] == (["sdpa", "tiled"] if not i % 2 else ["tiled", "sdpa"]),
                "timing order",
            )
            for name in ("sdpa", "tiled"):
                r = row[name]
                require(
                    len(r["samples_us"]) == cfg["repeats"]
                    and all(0 < v < math.inf for v in r["samples_us"]),
                    "invalid operator sample",
                )
                close(median(r["samples_us"]), r["median_us"])
                require(
                    0 <= r["sample_max_fraction_of_tolerance"] <= 1, "FP32 reference comparison"
                )
                require(
                    r["peak_allocated_delta_bytes_including_output"] >= row["output_bytes"],
                    "missing output",
                )
                samples += len(r["samples_us"])
            count += 1
            close(row["sdpa"]["median_us"] / row["tiled"]["median_us"], row["speedup"])
    return (
        f"{count} operator shapes, {samples} timing samples, FP32 error bounds and source hashes."
    )


def prompt_pairs():
    finished = equal = 0
    configs = []
    for i in range(15):
        r = read(f"long-prompt/case-{i:02d}.json")
        c = r["config"]
        configs.append(c)
        length = [512, 4096, 8192, 16384, 32000][i // 3]
        require(
            r["complete"] and (r["length"], r["depth"]) == (length, [0.1, 0.5, 0.9][i % 3]),
            "paired grid",
        )
        require(
            (c["kv"], c["head"], c["math"], c["pages"], c["chunk"], c["context"])
            == ("int8", "gather", "fp16_64", 2001, 512, 32016),
            "long-prompt configuration",
        )
        require(not c["graphs"] and not c["sharing"] and not c["lookahead"], "unmatched shortcuts")
        require(r["order"] == (["sdpa", "tiled"] if not i % 2 else ["tiled", "sdpa"]), "pair order")
        arms = r["results"]
        for arm in ["sdpa", "tiled"]:
            t = arms[arm]
            require(
                t["method"] == arm
                and t["finish"] in ("stop", "length")
                and 1 <= len(t["ids"]) <= 16
                and 0 < t["ttft_ms"] <= t["elapsed_ms"],
                "invalid answer",
            )
            require(
                t["base_bytes"] <= t["peak_bytes"] <= t["reserved_bytes"], "allocation counters"
            )
            require(
                t["tiled_calls"] == (math.ceil(length / 512) * 28 if arm == "tiled" else 0)
                and not t["retries"],
                "unexpected attention path",
            )
            require((t["output"] == r["label"]) == t["exact"], "incorrect answer label")
            finished += int(t["exact"])
        equal += int(arms["sdpa"]["ids"] == arms["tiled"]["ids"])
    require(all(c == configs[0] for c in configs), "long prompt configuration drift")
    return f"{finished}/30 exact labels, {equal}/15 pairs of identical IDs across prompt kernels."


def reservations():
    from .reservation_stats import compute

    actual = compute(DATA / "reservations")
    require(actual == read("reservations/summary.json"), "different reservation study summary")
    counts = []
    for setting in ("stable", "fp16_64"):
        items = [v for v in actual["rows"] if v["arithmetic"] == setting]
        matched = sum(v["identical"] for v in items)
        n = sum(v["requests"] for v in items)
        require(n == 168, "incomplete reservations")
        counts.append(f"{matched}/{n} {setting}")
    return "24 paired bursts. Identical continuations " + ", ".join(counts) + "."


def head_repeat(bootstrap):
    bounded(bootstrap, "bounded-repeat-7b.json")
    a, b = read("bounded-7b.json"), read("bounded-repeat-7b.json")
    for k in ["indices", "hidden_sha256", "input_sha256"]:
        require(a["collection"][k] == b["collection"][k], "confirmation vectors changed")
    for old, new in zip(a["blocks"], b["blocks"], strict=True):
        require(
            old["top_ids"] == new["top_ids"] and old["candidate_counts"] == new["candidate_counts"],
            "confirmation head behavior changed",
        )
    require(b["checks"]["selected_score_errors"] == 0, "retry errors")
    return (
        "Repeated all vectors, winning IDs and candidate counts. Every selected FP16 score agrees."
    )


def demand():
    from .demand_stats import summarize

    actual = summarize(DATA / "demand")
    require(actual == read("demand/summary.json"), "different adaptive summary")
    return (
        f"432 requests with three reservation modes. {actual['matched']}/144 "
        "identical responses across all three. Admission forecasts reconstructed."
    )


def desktop():
    demo = read("dashboard/prefix-demo.json")
    a, b, c = demo["requests"]
    require(
        a["tenant"] == b["tenant"] != c["tenant"]
        and a["reused"] == c["reused"] == 0
        and b["reused"] == 672
        and all(row["answer"] == row["expected"] for row in (a, b, c)),
        "prefix demonstration",
    )
    installed = read("dashboard/launcher-expanded.json")
    require(
        installed["run"]["completed"] == 49 and installed["run"]["generated"] == 4501,
        "unexpected launcher workload",
    )
    require(
        not installed["external"]
        and not installed["errors"]
        and not any(installed["run"][k] for k in ("active", "failed", "rejected", "queued")),
        "launcher errors",
    )
    require(
        installed["runtime"]["tiled_attention_calls"] > 0
        and installed["reservation"]["growth_pages"] > 0
        and installed["host"]["recall_tokens"] == installed["run"]["restored"] > 0,
        "live controls inactive",
    )
    browser = read("dashboard/offline.json")
    require(
        browser["views"] == 7
        and browser["matched_long_prompts"] == 15
        and browser["traffic_traces"] == 27
        and not browser["errors"]
        and not browser["remote_requests"]
        and browser["replay_advanced"]
        and len(browser["widths"]) == 5,
        "offline controls",
    )
    require(
        sorted(r["rows"] for r in browser["exports"]) == [180, 180, 360, 360, 720],
        "CSV export sizes",
    )
    plain = read("doctor.json")
    built = read("doctor-build.json")
    hit = read("doctor-cache.json")
    cache = built.pop("kernel_cache")
    reused = hit.pop("kernel_cache")
    require(
        plain == built == hit and cache["compiled"] == cache["stored"] == reused["hit"] == 9,
        "GPU cache execution differs",
    )
    return "49 live requests, seven offline views, five CSV exports and nine cached CUDA modules."


def traffic():
    from .traffic import ARMS
    from .traffic_stats import summarize

    actual = summarize(DATA / "traffic")
    require(actual == read("traffic/summary.json"), "traffic timeline summary drift")
    manifest = read("traffic/launch.json")
    require(len(manifest) == 9, "launch count")
    for i, launch in enumerate(manifest):
        expected = ARMS[(i // 3 + i % 3) % 3]
        require(
            (launch["run"], launch["engine"], launch["position"]) == (i // 3 + 1, expected, i % 3),
            "engine order",
        )
        if expected == "vllm":
            log = "\n".join(launch["log"])
            require(
                log.count("Successfully reset prefix cache") == 4
                and all(
                    t in log
                    for t in (
                        "MarlinLinearKernel",
                        "2,576 tokens",
                        "Starting torch.compile",
                        "Graph capturing finished",
                        "Using FlashAttention version 2",
                    )
                ),
                "port settings and resets",
            )
    total = sum(r["requests"] for r in actual["summary"])
    require(total == 504, "incomplete timeline")
    return "504 completions. Rotating order, prefix hits, scheduled arrivals and ID timestamps verified."


def layouts():
    from types import SimpleNamespace

    from torch_gpu.capacity import MIB, cache_bytes, payload

    for name in (
        "gather-7b-confirm",
        "window-7b-confirm",
        "window-14b-32",
        "window-14b-36",
        "window-14b-40",
    ):
        data = read(name + ".json")
        small = "7b" in name
        original = read("resident-7b.json" if small else "staging-14b.json")
        require(data["complete"] and data["same_logits"] and data["retries"] == 0, "placement run")
        for field in ("checks", "repeated_logits", "kv", "model", "prefill"):
            require(data[field] == original[field], f"{field} differs after placement")
        shape = (28, 3584, 18944, 4) if small else (48, 5120, 13824, 8)
        cfg = SimpleNamespace(
            layers=shape[0],
            hidden=shape[1],
            intermediate=shape[2],
            kv_heads=shape[3],
            head_dim=128,
            vocab=152064,
            awq=True,
            tied=False,
            max_context=32768,
        )
        projected = payload(
            cfg,
            context=512,
            kv_bytes=cache_bytes(cfg, data["pages"], 16, data["kv"]),
            head=data["head"],
            resident=data["resident"],
            compact=data["compact_metadata"],
        )
        require(
            data["weights_mib"] * MIB == projected.weights
            and data["cache_mib"] * MIB == projected.kv,
            "placement accounting",
        )
        windows = data["head_end"]
        if windows:
            require(
                windows["calls"] * windows["file_bytes"] == windows["uploaded"]
                and windows["device_bytes"] == windows["pinned_bytes"],
                "window accounting",
            )
        for trial, base in zip(data["trials"], original["trials"], strict=True):
            for field in ("batch", "index", "ids", "prompt_sha256"):
                require(trial[field] == base[field], "prompt or output differs")
            close(trial["batch"] * 16 / trial["seconds"], trial["total_tps"])
            require(
                trial["vocabulary_upload_bytes"] + trial["projection_upload_bytes"]
                == 16 * projected.per_pass_upload,
                "incorrect window traffic",
            )
        if "quality" in data:
            for field in ("rows", "decode_rows", "prefill", "decode"):
                require(
                    data["quality"][field] == original["quality"][field],
                    "staging changed teacher-forced scores",
                )
    return "Five placements reproduce control tokens, logit digests, predicted payloads and transfer counts."


def release():
    from .direct_stats import groups

    records = DATA / "direct"
    arms = ("torch", "bounded")
    observed = groups(records, "7b-release", arms, [6])
    baseline = groups(records, "7b-wave", arms, [6])
    messages = []
    for arm in arms:
        old = read(f"direct/direct-7b-wave-{arm}-6.json")
        new = read(f"direct/direct-7b-release-{arm}-6.json")
        for field in (
            "model",
            "source_tokens",
            "gpu",
            "driver",
            "torch",
            "cuda",
            "python",
            "affinity",
        ):
            require(old[field] == new[field], "release hardware or data changed")
        for config in (old["settings"], new["settings"]):
            config.pop("packed_prompts")
        require(old["settings"] == new["settings"], "release settings differ")
        pairs = []
        rates = []
        for k, t in observed.items():
            if k[0] != arm:
                continue
            ref = baseline[k]
            require(t["input_hashes"] == ref["input_hashes"], "different replay inputs")
            pairs.extend(zip(t["token_ids"], ref["token_ids"], strict=True))
            rates.append(t["output_tps"] / ref["output_tps"])
        require(len(pairs) == 60 and len(rates) == 20, "replay count")
        same = sum(x == y for x, y in pairs)
        first = sum(x[0] == y[0] for x, y in pairs)
        require((first, same) == (60, 59 if arm == "torch" else 60), "release agreement drift")
        messages.append(f"{arm} {same}/60 exact, median throughput ratio {median(rates):.3f}")
    checks = read("fitted.json")
    for entry in checks["results"]:
        require(
            entry["launch"]["fitted"]
            and entry["answer"] == "Paris"
            and entry["stats"]["completed"] == 1
            and not entry["stats"]["failed"],
            "auto-placement smoke test",
        )
    return " vs historic round 6, ".join(messages) + " vs historic round 6."


def factors():
    from .factors import analyze

    actual = analyze(DATA / "factors")
    require(actual == read("factors/summary.json"), "factor sweep changed")
    require(
        all(r["pairs"] == 80 and r["requests"] == 240 for r in actual["effects"].values()),
        "missing matched switch pairs",
    )
    return "Eight settings, 160 timed groups and 240 matched group contrasts."


def audited_inputs():
    report = read("input-audit.json")
    require(len(report["models"]) == 3 and len(report["datasets"]) == 4, "missing input records")
    files = [f for item in report["models"].values() for f in item["files"].values()]
    require(
        len(files) == 6 and all(len(f["sha256"]) == 64 and f["bytes"] > 0 for f in files),
        "missing checkpoint file checks",
    )
    c = report["checked"]
    raw = sorted((DATA / "direct").glob("direct-*.json")) + sorted(
        (DATA / "factors").glob("direct-*.json")
    )
    groups = prompts = 0
    for file in raw:
        d = read(file)
        groups += len(d["trials"])
        prompts += sum(t["batch"] for t in d["trials"])
    require(
        c["direct_files"] == len(raw)
        and c["direct_groups_including_warmups"] == groups
        and c["direct_requests_including_warmups"] == prompts,
        "input audit no longer covers all trials",
    )
    require(
        c["traffic_requests"] == 504
        and c["demand_requests"] == 432
        and c["paired_gsm8k_references"] == 1319,
        "missing public inputs",
    )
    return f"Audit record covers {prompts:,} direct prompts including warmups and six checkpoint shards."


def streamed_scheduler():
    from .direct_stats import require

    answers = {}
    medians = {}
    for version in ("0.1.0", "0.1.1"):
        record = read(f"streamed-{version}.json")
        require(
            record["model"] == "Qwen2.5-14B-Instruct-AWQ" and record["resident"] == 33,
            "different streamed checkpoint",
        )
        require(
            record["stats"]["completed"] == 33
            and not record["stats"]["failed"]
            and not record["stats"]["reused"]
            and not record["pool"]["busy"],
            "queue outcome",
        )
        durations = []
        for j, t in enumerate(record["trials"]):
            require(
                t["mode"] == ("adaptive", "fifo", "fifo", "adaptive")[j] and t["pair"] == j // 2,
                "scheduler order",
            )
            require(len(t["rows"]) == 8, "burst count")
            stamps = [q["stamps_ms"] for q in t["rows"]]
            for q, s in zip(t["rows"], stamps, strict=True):
                require(
                    len(s) == q["usage"]["completion_tokens"] == 24
                    and q["usage"]["prompt_tokens"] == 128
                    and s == sorted(s)
                    and s[0] > 0
                    and s[-1] <= 1000 * t["seconds"],
                    "invalid stream times",
                )
            close(median(s[0] for s in stamps), t["first_ms"])
            close(max(s[0] for s in stamps), t["last_first_ms"])
            if t["mode"] == "adaptive":
                durations.append(t["seconds"])
                answers[version, j] = [q["text_digest"] for q in t["rows"]]
        require(len(durations) == 2, "incomplete run")
        medians[version] = median(durations)
    same = sum(
        x == y
        for j in (0, 3)
        for x, y in zip(answers["0.1.0", j], answers["0.1.1", j], strict=True)
    )
    return (
        f"14B adaptive bursts {medians['0.1.0']:.2f} to {medians['0.1.1']:.2f} seconds. "
        f"{same}/16 same response digests."
    )


def artifact_hashes():
    entries = {}
    for p in sorted(DATA.rglob("*")):
        if p.is_file() and p.name != "SHA256.json":
            with p.open("rb") as f:
                entries[p.relative_to(ROOT).as_posix()] = hashlib.file_digest(
                    f, "sha256"
                ).hexdigest()
    return entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--bootstrap", action="store_true", help="also recompute intervals, requires NumPy"
    )
    p.add_argument("--seal", action="store_true", help="write manifest after validating evidence")
    a = p.parse_args()
    for label, fn in [
        ("Direct", direct),
        ("HTTP", http),
        ("Quality", lambda: quality(a.bootstrap)),
        ("Kernels", kernels),
        ("Features", features),
        ("Scheduling", queues),
        ("Layer budgets", lambda: mixed(a.bootstrap)),
        ("Loopback", stress),
        ("Task answers", lambda: answers(a.bootstrap)),
        ("Layer streaming", staging),
        ("Greedy projection", lambda: bounded(a.bootstrap)),
        ("Repeat audit", lambda: head_repeat(a.bootstrap)),
        ("Four-arm comparison", sweep),
        ("Prompt kernels", prompt_kernels),
        ("Long prompt pairs", prompt_pairs),
        ("Reservations", reservations),
        ("Demand estimation", demand),
        ("Desktop", desktop),
        ("Serving timelines", traffic),
        ("Weight placement", layouts),
        ("Release replay", release),
        ("Switches", factors),
        ("Input provenance", audited_inputs),
        ("Streamed scheduling", streamed_scheduler),
    ]:
        print(label, fn())
    manifest = DATA / "SHA256.json"
    if a.seal:
        manifest.write_text(json.dumps(artifact_hashes(), indent=2) + "\n", encoding="utf8")
    if manifest.exists():
        hashes = artifact_hashes()
        saved = read("SHA256.json")
        require(hashes == saved, "evidence manifest mismatch")
        print(f"{len(saved)} evidence files match their SHA-256 digests.")
    print("Stored evidence verified. This check does not rerun model inference.")


if __name__ == "__main__":
    main()
