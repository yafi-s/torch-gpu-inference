"""Measure conservative greedy projection on fresh Qwen hidden vectors.

See docs/BOUNDED_HEAD.md. Only the statistics file is intended for distribution.
The per-window normalized activations remain on the experimenter's device.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from torch_gpu.bounded import BoundedHead, exhaustive
from torch_gpu.model import Model, ReadOnlyRows, Weights
from torch_gpu.runner import Runner

CORPUS_SHA = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
SEED = 184679


def version():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def checksum(t):
    return hashlib.sha256(t.tobytes()).hexdigest()


def sample_indices(ntokens):
    total = ntokens // 257
    available = np.arange(total)
    excluded = []
    for size, seed in [(32, 27401), (64, 630409), (64, 846317)]:
        ids = np.random.default_rng(seed).choice(available, size, replace=False)
        excluded.extend(ids.tolist())
        available = np.setdiff1d(available, ids)
    big = np.random.default_rng(27401).choice(ntokens // 129, 8, replace=False)
    for i in big:
        available = np.setdiff1d(available, [i * 129 // 257, (i * 129 + 128) // 257])
    selected = np.random.default_rng(SEED).choice(available, 64, replace=False)
    require(len(set(selected)) == 64 and not set(selected).intersection(excluded), "bad sample")
    return selected


def collect(a):
    import pyarrow.parquet as pq

    with a.corpus.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == CORPUS_SHA, "unexpected corpus")
    a.hidden.mkdir(parents=True, exist_ok=False)
    lines = pq.read_table(a.corpus, columns=["text"], use_threads=False)["text"].to_pylist()
    m = Model(a.model, 256, "fp16", prefill_math="fp32")
    # Return the hidden vectors after the true final learned norm. Never
    # project here. This also releases storage for the dense GPU matrix.
    m.head = lambda x: x
    torch.cuda.empty_cache()
    try:
        tokens = m.codec.encode("\n\n".join(lines))
        indices = sample_indices(len(tokens))
        ids = np.array([tokens[i * 257 : i * 257 + 257] for i in indices], dtype=np.int64)
        runner = Runner(m, 16, 16, "fp16", max_batch=1, graphs=False)
        hidden = np.empty((64, 256, m.cfg.hidden), dtype=np.float16)
        for i, seq in enumerate(ids):
            values = runner.prefill(seq[:-1].tolist(), 0, list(range(16)), all_logits=True)
            hidden[i] = values.cpu().numpy()
        require(np.isfinite(hidden).all(), "nonfinite activation")
        np.save(a.hidden / "hidden.npy", hidden)
        metadata = {
            "model": a.model.name,
            "version": version(),
            "torch": str(torch.__version__),
            "gpu": torch.cuda.get_device_name(),
            "math": m.prefill_math,
            "kv": "fp16",
            "corpus_sha256": CORPUS_SHA,
            "token_count": len(tokens),
            "seed": SEED,
            "indices": indices.tolist(),
            "input_sha256": checksum(ids),
            "shape": list(hidden.shape),
            "hidden_sha256": checksum(hidden),
        }
        (a.hidden / "manifest.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf8"
        )
        print("Collected", hidden.shape, metadata["hidden_sha256"])
    finally:
        m.close()


def time_heads(vectors, weight, head):
    totals = []
    for width in (1, 2, 4, 8):
        x = vectors[:width].clone()
        graphs = {}
        for name, fn in (
            ("dense", lambda t: torch.nn.functional.linear(t, weight)),
            ("bounded", head),
        ):
            graph = torch.cuda.CUDAGraph()
            for _ in range(4):
                fn(x)
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                result = fn(x)
            graphs[name] = (graph, result)
            graph.replay()
        torch.cuda.synchronize()
        data = []
        starts = np.random.default_rng(SEED + width).choice(
            len(vectors) - width + 1, 64, replace=False
        )
        for idx, start in enumerate(starts):
            x.copy_(vectors[start : start + width])
            events = []
            order = ["dense", "bounded"]
            if idx % 2:
                order.reverse()
            for name in order:
                a, z = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                a.record()
                graphs[name][0].replay()
                z.record()
                events.append((name, a, z))
            events[-1][2].synchronize()
            t = {name: 1000 * a.elapsed_time(z) for name, a, z in events}
            # Check graph output on every changed activation after both timers stop.
            target = exhaustive(x, weight)
            actual = graphs["bounded"][1]
            require(torch.equal(target.argmax(1), actual.argmax(1)), "captured ID mismatch")
            require(torch.equal(target.amax(1), actual.amax(1)), "captured score mismatch")
            data.append({"start": int(start), "first": order[0], "us": t})
        item = {
            "batch": width,
            "raw": data,
            "medians": {
                k: statistics.median(r["us"][k] for r in data) for k in ("dense", "bounded")
            },
            "paired_ratio": statistics.median(r["us"]["dense"] / r["us"]["bounded"] for r in data),
            "faster": sum(r["us"]["dense"] > r["us"]["bounded"] for r in data),
        }
        print(width, item["medians"], item["paired_ratio"], item["faster"], flush=True)
        totals.append(item)
    return totals


def validate(vectors, weight, head):
    # Keep the dense baseline batch fixed at eight. Other matrix shapes can
    # change its reduction order even when the selected row is identical.
    groups = []
    for index, window in enumerate(vectors.split(256)):
        checks = []
        for x in window.split(8):
            exact = exhaustive(x, weight)
            dense = torch.nn.functional.linear(x, weight)
            out, count, lo, hi, raw, _ = head.project(x, audit=True)
            eligible = (hi >= lo.amax(1, keepdim=True)) | ~torch.isfinite(lo) | ~torch.isfinite(hi)
            eligible &= x.ne(0).any(dim=1, keepdim=True)
            want = exact.argmax(1)
            col = torch.arange(len(x), device=x.device)
            checks.append(
                torch.stack(
                    [
                        count,
                        (~((lo <= exact) & (exact <= hi) & torch.isfinite(exact))).sum(1),
                        (~((lo <= raw) & (raw <= hi) & torch.isfinite(raw))).sum(1),
                        (out.argmax(1) != want),
                        (out.amax(1) != exact.amax(1)),
                        raw.argmax(1) != want,
                        dense.argmax(1) != want,
                        want,
                        out.argmax(1),
                        dense.argmax(1),
                        raw.argmax(1),
                        (eligible.sum(1) != count),
                        (out[col, want] != exact[col, want]),
                        (eligible & (out != exact)).sum(1),
                    ],
                    1,
                )
            )
        all_rows = torch.cat(checks).cpu().numpy()
        row = {
            "block": index,
            "candidate_counts": all_rows[:, 0].tolist(),
            "bad_intervals": int(all_rows[:, 1].sum()),
            "bad_coarse_intervals": int(all_rows[:, 2].sum()),
            "changed_id": int(all_rows[:, 3].sum()),
            "changed_score": int(all_rows[:, 4].sum()),
            "unrefined_id_changes": int(all_rows[:, 5].sum()),
            "dense_id_changes": int(all_rows[:, 6].sum()),
            "top_ids": {
                key: all_rows[:, i].tolist()
                for i, key in enumerate(["fixed_order", "bounded", "pytorch", "int8"], start=7)
            },
            "wrong_count": int(all_rows[:, 11].sum()),
            "missing_rescore": int(all_rows[:, 12].sum()),
            "selected_score_errors": int(all_rows[:, 13].sum()),
        }
        groups.append(row)
        if index % 8 == 7:
            print("Audited", 256 * (index + 1), "positions", flush=True)
    return groups


def audit(a):
    if a.out.exists():
        raise FileExistsError(a.out)
    meta = json.loads((a.hidden / "manifest.json").read_text(encoding="utf8"))
    data = np.load(a.hidden / "hidden.npy")
    require(
        checksum(data) == meta["hidden_sha256"] and data.shape == (64, 256, 3584),
        "wrong hidden state",
    )
    require(
        a.model.name == meta["model"] and version() == meta["version"],
        "different collection version",
    )
    vectors = torch.from_numpy(data.reshape(-1, 3584)).cuda()
    name = "lm_head.weight"
    with ExitStack() as s:
        source = Weights(a.model, s)
        rows = ReadOnlyRows(source.paths[name], name, (152064, 3584))
    head = BoundedHead(rows)
    weight = vectors.new_empty(rows.shape)
    for i in range(0, len(rows), 2048):
        weight[i : i + 2048].copy_(rows[i : i + 2048])
    torch.cuda.empty_cache()
    timing = time_heads(vectors, weight, head)
    groups = validate(vectors, weight, head)
    keys = [
        "bad_intervals",
        "bad_coarse_intervals",
        "changed_id",
        "changed_score",
        "unrefined_id_changes",
        "dense_id_changes",
        "wrong_count",
        "missing_rescore",
        "selected_score_errors",
    ]
    totals = {k: sum(r[k] for r in groups) for k in keys}
    counts = [c for r in groups for c in r["candidate_counts"]]
    total = len(vectors) * len(rows)
    report = {
        "collection": meta,
        "n": len(vectors),
        "vocab": len(rows),
        "rows_evaluated": total,
        "bounded_gpu_bytes": head.nbytes,
        "pinned_host_bytes": head.host_nbytes,
        "dense_gpu_bytes": weight.nbytes,
        "timing": timing,
        "blocks": groups,
        "checks": totals,
        "selected": {
            "rows": sum(counts),
            "mean": statistics.mean(counts),
            "median": statistics.median(counts),
            "p95": float(np.percentile(counts, 95)),
            "p99": float(np.percentile(counts, 99)),
            "max": max(counts),
            "fraction": sum(counts) / total,
        },
    }
    a.out.write_text(json.dumps(report, separators=(",", ":")) + "\n", encoding="utf8")
    print(totals, report["selected"])
    require(
        all(totals[k] == 0 for k in keys if k not in ("unrefined_id_changes", "dense_id_changes")),
        "bounded projection failed",
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["collect", "audit"])
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--corpus", type=Path)
    p.add_argument("--hidden", type=Path, required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        if a.stage == "collect":
            collect(a)
        else:
            audit(a)
    stream.synchronize()


if __name__ == "__main__":
    main()
