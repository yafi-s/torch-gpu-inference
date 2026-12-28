"""Calibrate layer ranks on validation, then measure a separate cache budget sweep."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from torch_gpu.model import Model
from torch_gpu.precision import LayerPlan
from torch_gpu.runner import Runner

from .ablate import validation
from .quality import score


def save(path, record):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf8")


def calibrate(model, corpus, out, profile):
    c = model.cfg
    inputs = validation(model.codec, corpus, n=8)
    n = c.layers
    baseline = Runner(model, 16, 16, "int8", max_batch=1, graphs=False)
    measure = np.zeros((n, len(inputs)))
    info = {
        "model": model.path.name,
        "layers": n,
        "hidden": c.hidden,
        "awq": c.awq,
        "kv_heads": c.kv_heads,
        "head_dim": c.head_dim,
        "corpus": "WikiText-2 raw validation",
        "seed": 32917,
        "samples": len(inputs),
        "target_positions": sum(len(x) - 1 for x in inputs),
        "inputs_sha256": hashlib.sha256(json.dumps(inputs).encode()).hexdigest(),
        "head": model.head_type,
        "math": model.prefill_math,
        "criterion": "ascending mean KL with only that layer using INT4 instead of INT8",
    }
    pages = list(range(16))
    for j, ids in enumerate(inputs):
        baseline_logits = baseline.prefill(ids[:-1], 0, pages, all_logits=True)
        reference = baseline_logits.float().log_softmax(-1)
        prob = reference.exp()
        for i in range(n):
            mask = LayerPlan(tuple("int4" if layer == i else "int8" for layer in range(n)))
            candidate = Runner(model, 16, 16, mask, max_batch=1, graphs=False)
            logits = candidate.prefill(ids[:-1], 0, pages, all_logits=True)
            values = logits.float().log_softmax(-1)
            kl = (prob * (reference - values)).sum(-1).mean().item()
            measure[i, j] = kl
            del logits, values, candidate
        print("window", j + 1, "mean divergence", measure[:, j].mean(), flush=True)
        del prob, reference, baseline_logits
        save(out, {"info": info, "window_count": j + 1, "per_layer": measure[:, : j + 1].tolist()})
    summary = measure.mean(1)
    info.update(kl=summary.tolist(), order=np.argsort(summary, kind="stable").tolist())
    save(profile, info)
    print("most sensitive", info["order"][-5:])


def plans(order):
    n = len(order)
    alt = [*range(0, n, 2), *range(1, n, 2)]
    yield "int8", LayerPlan.ranked(order, 0)
    yield "int4", LayerPlan.ranked(order, n)
    yield "ranked25", LayerPlan.ranked(order, n // 4)
    yield "ranked50", LayerPlan.ranked(order, n // 2)
    yield "ranked75", LayerPlan.ranked(order, 3 * n // 4)
    yield "even50", LayerPlan.ranked(alt, n // 2)
    for seed in [11, 23, 37]:
        perm = np.random.default_rng(seed).permutation(n).tolist()
        yield f"random{seed}", LayerPlan.ranked(perm, n // 2)


def compare(record):
    d = {r["plan"]: r for r in record["variants"]}
    if len(d) < 9:
        return
    assert (
        len(
            {
                r["kv_bytes_token"]
                for name, r in d.items()
                if name == "ranked50" or name == "even50" or name.startswith("random")
            }
        )
        == 1
    )

    def nll(key):
        return np.array([r["nll"] for r in d[key]["rows"]])

    draws = np.random.default_rng(61703).integers(0, 64, (10000, 64))
    results = {}
    for key in ("even50", "random11", "random23", "random37"):
        diff = nll("ranked50") - nll(key)
        results[key] = {
            "mean_nll_delta": float(diff.mean()),
            "ppl_delta_pct": float(100 * np.expm1(diff.mean())),
            "ci95_pct": np.percentile(100 * np.expm1(diff[draws].mean(1)), [2.5, 97.5]).tolist(),
            "blocks_improved": int((diff < 0).sum()),
        }
    record["ranked50_minus_fixed"] = results


def evaluate(model, folder, profile, out):
    teacher = json.loads((folder / "reference.json").read_text(encoding="utf8"))
    scores = json.loads(profile.read_text(encoding="utf8"))
    assert teacher["seed"] == 846317
    assert scores["model"] == teacher["model"] == model.path.name
    ids = np.load(folder / "windows.npy")
    assert hashlib.sha256(ids.tobytes()).hexdigest() == teacher["windows_sha256"]
    ref = np.load(folder / "logits.npy", mmap_mode="r")
    record = {"teacher": teacher, "rank": scores, "variants": []}
    for name, plan in plans(scores["order"]):
        metrics = score(model, ids, ref, plan, 16, block=32 if model.cfg.awq else 0)
        metrics.update(plan=name, formats=plan.formats)
        print(
            name,
            metrics["kv_bytes_token"],
            metrics["prefill"]["ppl"],
            metrics["prefill"]["argmax_equal"],
            flush=True,
        )
        record["variants"].append(metrics)
        compare(record)
        save(out, record)
        torch.cuda.empty_cache()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["calibrate", "evaluate"])
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--corpus", type=Path)
    p.add_argument("--teacher", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--profile", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or (a.command == "calibrate" and a.profile.exists()):
        p.error("use new output paths")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    model = Model(a.model, max_context=512, head="fp16", prefill_math="fp32")
    torch.cuda.empty_cache()
    if a.command == "calibrate":
        calibrate(model, a.corpus, a.out, a.profile)
    else:
        evaluate(model, a.teacher, a.profile, a.out)


if __name__ == "__main__":
    main()
