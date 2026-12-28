"""Compare the full engine to independent dense logits, in paired 256-token blocks."""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from torch_gpu.model import Model
from torch_gpu.runner import Runner


def measure(logits, teacher, targets, *, block=0):
    if block and len(targets) > block:
        # Bound memory pressure while retaining every target.
        pieces = [
            measure(a, b, y)
            for a, b, y in zip(
                logits.split(block), teacher.split(block), targets.split(block), strict=True
            )
        ]
        totals = {
            k: sum(item[k] for item in pieces)
            for k in ("count", "argmax_equal", "top1", "ref_top1")
        }
        for k in ("nll", "reference_nll", "kl_ref_to_engine"):
            totals[k] = sum(item[k] * item["count"] for item in pieces) / totals["count"]
        return totals
    a = logits.float().log_softmax(-1)
    b = teacher.float().log_softmax(-1)
    return {
        "nll": torch.nn.functional.nll_loss(a, targets).item(),
        "reference_nll": torch.nn.functional.nll_loss(b, targets).item(),
        "argmax_equal": (a.argmax(-1) == b.argmax(-1)).sum().item(),
        "top1": (a.argmax(-1) == targets).sum().item(),
        "ref_top1": (b.argmax(-1) == targets).sum().item(),
        "kl_ref_to_engine": ((b - a) * b.exp()).sum(-1).mean().item(),
        "count": int(targets.numel()),
    }


def summarize(rows):
    n = sum(r["count"] for r in rows)
    nll = np.array([r["nll"] for r in rows])
    ref = np.array([r["reference_nll"] for r in rows])
    samples = np.random.default_rng(61703).integers(0, len(rows), (10000, len(rows)))
    pct = 100 * np.expm1((nll - ref)[samples].mean(1))
    return {
        "n": n,
        "ppl": float(np.exp(nll.mean())),
        "teacher_ppl": float(np.exp(ref.mean())),
        "ppl_pct": float(100 * np.expm1((nll - ref).mean())),
        "ppl_pct_block_ci95": np.percentile(pct, [2.5, 97.5]).tolist(),
        "mean_kl_nats": float(np.mean([r["kl_ref_to_engine"] for r in rows])),
        **{k: sum(r[k] for r in rows) / n for k in ("argmax_equal", "top1", "ref_top1")},
    }


def score(model, ids, ref, dtype, decode_steps, *, center_keys=True, block=0):
    length = ids.shape[1] - 1
    runner = Runner(
        model,
        pages=(length + 15) // 16 * 4,
        page_size=16,
        dtype=dtype,
        max_batch=4,
        graphs=True,
        center_keys=center_keys,
    )
    blocks = length // 16 + int(length % 16 != 0)
    # Deliberately non-sequential physical addresses.
    tables = np.random.default_rng(889).permutation(4 * blocks).reshape(4, blocks).tolist()
    rows, decode = [], []
    started = time.perf_counter()
    for i in range(len(ids)):
        tokens = ids[i, :length].tolist()
        actual = runner.prefill(tokens, 0, tables[i % 4], all_logits=True)
        expected = torch.from_numpy(ref[i].copy()).to("cuda")
        targets = torch.from_numpy(ids[i, 1:]).to("cuda")
        rows.append(measure(actual, expected, targets, block=block))
        del expected, actual
        # Each prefill has just populated all cache entries. Re-evaluate the
        # suffix one token at a time with future slots hidden by lengths.
        if decode_steps and (i % 4 == 3 or i + 1 == len(ids)):
            batch = i % 4 + 1
            offset = i + 1 - batch
            predictions = []
            for pos in range(length - decode_steps, length):
                batch_ids = ids[offset : i + 1, pos].tolist()
                logits = runner.decode(batch_ids, [pos] * batch, tables[:batch])
                predictions.append(logits.clone())
            got = torch.stack(predictions, dim=1)
            for j in range(batch):
                teacher = torch.from_numpy(ref[offset + j, -decode_steps:].copy()).to("cuda")
                t = torch.from_numpy(ids[offset + j, -decode_steps:]).to("cuda")
                decode.append(measure(got[j], teacher, t))
            del got, predictions
    result = {
        "kv": str(dtype),
        "head": model.head_type,
        "centered": runner.center_keys,
        "kv_bytes_token": runner.kv.nbytes // (4 * blocks * 16),
        "gpu_weight_bytes": model.weight_bytes,
        "seconds": time.perf_counter() - started,
        "prefill": summarize(rows),
        "rows": rows,
        "graph_replays": runner.graph_replays,
    }
    if decode:
        result.update(decode=summarize(decode), decode_rows=decode)
    return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--kv", nargs="+", choices=["fp16", "int8", "int4"], default=["fp16", "int8", "int4"]
    )
    p.add_argument(
        "--heads", nargs="+", choices=["auto", "fp16", "int4", "refine"], default=["auto"]
    )
    p.add_argument("--decode-steps", type=int, default=16)
    p.add_argument(
        "--measure-block",
        type=int,
        default=0,
        help="score this many rows at once to limit FP32 log probability scratch",
    )
    p.add_argument("--vocab-source", choices=["pinned", "checkpoint"], default="pinned")
    p.add_argument("--prompt-attention", choices=["sdpa", "tiled"], default="sdpa")
    p.add_argument("--math", nargs="+", default=["fp32"])
    p.add_argument("--raw-keys", action="store_true", help="reproduce the first, uncorrected cache")
    args = p.parse_args()
    if args.measure_block < 0:
        p.error("--measure-block must be nonnegative")
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    metadata = json.loads((args.teacher / "reference.json").read_text(encoding="utf8"))
    ids = np.load(args.teacher / "windows.npy")
    assert metadata["windows_sha256"] == hashlib.sha256(ids.tobytes()).hexdigest()
    assert metadata["model"] == args.model.name
    # Windows charges a copy-on-write view against system commit immediately.
    # Keep the multi-GB reference read-only and copy just the measured window.
    ref = np.load(args.teacher / "logits.npy", mmap_mode="r")
    assert ref.shape[:2] == (len(ids), ids.shape[1] - 1)
    assert 0 <= args.decode_steps <= ref.shape[1]
    output = {
        "teacher": metadata,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "decode_steps": args.decode_steps,
        "variants": [],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for head in args.heads:
        model = Model(
            args.model,
            ids.shape[1],
            head,
            prompt_attention=args.prompt_attention,
            vocab_source=args.vocab_source,
        )
        torch.cuda.empty_cache()
        for precision in args.math:
            from torch_gpu.model import PREFILL_MODES

            if precision not in PREFILL_MODES:
                raise ValueError(precision)
            if precision == "stable" and args.prompt_attention == "tiled":
                raise ValueError("stable uses fixed-order paged attention")
            model.prefill_math = precision if model.cfg.awq else "reference"
            for dtype in args.kv:
                before = model.precision_retries
                variant = score(
                    model,
                    ids,
                    ref,
                    dtype,
                    args.decode_steps,
                    center_keys=not args.raw_keys,
                    block=args.measure_block,
                )
                variant.update(
                    measure_block=args.measure_block,
                    prompt_attention=model.prompt_attention,
                    vocab_source=getattr(model.head, "vocab_source", None),
                    tiled_attention_calls=model.tiled_attention_calls,
                    prefill_math=model.prefill_math,
                    precision_retries=model.precision_retries - before,
                )
                assert abs(variant["prefill"]["teacher_ppl"] - metadata["ppl"]) < 1e-3
                output["variants"].append(variant)
                args.out.write_text(
                    json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf8"
                )
                print(variant["head"], dtype, variant["prefill"], variant.get("decode"), flush=True)
                gc.collect()
                torch.cuda.empty_cache()
        model.close()
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
