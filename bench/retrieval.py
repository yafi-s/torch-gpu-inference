"""Synthetic inventory retrieval at fixed token depths. Greedy QA on new cache contents."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path

import torch

from torch_gpu.engine import Engine
from torch_gpu.model import Model
from torch_gpu.runner import Runner


def available_commit():
    if os.name != "nt":
        return None
    info = (ctypes.c_uint64 * 8)()
    info[0] = ctypes.sizeof(info)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
        return None
    return int(info[4]) / (1 << 20)


def build_case(codec, length, depth, idx):
    label = [
        "violet",
        "crimson",
        "cobalt",
        "indigo",
        "bronze",
        "pearl",
        "olive",
        "emerald",
        "ivory",
        "saffron",
        "onyx",
        "jade",
        "silver",
        "teal",
        "coral",
    ][idx % 15].upper()
    name = [
        "Rowan",
        "Felix",
        "Amara",
        "Nico",
        "Holly",
        "Lena",
        "Hazel",
        "Ryan",
        "Devon",
        "Avery",
        "Miles",
        "Iris",
        "Arlo",
        "Elise",
        "Ada",
    ][idx % 15]
    start = codec.encode(
        "<|im_start|>system\nFind the requested entry in this warehouse log. "
        "Reply only with its uppercase label.<|im_end|>\n<|im_start|>user\nLog follows.\n"
    )
    needle = codec.encode(
        f"\nIMPORTANT. The special crate for {name} has label {label}. It is ready for pickup.\n"
    )
    end = codec.encode(
        f"\nEnd of log. What is the label of the special crate for {name}? "
        "Reply with just the label.<|im_end|>\n<|im_start|>assistant\n"
    )
    filler = codec.encode(
        "".join(
            f"Warehouse {k % 23 + 1}, shelf {100 + k}, shipment {11000 + k}. The regular crate for "
            f"{('Bruno', 'Amy', 'Joy', 'Darren', 'Ellen', 'Lola', 'Bea')[k % 7]} has label "
            f"{('AMBER', 'MINT', 'BLUE', 'ORANGE', 'GREEN', 'BROWN', 'RED')[(k * 11) % 7]}. "
            "It was delivered on time.\n"
            for k in range(length // 20 + 2)
        )
    )
    room = length - len(start) - len(needle) - len(end)
    if not 0 <= room <= len(filler):
        raise ValueError("unsupported template length")
    where = int(room * depth)
    tokens = start + filler[:where] + needle + filler[where:room] + end
    assert len(tokens) == length
    assert codec.decode(tokens).count(label) == 1
    return label, tokens, len(start) + where


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lengths", nargs="+", type=int, default=[512, 4096, 8192, 16384, 32000])
    p.add_argument("--depths", nargs="+", type=float, default=[0.1, 0.5, 0.9])
    p.add_argument("--kv", default="int8")
    p.add_argument("--head", default="auto")
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--math", default="fp16_64")
    p.add_argument("--prompt-attention", choices=["sdpa", "tiled"], default="sdpa")
    p.add_argument("--offset", type=int, default=0)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    if any(not 0 <= d <= 1 for d in a.depths):
        p.error("depth must be in [0,1]")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    max_context = math.ceil((max(a.lengths) + 16) / 16) * 16
    m = Model(
        a.model, max_context, a.head, prefill_math=a.math, prompt_attention=a.prompt_attention
    )
    torch.cuda.empty_cache()
    r = Runner(m, max_context // 16, 16, a.kv, 1)
    r.warmup([1], long_context=True)
    e = Engine(r, chunk=a.chunk, sharing=False)
    rows = []
    run = {
        "model": m.path.name,
        "kv": a.kv,
        "head": m.head_type,
        "math": m.prefill_math,
        "prompt_attention": m.prompt_attention,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "gpu_kv_mib": r.kv.nbytes / 2**20,
        "allocated_weights_mib": m.weight_bytes / 2**20,
        "head_host_mib": getattr(m.head, "host_nbytes", 0) / 2**20,
        "gpu_pages": r.pages,
        "chunk": a.chunk,
        "results": rows,
    }
    try:
        for length in a.lengths:
            for depth in a.depths:
                label, ids, pos = build_case(m.codec, length, depth, a.offset + len(rows))
                torch.cuda.reset_peak_memory_stats()
                job = e.submit(ids, 16)
                peak_commit_use = available_commit()
                min_free = torch.cuda.mem_get_info()[0]
                if peak_commit_use is not None and peak_commit_use < 700:
                    raise RuntimeError("insufficient host commit headroom")
                while e.busy:
                    e.step()
                    min_free = min(min_free, torch.cuda.mem_get_info()[0])
                    if peak_commit_use is not None:
                        peak_commit_use = min(peak_commit_use, available_commit())
                        if peak_commit_use < 450:
                            raise RuntimeError("stopped before exhausting host commit")
                answer = m.codec.decode(job.output).strip()
                row = dict(
                    length=length,
                    depth=depth,
                    at=pos,
                    expected=label,
                    output=answer,
                    prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                    exact=answer == label,
                    normalized=answer.upper().strip(" .\"'\n*") == label,
                    ttft_ms=job.ttft_ms,
                    total_ms=(job.finished - job.submitted) * 1000,
                    output_tokens=len(job.output),
                    peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                    min_free_mib=min_free / 2**20,
                    min_host_commit_mib=peak_commit_use,
                )
                rows.append(row)
                run["retries"] = m.precision_retries
                run["tiled_attention_calls"] = m.tiled_attention_calls
                a.out.write_text(json.dumps(run, indent=2) + "\n", encoding="utf8")
                print(
                    length,
                    depth,
                    label,
                    repr(answer),
                    "first %.3fs, %.0fMiB" % (row["ttft_ms"] / 1000, row["peak_allocated_mib"]),
                    flush=True,
                )
    finally:
        e.close()
        m.close()


if __name__ == "__main__":
    main()
