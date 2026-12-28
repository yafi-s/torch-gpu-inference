"""Diagnostic quantization simulations on WikiText validation only, no latency claims."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from torch_gpu.model import Model


def validation(tokenizer, path, n=4, size=256):
    import pyarrow.parquet as pq

    with path.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"
        ):
            raise ValueError("not the pinned validation split")
    tokens = tokenizer.encode(
        "\n\n".join(pq.read_table(path, use_threads=False)["text"].to_pylist())
    )
    start = np.random.default_rng(32917).choice(len(tokens) // size - 1, n, replace=False)
    return [tokens[i * size : (i + 1) * size + 1] for i in start]


def quant(x, bits, axis=-1, asym=False):
    if bits == 16:
        return x
    f = x.float()
    if asym:
        lo, hi = f.amin(dim=axis, keepdim=True), f.amax(dim=axis, keepdim=True)
        bmax = (1 << bits) - 1
        scale = ((hi - lo) / bmax).clamp_min(1.0e-8)
        return (((f - lo) / scale).round().clamp(0, bmax) * scale + lo).half()
    limit = (1 << (bits - 1)) - 1
    scale = (f.abs().amax(dim=axis, keepdim=True) / limit).clamp_min(1.0e-8)
    return ((f / scale).round().clamp(-limit, limit) * scale).half()


def quant_k(k, mode, bits, center):
    if bits == 16:
        return k
    n, h, d = k.shape
    if mode == "raw":
        return quant(k, bits)
    if mode == "center":
        return (quant((k - center).half(), bits) + center).half()
    if mode == "token16":
        return quant(k.view(n, h, -1, 16), bits).view_as(k)
    if mode == "local":
        return quant(k.view(n // 16, 16, h, d), bits, 1, True).view_as(k)
    if mode == "centerg":
        return (quant((k - center).view(n, h, -1, 16), bits).view_as(k) + center).half()
    if mode == "anchor":
        grouped = k.view(-1, 16, h, d)
        return (quant(grouped - grouped[:, 0:1], bits) + grouped[:, 0:1]).view_as(k)
    if mode == "fixed":
        scale = k.abs().amax(0, keepdim=True).clamp_min(0.01)
        return (quant(k / scale, bits) * scale).half()
    raise KeyError(mode)


def attention(model, q, k, v):
    return model._prompt_attention(q, k, v).flatten(1)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--blocks", type=int, default=4)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    m = Model(a.model, 512, "fp16")
    traces = validation(m.codec, a.corpus, n=a.blocks)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    configs = [
        ("raw", 16, 16),
        ("raw", 4, 16),
        ("raw", 16, 4),
        ("raw", 8, 16),
        ("raw", 16, 8),
        ("center", 4, 16),
        ("center", 8, 8),
        ("anchor", 4, 16),
        ("token16", 4, 16),
        ("centerg", 4, 16),
        ("local", 4, 16),
        ("local", 4, 4),
        ("local", 8, 8),
        ("fixed", 4, 16),
    ]
    ref = []
    stats = []
    for mode, bk, bv in configs:
        values = []
        layers = []
        for row, tokens in enumerate(traces):
            x = m.embed_tokens(tokens[:-1])
            positions = torch.arange(len(x), device="cuda", dtype=torch.int32)
            layer = []
            for i, b in enumerate(m.blocks):
                qkv = b.qkv(m._rms(x, b.pre))
                q, k, v = m._rope(qkv, b.bias, positions)
                center = (
                    m._rope(torch.zeros_like(qkv), b.bias, positions)[1]
                    if "center" in mode
                    else None
                )
                original = attention(m, q, k, v)
                key = quant_k(k, mode, bk, center)
                val = quant(v, bv)
                approx = attention(m, q, key, val)
                diff = original.float() - approx.float()
                layer.append(
                    (
                        diff.square().mean() / original.float().square().mean().clamp_min(1.0e-11)
                    ).sqrt()
                )
                x = x + b.out(approx)
                x = x + b.down(m._swiglu(b.gate_up(m._rms(x, b.mid))))
            logits = m.head(m._rms(x, m.norm))
            y = torch.tensor(tokens[1:], device="cuda")
            nll = torch.nn.functional.cross_entropy(logits.float(), y)
            if bk == bv == 16:
                ref.append(logits.argmax(-1))
            acc = (logits.argmax(-1) == ref[row]).float().mean().item()
            values.append([nll.item(), acc])
            layers.append(torch.stack(layer).cpu().tolist())
        avg = np.mean(values, 0)
        effects = np.mean(layers, 0)
        print(
            mode,
            bk,
            bv,
            "ppl",
            round(float(np.exp(avg[0])), 3),
            "agree",
            round(avg[1], 3),
            "worst",
            [(i, round(float(effects[i]), 3)) for i in np.argsort(-effects).tolist()[:5]],
            flush=True,
        )
        stats.append(
            dict(
                key_format=mode,
                key_bits=bk,
                value_bits=bv,
                ppl=float(np.exp(avg[0])),
                rows_nll_agreement=values,
                relative_layer_errors=effects.tolist(),
            )
        )
        a.out.write_text(
            json.dumps(
                {
                    "model": a.model.name,
                    "split": "validation",
                    "seed": 32917,
                    "blocks": a.blocks,
                    "results": stats,
                },
                indent=2,
            )
            + "\n",
            encoding="utf8",
        )


if __name__ == "__main__":
    main()
