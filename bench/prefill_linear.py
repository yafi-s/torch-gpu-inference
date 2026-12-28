"""Prefill projection timings and per-projection accuracy, emitted as JSON Lines."""

import argparse
import json
import platform
from contextlib import ExitStack
from functools import partial
from statistics import median

import torch
import torch.nn.functional as F

from bench.linear import SHAPES, measure, synthetic
from torch_gpu.linear import Q4Linear
from torch_gpu.prefill_linear import _MODES, _VARIANTS, _launch, _variant, project

_NAMES = ("qkv", "out", "gate_up", "down")
_PROMPT = (
    "How does an inference engine share attention keys and values between requests? "
    "Explain in plain English, then compare two short examples and write a unit test.\n"
)


def _baseline(w, x):
    """Original Q4Linear dispatch, held fixed even if the project integrates the new kernels."""
    if len(x) > 256:
        return w._dense(x)
    warps = 2 if w.out_features >= 8192 or len(x) > 64 else 4
    return w._fused(x, 32, warps)


def _checkpoint(root, count):
    """Reconstruct first-block inputs from one repeated prompt, keeping only one layer."""
    from torch_gpu.model import Codec, Model, ReadOnlyRows, Shape, Weights

    cfg = Shape.read(root)
    seed = Codec(root).encode(_PROMPT)
    ids = torch.tensor((seed * ((count + len(seed) - 1) // len(seed)))[:count])
    with ExitStack() as stack:
        files = Weights(root, stack)

        def get(name):
            return files.tensor("model.layers.0." + name)

        def load(prefix, parts):
            def one(p):
                return Q4Linear.from_awq(
                    *(get(f"{prefix}.{p}_proj.{s}") for s in ("qweight", "qzeros", "scales"))
                )

            return Q4Linear.cat([one(p) for p in parts])

        layers = {
            "qkv": load("self_attn", "qkv"),
            "out": load("self_attn", "o"),
            "gate_up": load("mlp", ("gate", "up")),
            "down": load("mlp", ("down",)),
        }
        name = "model.embed_tokens.weight"
        if files.files[name].get_slice(name).get_dtype() == "F16":
            embeddings = ReadOnlyRows(files.paths[name], name, (cfg.vocab, cfg.hidden))
            hidden = embeddings.select(ids.numpy()).cuda()
        else:
            hidden = files.tensor(name).index_select(0, ids).half().cuda()
        pre = get("input_layernorm.weight").half().cuda()
        mid = get("post_attention_layernorm.weight").half().cuda()
        bias = torch.cat([get(f"self_attn.{p}_proj.bias") for p in "qkv"]).half().cuda()

    def norm(v, w):
        a = v.float()
        return (a * torch.rsqrt(a.square().mean(-1, keepdim=True) + cfg.eps)).half() * w

    rows = {"qkv": norm(hidden, pre)}
    qkv = _baseline(layers["qkv"], rows["qkv"]) + bias
    q, key, value = qkv.split(
        [cfg.hidden, cfg.head_dim * cfg.kv_heads, cfg.head_dim * cfg.kv_heads], -1
    )
    frequency = cfg.theta ** (-torch.arange(0, cfg.head_dim, 2).float() / cfg.head_dim)
    angle = torch.outer(torch.arange(count).float(), frequency).cuda().unsqueeze(1)
    cos, sin = angle.cos(), angle.sin()

    def rotate(a):
        left, right = a.view(count, -1, cfg.head_dim).float().chunk(2, -1)
        return torch.cat((left * cos - right * sin, right * cos + left * sin), -1).half()

    attn = Model._prompt_attention(rotate(q), rotate(key), value.view(count, -1, cfg.head_dim))
    rows["out"] = attn.reshape(count, -1).contiguous()
    hidden += _baseline(layers["out"], rows["out"])
    rows["gate_up"] = norm(hidden, mid)
    gate, up = _baseline(layers["gate_up"], rows["gate_up"]).chunk(2, -1)
    rows["down"] = (F.silu(gate.float()) * up.float()).half()
    return {name: (layers[name], rows[name]) for name in _NAMES}


def _errors(got, ref):
    # Compute reductions in chunks to cap transient memory for the wide gate.
    sq = torch.zeros((), device="cuda", dtype=torch.float64)
    power = torch.zeros_like(sq)
    dot = torch.zeros_like(sq)
    peak = torch.zeros_like(sq)
    nonfinite = torch.zeros_like(sq)
    exact = torch.zeros_like(sq)
    for a, b in zip(got.split(32), ref.split(32)):
        d = a.float() - b
        sq += d.square().sum()
        power += b.square().sum()
        dot += (a.float() * b).sum()
        peak = torch.maximum(peak, d.abs().amax())
        nonfinite += (~torch.isfinite(a)).sum()
        exact += (a == b.half()).sum()
    if int(nonfinite):
        return {"nonfinite": int(nonfinite)}
    return {
        "nonfinite": 0,
        "max_abs": float(peak),
        "relative_l2": float((sq / power.clamp_min(1e-20)).sqrt()),
        "gain": float(dot / power.clamp_min(1e-20)),
        "exact_fraction": float(exact / got.numel()),
    }


def _paths(paths, w, x, dense):
    for mode in paths:
        if mode == "baseline":
            yield mode, partial(_baseline, w, x)
        elif mode == "resident":
            yield mode, partial(F.linear, x, dense)
        elif mode.startswith("sweep_"):
            split = _MODES[mode[6:]]
            for tile in _VARIANTS[split]:
                if len(x) % tile[0]:
                    continue
                name = "_".join(map(str, (*tile, split)))
                yield name, partial(_launch, w, x, tile, split)
        else:
            tile = _variant(len(x), w.in_features, w.out_features, _MODES[mode])
            if tile is not None:
                yield mode, partial(project, w, x, accumulation=mode)


def _case(name, w, raw, options):
    n, k = SHAPES[name]
    dense = w.dequantize() if "resident" in options.paths else None
    if options.accuracy:
        # FP32 products on the same dequantized FP16 values, excluding TF32.
        ref = F.linear(raw.float(), w.dequantize().float())
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    for m in options.batch:
        x = raw[:m]
        for path, fn in _paths(options.paths, w, x, dense):
            times = measure(fn, options.repeats, options.inner)
            row = {
                "shape": name,
                "m": m,
                "n": n,
                "k": k,
                "path": path,
                "median_us": median(times),
                "samples_us": times,
                "tflops": round(2 * m * k * n / median(times) / 1e6, 3),
            }
            if options.accuracy:
                row["error"] = _errors(fn(), ref[:m])
            print(json.dumps(row, allow_nan=False), flush=True)


def _block(fixture, options):
    """One graph containing the four projections on fixed, compatible inputs."""
    for m in options.batch:
        for mode in options.paths:
            if mode not in (*_MODES, "baseline"):
                continue
            pairs = [(fixture[name][0], fixture[name][1][:m]) for name in _NAMES]

            def run(path=mode, args=pairs):
                for w, x in args:
                    if path == "baseline" or project(w, x, accumulation=path) is None:
                        _baseline(w, x)

            times = measure(run, options.repeats, options.inner)
            print(
                json.dumps(
                    {
                        "shape": "four_projections",
                        "m": m,
                        "path": mode,
                        "median_us": median(times),
                        "samples_us": times,
                        "projected_ms_28": round(median(times) * 28 / 1000, 4),
                    }
                ),
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shapes", nargs="+", choices=_NAMES, default=list(_NAMES))
    parser.add_argument("--batch", nargs="+", type=int, default=[64, 128, 256, 512, 1024])
    choices = ["baseline", "resident", *_MODES, *("sweep_" + m for m in _MODES)]
    parser.add_argument("--paths", nargs="+", choices=choices, default=["baseline", *_MODES])
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--inner", type=int, default=3)
    parser.add_argument("--seed", type=int, default=778)
    parser.add_argument("--checkpoint", help="Local Qwen2.5-7B-Instruct-AWQ directory")
    parser.add_argument("--accuracy", action="store_true")
    parser.add_argument(
        "--block", action="store_true", help="Time all four projections in one graph"
    )
    options = parser.parse_args()
    if any(m < 64 or m > 1024 for m in options.batch):
        parser.error("choose prompt lengths between 64 and 1024")
    if min(options.repeats, options.inner) <= 0:
        parser.error("repeats and inner must be positive")
    if options.block and not options.checkpoint:
        parser.error("--block needs --checkpoint")
    torch.manual_seed(options.seed)
    torch.set_float32_matmul_precision("highest")
    config = dict(vars(options), checkpoint=bool(options.checkpoint))
    print(
        json.dumps(
            dict(
                gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,
                cuda=torch.version.cuda,
                platform=platform.platform(),
                **config,
            )
        )
    )
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        mx = max(options.batch)
        fixture = _checkpoint(options.checkpoint, mx) if options.checkpoint else {}
        if options.block:
            _block(fixture, options)
        for name in options.shapes:
            n, k = SHAPES[name]
            if fixture:
                w, raw = fixture[name]
            else:
                w = synthetic(n, k)
                raw = torch.randn((mx, k), device="cuda", dtype=torch.float16)
            _case(name, w, raw, options)
            del w, raw
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    print(
        json.dumps(
            {
                "peak_allocated": torch.cuda.max_memory_allocated(),
                "peak_reserved": torch.cuda.max_memory_reserved(),
            }
        )
    )


if __name__ == "__main__":
    main()
