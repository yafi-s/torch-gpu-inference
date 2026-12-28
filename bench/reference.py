"""Create independent teacher logits from the unmodified Transformers Qwen2 layers.

This file intentionally imports no project model or quantization code. The
AWQ checkpoint is executed a layer at a time, unpacked into dense FP16 on the
GPU. No paged attention, generated cache or custom kernels are used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen2Config, __version__
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2DecoderLayer,
    Qwen2RMSNorm,
    Qwen2RotaryEmbedding,
)

CORPUS_SHA = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"


def texts(tokenizer, corpus, n, length=256, confirm=False, mixed=False):
    if mixed and not confirm:
        raise ValueError("use --confirm --mixed for the precision study")
    if confirm and (length != 256 or n != 64 or not corpus):
        raise ValueError("confirmation protocol requires 64 x 256 transitions from the test corpus")
    if corpus is None:
        # Synthetic calibration only, never in the held-out sample.
        values = tokenizer.encode(
            "An engineer loads a long document, indexes its sections and opens a new request. "
            "What happens next? In this example the server can cache the document. " * 1000,
            add_special_tokens=False,
        )
        return np.array([values[i : i + length + 1] for i in range(n)], dtype=np.int64)
    import pyarrow.parquet as pq

    with open(corpus, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != CORPUS_SHA:
            raise ValueError("unexpected corpus checksum")
    lines = pq.read_table(corpus, columns=["text"], use_threads=False)["text"].to_pylist()
    values = tokenizer.encode("\n\n".join(lines), add_special_tokens=False, verbose=False)
    total = len(values) // (length + 1)
    windows = np.asarray(values[: total * (length + 1)], dtype=np.int64).reshape(total, -1)
    if confirm:
        debug = np.random.default_rng(27401).choice(total, 32, replace=False)
        candidates = np.setdiff1d(np.arange(total), debug)
        indices = np.random.default_rng(630409).choice(candidates, 64, replace=False)
        if mixed:
            candidates = np.setdiff1d(candidates, indices)
            indices = np.random.default_rng(846317).choice(candidates, 64, replace=False)
        assert not set(indices).intersection(debug)
        assert len(set(indices)) == 64
    else:
        indices = np.random.default_rng(27401).choice(total, n, replace=False)
    return windows[indices], indices.tolist()


def unpack_awq(q, z, s):
    # AWQ GEMM interleaves even columns, then odd columns within each word.
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], device="cuda", dtype=torch.int32)

    def decode(x):
        return ((x.cuda()[..., None] >> shifts) & 15).flatten(-2).half()

    k, n = q.shape[0], s.shape[1]
    result = torch.empty((n, k), device="cuda", dtype=torch.float16)
    for start in range(0, k, 512):
        end = min(start + 512, k)
        zeros = decode(z[start // 128 : end // 128])
        scale = s[start // 128 : end // 128].cuda().half()
        unpacked = decode(q[start:end]).reshape(-1, 128, n)
        weight = (unpacked - zeros[:, None, :]) * scale[:, None, :]
        result[:, start:end] = weight.reshape(-1, n).t()
    return result


def dense_hidden(root, cfg, tokens, files):
    def get(key):
        return files[key].get_tensor(key)

    def param(key):
        if key in files:
            return get(key).to(device="cuda", dtype=torch.float16)
        assert key.endswith(".weight")
        return unpack_awq(*(get(key[:-6] + name) for name in ("qweight", "qzeros", "scales")))

    batch, length = tokens.shape
    x = (
        get("model.embed_tokens.weight")
        .index_select(0, tokens.flatten())
        .view(batch, length, cfg.hidden_size)
        .cuda()
        .half()
    )
    pos = torch.arange(length, device="cuda")[None, :]
    rope = Qwen2RotaryEmbedding(cfg, device="cuda")
    angles = rope(x, pos)
    # Explicit additive triangular mask keeps this reference independent of
    # the driver's suffix alignment and ragged attention implementation.
    mask = torch.full((length, length), -torch.inf, dtype=x.dtype, device="cuda").triu(1)[
        None, None
    ]
    for i in range(cfg.num_hidden_layers):
        with torch.device("meta"):
            layer = Qwen2DecoderLayer(cfg, i)
        state = {k: param(f"model.layers.{i}.{k}") for k in layer.state_dict()}
        layer.load_state_dict(state, strict=True, assign=True)
        layer.eval()
        for j in range(0, batch, 4):
            chunk = x[j : j + 4]
            chunk.copy_(layer(chunk, position_embeddings=angles, attention_mask=mask))
        del layer, state
    norm = Qwen2RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    norm.load_state_dict({"weight": param("model.norm.weight")}, assign=True)
    h = norm(x)
    head = param("model.embed_tokens.weight" if cfg.tie_word_embeddings else "lm_head.weight")
    return h, head


@torch.inference_mode()
def run(root, corpus, dest, count=32, length=256, confirm=False, mixed=False):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    start = time.perf_counter()
    dest.mkdir(parents=True, exist_ok=False)
    cfg = Qwen2Config.from_pretrained(root, local_files_only=True)
    cfg._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    batch = texts(tok, corpus, count, length, confirm, mixed)
    ids, indices = batch if corpus else (batch, [])
    np.save(dest / "windows.npy", ids)
    with ExitStack() as stack:
        files = {}
        for path in sorted(root.glob("model*.safetensors")):
            reader = stack.enter_context(
                safe_open(path, framework="pt", device="cpu", backend="pread")
            )
            for k in reader.keys():
                files[k] = reader
        hidden, head = dense_hidden(root, cfg, torch.from_numpy(ids[:, :-1]), files)
        output = np.lib.format.open_memmap(
            dest / "logits.npy", mode="w+", dtype=np.float16, shape=(count, length, cfg.vocab_size)
        )
        nll = []
        for i, row in enumerate(hidden):
            logits = torch.nn.functional.linear(row, head)
            if not torch.isfinite(logits).all().item():
                raise FloatingPointError("non-finite teacher")
            output[i] = logits.cpu().numpy()
            y = torch.from_numpy(ids[i, 1:]).cuda()
            nll.append(torch.nn.functional.cross_entropy(logits.float(), y).item())
        output.flush()
    result = {
        "model": root.name,
        "reference": "Transformers native layers, dense FP16, SDPA",
        "vocab": cfg.vocab_size,
        "torch": torch.__version__,
        "transformers": __version__,
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(),
        "corpus_sha256": CORPUS_SHA if corpus else None,
        "seed": 846317 if mixed else 630409 if confirm else 27401,
        "block_indices": indices,
        "confirmation": confirm,
        "count": count,
        "length": length,
        "windows_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        "seconds": time.perf_counter() - start,
        "nll": nll,
        "ppl": float(np.exp(np.mean(nll))),
    }
    (dest / "reference.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--corpus", type=Path)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--length", type=int, default=256)
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--mixed", action="store_true")
    a = p.parse_args()
    run(a.model, a.corpus, a.dest, a.count, a.length, a.confirm, a.mixed)
