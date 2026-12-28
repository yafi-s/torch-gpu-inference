"""Qwen2.5 inference from local safetensors, with explicit paged KV ownership.

The execution kernels and the scheduler are separate. The model never sees
request IDs and cannot decide to evict another request's memory.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

from .attention import PagedKV
from .cuda import module
from .layer_stream import LayerStream
from .linear import Q4Linear
from .prefill_linear import project
from .refine import GatheredHead, RefinedHead

PREFILL_MODES = ("reference", "fp32", "hybrid", "fp16_32", "fp16_64", "fp16_128", "stable")


@dataclass(frozen=True)
class Shape:
    layers: int
    hidden: int
    intermediate: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    eps: float
    theta: float
    max_context: int
    tied: bool
    awq: bool

    @classmethod
    def read(cls, path):
        cfg = json.loads((Path(path) / "config.json").read_text(encoding="utf8"))
        if (
            cfg.get("model_type") != "qwen2"
            or cfg["hidden_act"] != "silu"
            or cfg.get("use_sliding_window")
            or cfg.get("rope_scaling")
        ):
            raise ValueError("Expected full-attention Qwen2.5 with unscaled RoPE")
        quant = cfg.get("quantization_config")
        if quant and not (
            quant.get("quant_method") == "awq"
            and quant.get("bits") == 4
            and quant.get("group_size") == 128
            and quant.get("zero_point")
            and str(quant.get("version")).lower() == "gemm"
        ):
            raise ValueError("Expected AWQ GEMM W4A16, group size 128 with zero points")
        hidden, heads = cfg["hidden_size"], cfg["num_attention_heads"]
        kv_heads = cfg["num_key_value_heads"]
        dim = hidden // heads
        if (
            dim not in (64, 128)
            or hidden != heads * dim
            or heads % kv_heads
            or heads // kv_heads > 8
            or cfg["intermediate_size"] % 2
        ):
            raise ValueError("Unsupported attention or MLP shape")
        return cls(
            cfg["num_hidden_layers"],
            hidden,
            cfg["intermediate_size"],
            heads,
            kv_heads,
            dim,
            cfg["vocab_size"],
            float(cfg["rms_norm_eps"]),
            float(cfg["rope_theta"]),
            cfg["max_position_embeddings"],
            bool(cfg.get("tie_word_embeddings")),
            bool(quant),
        )


class Codec:
    """ChatML template for the Qwen2.5-Instruct checkpoints in tools/fetch.py."""

    def __init__(self, path):
        path = Path(path)
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        cfg = json.loads((path / "generation_config.json").read_text(encoding="utf8"))
        self.stop_ids = frozenset(map(int, cfg["eos_token_id"]))

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def chat(self, messages: list[dict]) -> list[int]:
        if not messages:
            raise ValueError("empty messages")
        pieces = []
        if messages[0]["role"] != "system":
            pieces.append(
                "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
            )
        for m in messages:
            role, content = m["role"], m["content"]
            if role not in {"user", "assistant", "system"} or not isinstance(content, str):
                raise ValueError("expected text messages")
            pieces.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        pieces.append("<|im_start|>assistant\n")
        return self.encode("".join(pieces))

    def decode(self, ids) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)


class Dense:
    def __init__(self, w):
        self.weight = w
        self.out_features, self.in_features = w.shape

    def __call__(self, x):
        return F.linear(x, self.weight)

    @property
    def nbytes(self):
        return self.weight.nbytes


@dataclass
class Block:
    pre: torch.Tensor
    qkv: Callable
    bias: torch.Tensor
    out: Callable
    mid: torch.Tensor
    gate_up: Callable
    down: Callable

    @property
    def nbytes(self):
        return sum(w.nbytes for w in vars(self).values())


class ReadOnlyRows:
    """File-backed FP16 input rows. Only selected rows are copied."""

    is_cuda = False

    def __init__(self, path, name, shape):
        # The source has passed safetensors' file validation. A private
        # mutable view can commit the whole file on Windows.
        with path.open("rb") as f:
            (header,) = struct.unpack("<Q", f.read(8))
            if not 0 < header <= 100_000_000:
                raise ValueError("invalid safetensors header size")
            info = json.loads(f.read(header))[name]
        start, end = info["data_offsets"]
        self.nbytes = 2 * shape[0] * shape[1]
        if (
            info["dtype"] != "F16"
            or tuple(info["shape"]) != shape
            or end - start != self.nbytes
            or start < 0
            or 8 + header + end > path.stat().st_size
        ):
            raise ValueError("invalid embedding layout")
        self.rows = np.memmap(path, mode="r", dtype="<f2", offset=8 + header + start, shape=shape)

    @property
    def shape(self):
        return tuple(self.rows.shape)

    ndim = 2
    dtype = torch.float16

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        # Only return owned, writable PyTorch tensors. The file stays read-only.
        return torch.from_numpy(self.rows[index].copy())

    def slabs(self, count):
        flat = self.rows.reshape(-1)
        for i in range(0, len(flat), count):
            yield torch.from_numpy(flat[i : i + count].copy())

    def select(self, ids):
        return torch.from_numpy(self.rows[np.asarray(ids, dtype=np.int64)])


class Weights:
    """Stream packed projection matrices into their final device layout."""

    def __init__(self, root, stack):
        self.files = {}
        self.paths = {}
        for path in sorted(Path(root).glob("model*.safetensors")):
            # On Windows private file mappings count against the commit limit
            # even with no resident tensor data. Read one tensor at a time.
            file = stack.enter_context(
                safe_open(path, framework="pt", device="cpu", backend="pread")
            )
            for k in file.keys():
                if k in self.files:
                    raise ValueError(f"duplicate tensor: {k}")
                self.files[k] = file
                self.paths[k] = path

    def tensor(self, name, shape=None):
        t = self.files[name].get_tensor(name)
        if shape and tuple(t.shape) != shape:
            raise ValueError(f"{name} has shape {tuple(t.shape)}, expected {shape}")
        return t


class Model:
    def __init__(
        self,
        root,
        max_context=4096,
        head="auto",
        *,
        fused=True,
        prefill_math="fp16_64",
        compact_metadata=False,
        prompt_attention="sdpa",
        vocab_source="pinned",
        resident_layers=None,
        scratch=None,
    ):
        self.path = Path(root)
        self.closed = False
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.cfg = cfg = Shape.read(root)
        if not 1 <= max_context <= cfg.max_context:
            raise ValueError("context exceeds model limit")
        self.context = max_context
        self.fused = fused
        if prefill_math not in PREFILL_MODES:
            raise ValueError("unknown prefill mode")
        if prefill_math == "stable" and not (
            cfg.awq and cfg.hidden == 3584 and cfg.intermediate == 18944
        ):
            raise ValueError("stable arithmetic is validated only for Qwen2.5-7B-Instruct-AWQ")
        self.prefill_math = prefill_math if cfg.awq else "reference"
        if prompt_attention not in ("sdpa", "tiled"):
            raise ValueError("prompt_attention must be sdpa or tiled")
        if prompt_attention == "tiled":
            if (cfg.heads, cfg.kv_heads, cfg.head_dim) != (28, 4, 128):
                raise ValueError(
                    "tiled prompt attention requires 28 query heads and 4 KV heads at width 128"
                )
            if prefill_math == "stable":
                raise ValueError("stable arithmetic already uses fixed-order paged attention")
        self.prompt_attention = prompt_attention
        self.tiled_attention_calls = 0
        self.precision_retries = 0
        self.mod = module("blocks.cu")
        self.codec = Codec(self.path)
        if resident_layers is None:
            resident_layers = (
                24 if cfg.awq and cfg.hidden == 5120 and cfg.layers == 48 else cfg.layers
            )
        if type(resident_layers) is not int or not 0 <= resident_layers <= cfg.layers:
            raise ValueError("resident_layers outside the model")
        self.stream = None
        if resident_layers < cfg.layers:
            if not cfg.awq:
                raise ValueError("projection streaming requires the AWQ layout")
            self.stream = LayerStream(cfg.layers - resident_layers, self.device, scratch)
        self.head_type = (
            (("gather" if self.stream else "refine") if cfg.awq else "fp16")
            if head == "auto"
            else head
        )
        if self.head_type not in ("int4", "fp16", "refine", "gather", "bounded", "windowed"):
            raise ValueError("head must be fp16, int4, refine, gather, bounded, windowed or auto")
        self.compact_metadata = compact_metadata or self.head_type == "windowed"
        self.scratch = scratch
        if self.compact_metadata and not cfg.awq:
            raise ValueError("compact metadata requires AWQ projections")
        if self.head_type == "bounded" and cfg.hidden % 512:
            raise ValueError("bounded greedy output requires a multiple of 512 input features")
        if vocab_source not in ("pinned", "checkpoint"):
            raise ValueError("vocab_source must be pinned or checkpoint")
        if vocab_source == "checkpoint" and self.head_type not in ("refine", "bounded"):
            raise ValueError("checkpoint mapping needs a refine or bounded head")
        self.vocab_source = vocab_source
        self.blocks = []
        try:
            with ExitStack() as stack:
                weights = Weights(root, stack)
                self._load(weights)
        except BaseException:
            self.close()
            raise

        inv = 1.0 / (
            cfg.theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim)
        )
        phase = torch.outer(torch.arange(max_context, dtype=torch.float32), inv)
        self.trig = torch.cat((phase.cos(), phase.sin()), dim=-1).to(self.device)
        self.weight_bytes = sum(b.nbytes for b in self.blocks) + self.norm.nbytes + self.head.nbytes
        if self.stream is not None:
            self.weight_bytes += self.stream.bank_nbytes - self.stream.host_nbytes
        if self.embed.is_cuda and getattr(self.head, "weight", None) is not self.embed:
            self.weight_bytes += self.embed.nbytes

    def _load(self, weights):
        cfg, device = self.cfg, self.device
        h, d, inner = cfg.hidden, cfg.kv_heads * cfg.head_dim, cfg.intermediate

        def half(x):
            return x.to(device=device, dtype=torch.float16)

        def proj(names: list[str], out_dim: int, in_dim: int):
            if cfg.awq:
                pieces = [
                    Q4Linear.from_awq(
                        weights.tensor(f"{p}.qweight"),
                        weights.tensor(f"{p}.qzeros"),
                        weights.tensor(f"{p}.scales"),
                        device,
                    )
                    for p in names
                ]
                w = pieces[0] if len(pieces) == 1 else Q4Linear.cat(pieces)
            else:
                pieces = [half(weights.tensor(p + ".weight")) for p in names]
                w = Dense(pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0))
            if w.in_features != in_dim or w.out_features != out_dim:
                raise ValueError(f"incorrect projection shape at {names}")
            if self.compact_metadata:
                w.compact_()
            return w

        key = "model.embed_tokens.weight"
        if cfg.awq and not cfg.tied and weights.files[key].get_slice(key).get_dtype() == "F16":
            self.embed = ReadOnlyRows(weights.paths[key], key, (cfg.vocab, h))
        else:
            self.embed = half(weights.tensor(key, (cfg.vocab, h)))
        for layer in range(cfg.layers):
            p = f"model.layers.{layer}."
            a, m = p + "self_attn.", p + "mlp."
            qkv = [a + s + "_proj" for s in "qkv"]
            bias = torch.cat(
                [half(weights.tensor(k + ".bias", (n,))) for k, n in zip(qkv, [h, d, d])]
            )
            self.blocks.append(
                Block(
                    half(weights.tensor(p + "input_layernorm.weight", (h,))),
                    proj(qkv, h + 2 * d, h),
                    bias,
                    proj([a + "o_proj"], h, h),
                    half(weights.tensor(p + "post_attention_layernorm.weight", (h,))),
                    proj([m + "gate_proj", m + "up_proj"], 2 * inner, h),
                    proj([m + "down_proj"], h, inner),
                )
            )
            if self.stream is not None and layer < self.stream.count:
                self.stream.bind(layer, self.blocks[-1])
                if layer + 1 == self.stream.count:
                    torch.cuda.empty_cache()
        self.norm = half(weights.tensor("model.norm.weight", (h,)))
        if cfg.awq and cfg.hidden >= 5120:
            # Contiguous vocabulary allocation follows large temporary
            # gate/up repacking buffers. Return unused segments first.
            torch.cuda.empty_cache()
        key = "lm_head.weight"
        if cfg.tied:
            lm = self.embed
        elif weights.files[key].get_slice(key).get_dtype() == "F16":
            lm = ReadOnlyRows(weights.paths[key], key, (cfg.vocab, h))
        else:
            lm = weights.tensor(key, (cfg.vocab, h))
        if self.head_type == "refine":
            self.head = RefinedHead(lm, device, vocab_source=self.vocab_source)
        elif self.head_type == "gather":
            self.head = GatheredHead(lm, device)
        elif self.head_type == "windowed":
            from .windowed import WindowedHead

            self.head = WindowedHead(lm, device, self.scratch)
        elif self.head_type == "bounded":
            from .bounded import BoundedHead

            self.head = BoundedHead(lm, device, vocab_source=self.vocab_source)
        elif self.head_type == "int4":
            self.head = Q4Linear.from_fp(lm, device)
        elif isinstance(lm, ReadOnlyRows):
            matrix = torch.empty(lm.shape, dtype=torch.float16, device=device)
            for i in range(0, len(lm), 2048):
                matrix[i : i + 2048].copy_(lm[i : i + 2048])
            self.head = Dense(matrix)
        else:
            self.head = Dense(half(lm))

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            head = getattr(self, "head", None)
            if hasattr(head, "close"):
                head.close()
        finally:
            if self.stream is not None:
                self.stream.close()

    def embed_tokens(self, token_ids):
        if isinstance(self.embed, ReadOnlyRows):
            return self.embed.select(token_ids).to(self.device)
        indices = torch.tensor(token_ids, dtype=torch.long, device=self.embed.device)
        return self.embed.index_select(0, indices).to(self.device)

    def _rms(self, x, weight):
        if not self.fused:
            f = x.float()
            return (
                f * torch.rsqrt(f.square().mean(-1, keepdim=True) + self.cfg.eps)
            ).half() * weight
        out = torch.empty_like(x)
        self.mod.launch(
            "rms", (x.size(0), 1, 1), (256, 1, 1), (x, weight, out, x.size(1), self.cfg.eps)
        )
        return out

    def _rope(self, qkv, bias, positions):
        c = self.cfg
        n, d = qkv.shape[0], c.head_dim
        width = c.kv_heads * d
        if not self.fused:
            a, b, v = (qkv + bias).split([c.hidden, width, width], -1)
            cos, sin = self.trig.index_select(0, positions).unsqueeze(1).chunk(2, -1)

            def rotate(x):
                left, right = x.reshape(n, -1, d).float().chunk(2, -1)
                return torch.cat((left * cos - right * sin, right * cos + left * sin), -1).half()

            return rotate(a), rotate(b), v.reshape(n, -1, d).contiguous()
        q = qkv.new_empty((n, c.heads, d))
        k = qkv.new_empty((n, c.kv_heads, d))
        v = torch.empty_like(k)
        self.mod.launch(
            "split_rope",
            ((qkv.shape[1] + 255) // 256, n, 1),
            (128, 1, 1),
            (qkv, bias, self.trig, positions, q, k, v, c.hidden, width, d),
        )
        return q, k, v

    def _swiglu(self, gu):
        if not self.fused:
            g, u = gu.chunk(2, -1)
            return (F.silu(g.float()) * u.float()).half()
        width = gu.shape[1] // 2
        out = gu.new_empty((len(gu), width))
        self.mod.launch("swiglu", ((width + 511) // 512, len(gu), 1), (256, 1, 1), (gu, out, width))
        return out

    def forward(
        self,
        x,
        positions,
        slots,
        table,
        lengths,
        kv: PagedKV,
        *,
        prefill=0,
        all_logits=False,
        skip_head=False,
        row_ends=None,
        _strict_retry=False,
        _capture_screen=False,
    ):
        """Decode a ragged batch, or prefill one contiguous suffix.

        prefill is the full sequence length after the suffix, zero at decode.
        Page tables and positions are made exclusively from validated leases.
        """
        if self.closed:
            raise RuntimeError("model has been closed")
        if _capture_screen and (
            prefill or self.head_type not in ("gather", "windowed") or skip_head
        ):
            raise ValueError("only gathered decode can defer candidate scoring")
        if all_logits and self.head_type == "bounded":
            raise ValueError("bounded scoring supports greedy selection, not full distributions")
        original = x
        mode = "fp32" if _strict_retry else self.prefill_math
        # Stable mode uses one reduction tree per token, independent of a
        # neighbor, suffix length, physical address, and queue packing. This
        # trades throughput for reproducibility on the supported shape.
        stable = mode == "stable"
        if stable:
            if (prefill and len(x) > 1024) or (not prefill and len(x) > 16):
                raise ValueError("stable mode supports <=1024 prefill and <=16 decode rows")
            if prefill and row_ends is None:
                table = table.expand(len(x), -1).contiguous()
                lengths = positions + 1
            mode = "fp32"
        tiled = bool(prefill and (1 if stable else 64) <= len(x) <= 1024 and mode != "reference")
        guard = (
            torch.zeros(1, device=x.device, dtype=torch.int32) if tiled and mode != "fp32" else None
        )

        def projection(weight, inputs, attention=False):
            if not tiled:
                return weight(inputs)
            precision = ("fp32" if attention else "fp16_64") if mode == "hybrid" else mode
            out = project(weight, inputs, accumulation=precision, short=stable)
            if out is None:
                if stable:
                    raise ValueError("projection shape unavailable for stable mode")
                return weight(inputs)
            if guard is not None and precision != "fp32":
                size = out.numel() // 8
                self.mod.launch(
                    "check_half8", ((size + 255) // 256, 1, 1), (256, 1, 1), (out, size, guard)
                )
            return out

        if self.stream is not None:
            self.stream.begin()
        for i, b in enumerate(self.blocks):
            if self.stream is not None and i < self.stream.count:
                self.stream.acquire(i)
            q, k, v = self._rope(projection(b.qkv, self._rms(x, b.pre), True), b.bias, positions)
            kv.store(i, k, v, slots, positions)
            if stable:
                a = kv.decode(i, q, table, lengths, fixed_splits=8)
            elif row_ends is not None:
                # The rows are independent causal views of their owners'
                # tables. A suffix never sees tokens from another sequence.
                a = kv.decode(i, q, table, lengths)
            elif prefill:
                # Read the actual stored precision, including on cold prompts.
                # This prevents a warm request from silently using a different
                # attention definition from a cold request.
                k, v = kv.gather(i, table[0], prefill)
                if self.prompt_attention == "tiled":
                    from .prompt_attention import prompt_attention

                    a = prompt_attention(q, k, v)
                    self.tiled_attention_calls += 1
                else:
                    a = self._prompt_attention(q, k, v)
            else:
                a = kv.decode(i, q, table, lengths)
            x = x + projection(b.out, a.reshape(len(x), -1).contiguous(), True)
            x = x + projection(b.down, self._swiglu(projection(b.gate_up, self._rms(x, b.mid))))
            if self.stream is not None and i < self.stream.count:
                self.stream.consumed(i)
        if guard is not None and guard.item():
            # A failed chunk only touched the unpublished private suffix.
            # Rewrite it in full, with FP32 partial sums, before publication.
            self.precision_retries += 1
            return self.forward(
                original,
                positions,
                slots,
                table,
                lengths,
                kv,
                prefill=prefill,
                all_logits=all_logits,
                skip_head=skip_head,
                row_ends=row_ends,
                _strict_retry=True,
            )
        if skip_head:
            return None
        if row_ends is not None and not all_logits:
            x = x.index_select(0, row_ends)
        elif prefill and not all_logits:
            x = x[-1:]
        normalized = self._rms(x, self.norm)
        if _capture_screen:
            if self.head_type == "windowed":
                return normalized
            return self.head.screen(normalized)
        return self.head(normalized)

    @staticmethod
    def _prompt_attention(q, k, v):
        length, n = k.size(0), q.size(0)
        repeat = q.size(1) // k.size(1)

        # Use a common path on Windows and Linux. Some PyTorch builds lack
        # flash SDPA with GQA. Cap temporary score tensors via chunked prefill.
        def heads(x):
            return x.transpose(0, 1).unsqueeze(0)

        if n == length:
            mask = None
        else:
            cols = torch.arange(length, device=q.device)
            mask = cols[None, :] <= cols[length - n :, None]
        attn = F.scaled_dot_product_attention(
            heads(q),
            heads(k.repeat_interleave(repeat, dim=1)),
            heads(v.repeat_interleave(repeat, dim=1)),
            attn_mask=mask,
            is_causal=(mask is None),
        )
        return attn[0].transpose(0, 1).contiguous()
