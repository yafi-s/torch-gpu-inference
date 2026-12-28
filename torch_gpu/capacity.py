"""Payload accounting and opt-in placement for the supported Qwen checkpoints.

The tensor sizes are exact for these architectures. Free memory and space for
temporary workspace are estimates. The planner does not allocate model weights.
"""

from __future__ import annotations

import ctypes as c
import math
import os
from dataclasses import asdict, dataclass
from types import SimpleNamespace

MIB = 1 << 20


def available_commit():
    if os.name != "nt":
        return None
    info = (c.c_uint64 * 8)()
    info[0] = c.sizeof(info)
    if not c.windll.kernel32.GlobalMemoryStatusEx(c.byref(info)):
        raise OSError("unable to query Windows commit headroom")
    return int(info[4])


def cache_bytes(cfg, pages, width, kv, budget=None):
    if kv == "mixed":
        from .precision import LayerPlan

        formats = LayerPlan.calibrated(SimpleNamespace(cfg=cfg), pages, width, budget).formats
    else:
        if budget is not None:
            raise ValueError("--kv-mib requires --kv mixed")
        formats = (kv,) * cfg.layers
    per_head = {"int8": cfg.head_dim + 4, "int4": cfg.head_dim // 2 + 4, "fp16": 2 * cfg.head_dim}
    return 2 * pages * width * cfg.kv_heads * sum(per_head[f] for f in formats)


def projection_bytes(cfg, compact):
    h, i, d = cfg.hidden, cfg.intermediate, cfg.kv_heads * cfg.head_dim
    pairs = [(h + 2 * d, h), (h, h), (2 * i, h), (h, i)]
    if not cfg.awq:
        return sum(2 * n * k for n, k in pairs)
    return sum(math.ceil(n / 8) * (k // 128) * (532 if compact else 544) for n, k in pairs)


@dataclass(frozen=True)
class Placement:
    head: str
    resident_layers: int
    compact_metadata: bool
    weights: int
    kv: int
    rotary: int
    pinned: int
    scratch_file: int
    per_pass_upload: int

    @property
    def gpu_payload(self):
        return self.weights + self.kv + self.rotary

    def fits(self, *, free_gpu, free_commit, reserve_gpu, reserve_host):
        device_ok = self.gpu_payload + reserve_gpu <= free_gpu
        # WDDM may charge private device allocations to Windows commit.
        host_ok = (
            free_commit is None
            or self.gpu_payload + self.pinned + reserve_gpu + reserve_host <= free_commit
        )
        return device_ok and host_ok


def payload(cfg, *, context, kv_bytes, head, resident, compact, archive=0):
    """Return byte counts without reading or mapping a tensor."""
    if not 0 <= resident <= cfg.layers or not 1 <= context <= cfg.max_context:
        raise ValueError("invalid residency or context")
    if (
        not cfg.awq
        and (not cfg.tied or head != "fp16" or resident != cfg.layers or compact)
        or cfg.awq
        and (cfg.tied or cfg.hidden % 128 or cfg.intermediate % 128)
    ):
        raise ValueError(
            "capacity estimates cover tied 0.5B FP16 and untied 7B/14B AWQ checkpoints"
        )
    h, d, n = cfg.hidden, cfg.kv_heads * cfg.head_dim, cfg.vocab
    compact = compact or head == "windowed"
    block = projection_bytes(cfg, compact)
    streamed = cfg.layers - resident
    banks = min(2, streamed)
    body = (resident + banks) * block
    # Two norm vectors, QKV bias per block and final norm.
    body += (cfg.layers * (3 * h + 2 * d) + h) * 2
    pinned = banks * block + archive
    scratch = streamed * block
    upload = scratch if streamed > banks else 0
    original = n * h * 2
    mapped = math.ceil(original / (16 * MIB)) * 8
    q4 = math.ceil(n / 8) * (h // 128) * 544
    if head == "fp16":
        output = original
    elif head in ("int4", "refine", "gather"):
        output = q4
        if head == "refine":
            output += mapped
            pinned += original
    elif head == "bounded":
        if h % 512:
            raise ValueError("bounded scoring requires a multiple of 512 inputs")
        output = n * (h + 2 * (h // 128) + 4) + mapped
        pinned += original
    elif head == "windowed":
        output = min(2, math.ceil(n / 3072)) * min(n, 3072) * (h // 128) * 68
        scratch += q4
        pinned += output
        upload += q4
    else:
        raise ValueError("unknown head")
    return Placement(
        head,
        resident,
        compact,
        body + output,
        kv_bytes,
        4 * context * cfg.head_dim,
        pinned,
        scratch,
        upload,
    )


def choose(
    cfg,
    *,
    context,
    kv_bytes,
    head,
    compact,
    archive,
    free_gpu,
    free_commit,
    reserve_gpu,
    reserve_host,
    registered=False,
):
    """Prefer the smallest known weight-transfer cost, holding KV and caps fixed."""
    if head == "auto":
        if not cfg.awq:
            heads = ["fp16"]
        elif registered:
            heads = ["refine"]
        else:
            heads = ["refine", "gather", "windowed"]
    else:
        heads = [head]
    if registered and not set(heads) <= {"bounded", "refine"}:
        raise ValueError("direct checkpoint registration needs a mapped head")
    candidates = []
    for i, kind in enumerate(heads):
        for resident in range(cfg.layers, -1, -1) if cfg.awq else [cfg.layers]:
            plan = payload(
                cfg,
                context=context,
                kv_bytes=kv_bytes,
                head=kind,
                resident=resident,
                compact=compact or cfg.awq,
                archive=archive,
            )
            if plan.fits(
                free_gpu=free_gpu,
                free_commit=free_commit,
                reserve_gpu=reserve_gpu,
                reserve_host=reserve_host,
            ):
                candidates.append((plan.per_pass_upload, i, -resident, plan))
    if not candidates:
        raise MemoryError("no placement fits with the selected cache and memory reserves")
    return min(candidates, key=lambda x: x[:3])[3]


def plan_runtime(args):
    import torch

    from .model import Shape

    cfg = Shape.read(args.model)
    if not 1 <= args.pages <= 131072 or args.host_mib < 0:
        raise ValueError("invalid page or host allocation")
    if args.host_mib and (args.no_sharing or args.host_mib & (args.host_mib - 1)):
        raise ValueError("host allocation needs sharing and a power-of-two MiB size")
    if args.fit and args.resident_layers is not None:
        raise ValueError("choose either --fit or fixed --resident-layers")
    kv = cache_bytes(cfg, args.pages, args.page_size, args.kv, args.kv_mib)
    options = dict(
        context=args.context,
        kv_bytes=kv,
        compact=args.compact_metadata,
        archive=args.host_mib * MIB,
    )
    gpu_free, _ = torch.cuda.mem_get_info()
    available = available_commit()
    # Leave room for ordinary desktop activity and non-payload allocations.
    # The SDPA suffix path also expands each KV head to all its query heads.
    effective = min(args.context, args.pages * args.page_size)
    extra = 0
    if args.prompt_attention == "sdpa" and args.prefill_math != "stable":
        extra = 4 * effective * cfg.hidden + effective * min(args.chunk, effective)
    limits = dict(
        free_gpu=gpu_free,
        free_commit=available,
        reserve_gpu=512 * MIB + extra,
        reserve_host=1024 * MIB,
    )
    if args.fit:
        selected = choose(
            cfg, head=args.head, registered=args.vocab_source == "checkpoint", **options, **limits
        )
    else:
        resident = args.resident_layers
        if resident is None:
            resident = 24 if cfg.awq and cfg.hidden == 5120 and cfg.layers == 48 else cfg.layers
        head = args.head
        if head == "auto":
            head = ("gather" if resident < cfg.layers else "refine") if cfg.awq else "fp16"
        selected = payload(cfg, head=head, resident=resident, **options)
    report = dict(
        model=args.model.name,
        device=torch.cuda.get_device_name(),
        fitting=args.fit,
        context_limit=effective,
        shared_positions=args.pages * args.page_size,
        placement=asdict(selected),
        gpu_payload=selected.gpu_payload,
        snapshot=limits,
        estimated_fit=selected.fits(**limits),
        units="bytes",
        caveat="Payload only. Free memory and allocation overhead vary while other programs run.",
    )
    return selected, report
