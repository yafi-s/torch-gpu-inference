"""Local entry point. Inference never accesses the network except for localhost HTTP."""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from .engine import Engine
from .model import PREFILL_MODES, Model
from .runner import Runner


def add_runtime_args(parser):
    parser.add_argument(
        "--model", type=Path, required=True, help="local Qwen2.5 checkpoint directory"
    )
    parser.add_argument("--kv", choices=["fp16", "int8", "int4", "mixed"], default="int8")
    parser.add_argument(
        "--fit",
        action="store_true",
        help="choose resident block count and automatic head from current memory",
    )
    parser.add_argument(
        "--vocab-source",
        choices=["pinned", "checkpoint"],
        default="pinned",
        help="copy FP16 retry rows into pinned memory or register the local checkpoint read-only",
    )
    parser.add_argument("--kv-mib", type=int, help="KV payload budget for calibrated mixed storage")
    parser.add_argument(
        "--head",
        choices=["auto", "fp16", "int4", "refine", "gather", "bounded", "windowed"],
        default="auto",
    )
    parser.add_argument(
        "--compact-metadata",
        action="store_true",
        help="store AWQ scale and zero point in 20 bits (implicit with windowed)",
    )
    parser.add_argument(
        "--resident-layers", type=int, help="keep this many AWQ projection blocks on the GPU"
    )
    parser.add_argument(
        "--scratch", type=Path, help="temporary streamed projection backing directory"
    )
    parser.add_argument("--prefill-math", choices=PREFILL_MODES, default="fp16_64")
    parser.add_argument(
        "--prompt-attention",
        choices=["sdpa", "tiled"],
        default="sdpa",
        help="CUDA tiles avoid repeating KV and building a full suffix mask on 7B",
    )
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--pages", type=int, default=256)
    parser.add_argument("--page-size", type=int, choices=[16, 32], default=16)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument(
        "--pack-prompts", action="store_true", help="jointly prefill disjoint queued suffixes"
    )
    parser.add_argument(
        "--lookahead", type=int, default=0, help="greedy suffix draft width, less than --batch"
    )
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--max-output", type=int, default=512)
    parser.add_argument("--policy", choices=["adaptive", "fifo", "prefix"], default="adaptive")
    parser.add_argument(
        "--reservation",
        choices=["full", "elastic", "adaptive"],
        default="full",
        help="reserve all output pages, grow incrementally, or estimate by tenant",
    )
    parser.add_argument("--no-sharing", action="store_true")
    parser.add_argument(
        "--host-mib", type=int, default=0, help="optional power-of-two pinned host KV archive"
    )
    parser.add_argument("--host-mode", choices=["always", "adaptive"], default="adaptive")
    parser.add_argument("--eager", action="store_true", help="disable CUDA graph replay")
    parser.add_argument("--warm", action="store_true", help="prime graph buckets before startup")


def build_engine(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA-enabled PyTorch and an NVIDIA GPU are required")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    if not 1 <= args.pages <= 131072:
        raise ValueError("invalid page count")
    fit = None
    if args.fit:
        from .capacity import plan_runtime

        selected, fit = plan_runtime(args)
        args.resident_layers = selected.resident_layers
        args.head = selected.head
        args.compact_metadata = selected.compact_metadata
    start = time.perf_counter()
    model = Model(
        args.model,
        args.context,
        args.head,
        prefill_math=args.prefill_math,
        prompt_attention=args.prompt_attention,
        vocab_source=args.vocab_source,
        compact_metadata=args.compact_metadata,
        resident_layers=args.resident_layers,
        scratch=args.scratch,
    )
    torch.cuda.empty_cache()
    if args.kv == "mixed":
        from .precision import LayerPlan

        layout = LayerPlan.calibrated(model, args.pages, args.page_size, args.kv_mib)
    else:
        if args.kv_mib is not None:
            raise ValueError("--kv-mib requires --kv mixed")
        layout = args.kv
    runner = Runner(model, args.pages, args.page_size, layout, args.batch, not args.eager)
    if fit is not None:
        if (
            runner.kv.nbytes != selected.kv
            or model.weight_bytes != selected.weights
            or model.trig.nbytes != selected.rotary
        ):
            model.close()
            raise RuntimeError("model layout differs from the memory plan")
    if args.warm:
        runner.warmup(sorted({1, 2, 4, 8, args.batch}))
    engine = Engine(
        runner,
        policy=args.policy,
        chunk=args.chunk,
        max_output=args.max_output,
        sharing=not args.no_sharing,
        host_mib=args.host_mib,
        host_mode=args.host_mode,
        lookahead=args.lookahead,
        pack_prompts=args.pack_prompts,
        reservation=args.reservation,
    )
    print(
        json.dumps(
            {
                "model": str(model.path.name),
                "gpu": torch.cuda.get_device_name(),
                "head": model.head_type,
                "compact_metadata": model.compact_metadata,
                "vocabulary_windows": model.head.stats() if model.head_type == "windowed" else None,
                "vocab_source": getattr(model.head, "vocab_source", None),
                "prefill_math": model.prefill_math,
                "prompt_attention": model.prompt_attention,
                "gpu_weights_mib": round(model.weight_bytes / 2**20, 2),
                "fitted": fit is not None,
                "streamed_weights": model.stream.stats() if model.stream else None,
                "graph_replay": runner.graphs,
                "reservation": engine.reservation,
                "pinned_head_mib": round(getattr(model.head, "host_nbytes", 0) / 2**20, 2),
                "kv_mib": round(runner.kv.nbytes / 2**20, 2),
                "kv_layout": str(layout),
                "startup_s": round(time.perf_counter() - start, 3),
                "effective_context": runner.max_context,
                "batch": runner.max_batch,
            }
        ),
        file=sys.stderr,
        flush=True,
    )
    return engine


def main():
    p = argparse.ArgumentParser(description="Torch GPU Inference")
    sub = p.add_subparsers(dest="action", required=True)
    plan = sub.add_parser(
        "plan", help="estimate placement from local config without loading weights"
    )
    add_runtime_args(plan)
    sub.add_parser("doctor", help="test Rust, CUDA kernels and model-free numerical checks offline")
    serve = sub.add_parser("serve", help="local dashboard and OpenAI-compatible endpoints")
    add_runtime_args(serve)
    serve.add_argument("--port", type=int, default=8123)
    serve.add_argument(
        "--browser", action="store_true", help="open the local console after startup"
    )
    gen = sub.add_parser("generate", help="single prompt inference, then exit")
    add_runtime_args(gen)
    gen.add_argument("text")
    gen.add_argument("--raw", action="store_true")
    gen.add_argument("--tokens", type=int, default=64)
    gen.add_argument("--temperature", type=float, default=0.0)
    gen.add_argument("--seed", type=int, default=99)
    args = p.parse_args()
    if args.action == "plan":
        from .capacity import plan_runtime

        _, report = plan_runtime(args)
        print(json.dumps(report, indent=2))
        return
    if args.action == "doctor":
        from .doctor import inspect_runtime

        print(json.dumps(inspect_runtime(), indent=2))
        return
    if args.action == "serve":
        import uvicorn

        from .http_api import create_app
        from .service import Service

        if not 1024 <= args.port <= 65535:
            p.error("port must be in [1024,65535]")
        import socket

        with socket.socket() as check_port:
            try:
                check_port.bind(("127.0.0.1", args.port))
            except OSError:
                p.error(f"port {args.port} unavailable, use --port to select a free one")
        service = Service(lambda: build_engine(args))
        try:
            app = create_app(service)
            if args.browser:
                import asyncio
                import webbrowser

                async def launch_dashboard():
                    loop = asyncio.get_running_loop()
                    url = f"http://127.0.0.1:{args.port}/"
                    loop.call_later(0.35, lambda: loop.run_in_executor(None, webbrowser.open, url))

                app.add_event_handler("startup", launch_dashboard)
            uvicorn.run(
                app,
                host="127.0.0.1",
                port=args.port,
                workers=1,
                proxy_headers=False,
                access_log=False,
                timeout_graceful_shutdown=5,
            )
        finally:
            service.close()
    else:
        with torch.inference_mode():
            e = build_engine(args)
            try:
                ids = (
                    e.codec.encode(args.text)
                    if args.raw
                    else e.codec.chat([dict(role="user", content=args.text)])
                )
                r = e.submit(ids, args.tokens, temperature=args.temperature, seed=args.seed)
                e.run()
                print(e.codec.decode(r.output))
                print(json.dumps(e.snapshot()["stats"]), file=sys.stderr)
            finally:
                e.close()
                e.runner.model.close()


if __name__ == "__main__":
    main()
