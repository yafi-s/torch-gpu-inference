"""Matched, pretokenized, single-worker serving trials. See docs/DIRECT_PROTOCOL.md."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import struct
import subprocess
import time
from pathlib import Path

SHAPES = [(1, 128), (1, 512), (1, 2048), (4, 512), (8, 128)]
VAL = "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"


def pack(ids):
    return struct.pack(f"<{len(ids)}I", *ids)


def digest(ids):
    return hashlib.sha256(pack(ids)).hexdigest()


def make_inputs(model, corpus, out):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    with corpus.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != VAL:
            raise ValueError("unexpected validation file")
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    text = "\n\n".join(pq.read_table(corpus, use_threads=False)["text"].to_pylist())
    ids = tok.encode(text, add_special_tokens=False).ids
    out.write_text(json.dumps({"source": VAL, "tokens": ids}), encoding="utf8")
    print(len(ids), "tokens", digest(ids))


def requests(tokens, batch, length, run, rep):
    rng = random.Random(f"orchid:{run}/{rep}/{batch}/{length}")
    starts = rng.sample(range(len(tokens) - length), batch)
    return [tokens[i : i + length] for i in starts]


class TorchEngine:
    def __init__(self, args, *, traffic=False):
        import torch

        from torch_gpu.engine import Engine
        from torch_gpu.model import Model
        from torch_gpu.runner import Runner

        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        strict = args.engine in ("control", "bounded")
        model = Model(
            args.model,
            args.context,
            "bounded" if args.engine == "bounded" else "fp16" if strict else args.head,
            prefill_math="fp32" if strict else args.math,
            prompt_attention="tiled" if traffic else "sdpa",
        )
        torch.cuda.empty_cache()
        runner = Runner(
            model,
            pages=args.context // 16,
            page_size=16,
            dtype="fp16" if strict else args.kv,
            max_batch=8,
        )
        runner.warmup([1, 2, 4, 8], long_context=True)
        self.engine = Engine(
            runner,
            sharing=traffic,
            chunk=512,
            pack_prompts=args.pack,
            policy="fifo" if traffic else "adaptive",
        )
        self.settings = {
            "kv": runner.kv.dtype,
            "head": model.head_type,
            "prefill_math": model.prefill_math,
            "paged_kv_bytes": runner.kv.nbytes,
            "device_weights": model.weight_bytes,
            "host_head_bytes": getattr(model.head, "host_nbytes", 0),
            "host_embedding_bytes": model.embed.nbytes if not model.embed.is_cuda else 0,
            "graph_buckets": sorted(runner.captures),
            "packed": args.pack,
            "max_model_len": args.context,
        }
        if traffic:
            self.settings.update(
                sharing=True,
                policy=self.engine.controller.policy,
                prompt_attention=model.prompt_attention,
                reservation=self.engine.reservation,
                page_size=runner.page_size,
                physical_pages=runner.pages,
            )

    def execute(self, prompts, count):
        e = self.engine
        started = time.perf_counter()
        rows = [e.submit(ids, count, ignore_eos=True, submitted=started) for ids in prompts]
        e.run()
        stop = time.perf_counter()
        return started, stop, [r.output for r in rows], [r.token_times for r in rows]

    def close(self):
        self.settings["precision_retries"] = self.engine.runner.model.precision_retries
        self.settings["packed_prompts"] = self.engine.count["packed_prompts"]
        self.engine.close()
        self.engine.runner.model.close()


class VllmEngine:
    def __init__(self, args, *, traffic=False):
        import vllm
        from vllm import LLM, SamplingParams
        from vllm.inputs.engine import tokens_input
        from vllm.sampling_params import RequestOutputKind

        self.tokens_input = tokens_input
        self.params = SamplingParams(
            temperature=0,
            max_tokens=args.tokens,
            ignore_eos=True,
            detokenize=False,
            output_kind=RequestOutputKind.DELTA,
        )
        self.counter = 0
        options = dict(
            trust_remote_code=False,
            dtype="float16",
            max_model_len=args.context,
            skip_tokenizer_init=True,
            max_num_seqs=8,
            max_num_batched_tokens=512,
            enable_prefix_caching=False,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.80,
            kv_cache_memory_bytes=((args.context // 16) if "7B" in args.model.name else 96) * 2**20,
            disable_log_stats=True,
            seed=11,
            compilation_config={
                "mode": 0,
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": [1, 2, 4, 8],
            },
        )
        if traffic:
            options.update(
                enable_prefix_caching=True,
                block_size=16,
                # One of the port's blocks is reserved as the null entry.
                kv_cache_memory_bytes=161 * 16 * 57344,
                scheduling_policy="fcfs",
            )
        if args.compiled:
            options["compilation_config"]["mode"] = 3
        if os.name == "nt" and args.pread:
            # Same safetensors API and tensors. The loading-only shim avoids
            # Windows COW mappings. Restore before warmup or timing.
            import contextlib

            import torch
            from vllm.model_executor.model_loader import weight_utils

            original = weight_utils.safe_open

            @contextlib.contextmanager
            def streamed_open(*a, **kw):
                # Only changes transient memory use during untimed loading.
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                with original(*a, backend="pread", **kw) as weights:
                    if args.map_vocab:
                        from .vllm_loader import ImmutableVocab

                        yield ImmutableVocab(Path(a[0]), weights)
                    else:
                        yield weights
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

            weight_utils.safe_open = streamed_open
            try:
                from .vllm_loader import loader

                with loader(args.tile_loader) as adaptation:
                    self.llm = LLM(model=str(args.model.resolve()), **options)
            finally:
                weight_utils.safe_open = original
        else:
            adaptation = {}
            self.llm = LLM(model=str(args.model.resolve()), **options)
        self.settings = {
            "vllm": vllm.__version__,
            "loader_pread": args.pread,
            "map_vocab_during_load": args.map_vocab,
            **adaptation,
            **options,
        }
        self.engine = self.llm.llm_engine
        if traffic:
            cfg = self.engine.vllm_config.cache_config
            self.settings.update(
                page_size=cfg.block_size,
                total_blocks=cfg.num_gpu_blocks,
                null_blocks=1,
                physical_pages=cfg.num_gpu_blocks - 1,
            )

    def execute(self, prompts, count):
        engine = self.engine
        self.counter += 1
        ids = [f"v{self.counter}_{i}" for i in range(len(prompts))]
        indices = {key: i for i, key in enumerate(ids)}
        results = [[] for _ in ids]
        times = [[] for _ in ids]
        started = time.perf_counter()
        for key, prompt in zip(ids, prompts):
            engine.add_request(key, self.tokens_input(prompt), self.params)
        while engine.has_unfinished_requests():
            step = engine.step()
            now = time.perf_counter()
            for output in step:
                if not output.outputs:
                    continue
                i = indices[output.request_id]
                values = output.outputs[0].token_ids
                times[i].extend([now] * len(values))
                results[i].extend(values)
        stop = time.perf_counter()
        return started, stop, results, times

    def close(self):
        shutdown = getattr(self.engine, "shutdown", None)
        if shutdown:
            shutdown()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--engine", choices=["prepare", "torch", "vllm", "control", "bounded"], required=True
    )
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--corpus", type=Path)
    p.add_argument("--run", type=int, default=0)
    p.add_argument("--tokens", type=int, default=96)
    p.add_argument("--per-shape", type=int, default=4)
    p.add_argument("--math", default="fp16_64")
    p.add_argument("--head", default="auto")
    p.add_argument("--kv", default="int8")
    p.add_argument("--compiled", action="store_true")
    p.add_argument("--context", type=int, choices=[2560, 4096], default=4096)
    p.add_argument(
        "--map-vocab",
        action="store_true",
        help="read-only host mapping for FP16 vocabulary staging",
    )
    p.add_argument("--pack", action="store_true")
    p.add_argument("--pread", action="store_true")
    p.add_argument(
        "--tile-loader",
        action="store_true",
        help="cap transient AWQ loader scratch, requires --pread",
    )
    args = p.parse_args()
    if args.engine == "prepare":
        if args.inputs.exists():
            raise FileExistsError(args.inputs)
        make_inputs(args.model, args.corpus, args.inputs)
        return
    if args.out is None or args.out.exists():
        p.error("fresh --out path required")
    import psutil
    import pynvml as nv
    import torch

    args.out.parent.mkdir(parents=True, exist_ok=True)
    nv.nvmlInit()
    gpu = nv.nvmlDeviceGetHandleByIndex(0)
    torch.set_num_threads(2)
    source = json.loads(args.inputs.read_text(encoding="utf8"))
    if source["source"] != VAL:
        raise ValueError("incorrect validation manifest")
    rows = []
    rec = {
        "engine": args.engine,
        "round": args.run,
        "version": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "model": args.model.name,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "cuda": torch.version.cuda,
        "gpu": nv.nvmlDeviceGetName(gpu),
        "driver": nv.nvmlSystemGetDriverVersion(),
        "source_tokens": digest(source["tokens"]),
        "requested_output": args.tokens,
        "affinity": psutil.Process().cpu_affinity(),
        "trials": rows,
    }
    print(args.engine, rec["gpu"], rec["torch"], rec["affinity"], flush=True)
    started = time.perf_counter()
    engine = VllmEngine(args) if args.engine == "vllm" else TorchEngine(args)
    rec["loaded_s"] = time.perf_counter() - started
    rec["settings"] = engine.settings
    import gc

    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    for i in range(-1, args.per_shape):
        order = SHAPES.copy()
        if (i + args.run) % 2:
            order.reverse()
        for b, n in order:
            prompts = requests(source["tokens"], b, n, args.run, i)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0, t1, ids, stamps = engine.execute(prompts, args.tokens)
            torch.cuda.synchronize()
            if not all(len(row) == args.tokens for row in ids) or len(ids) != b:
                raise RuntimeError(f"short trial {b} {n} {[len(row) for row in ids]}")
            latencies = [(s[0] - t0) * 1000 for s in stamps]
            rates = [(len(s) - 1) / (s[-1] - s[0]) for s in stamps]
            trial = {
                "repeat": i,
                "batch": b,
                "length": n,
                "input_hashes": [digest(p) for p in prompts],
                "tokens": sum(map(len, ids)),
                "elapsed_ms": 1000 * (t1 - t0),
                "ttft_ms": latencies,
                "row_tps": rates,
                "output_tps": b * args.tokens / (t1 - t0),
                "token_ids": ids,
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                "gpu_used_mib": nv.nvmlDeviceGetMemoryInfo(gpu).used / 2**20,
                "temperature": nv.nvmlDeviceGetTemperature(gpu, nv.NVML_TEMPERATURE_GPU),
                "clock_mhz": nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_GRAPHICS),
            }
            rows.append(trial)
            args.out.write_text(
                json.dumps(rec, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf8"
            )
            print(
                f"{i} {b}x{n}: total {trial['output_tps']:.2f} t/s, first {min(latencies):.2f}–{max(latencies):.2f} ms",
                flush=True,
            )
    engine.close()
    rec["finished"] = True
    args.out.write_text(
        json.dumps(rec, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf8"
    )
    nv.nvmlShutdown()


if __name__ == "__main__":
    main()
