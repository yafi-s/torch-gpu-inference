"""Verify weight slot reuse, transfer accounting and larger-model generation."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import torch

from torch_gpu.engine import Engine
from torch_gpu.model import Model
from torch_gpu.runner import Runner

QUESTIONS = [
    "What is the capital of Japan? Give only the city.",
    "What is 37 + 58? Return the number and nothing else.",
    "Which planet is known as the Red Planet? Give only the name.",
    "In Python, write a single assignment that assigns 12 to a variable called size.",
]


def tensor_digest(t):
    return hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scratch", type=Path)
    p.add_argument("--resident", type=int)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--teacher", type=Path)
    p.add_argument("--compare", type=Path)
    p.add_argument("--kv", default="int8")
    p.add_argument("--head", choices=["gather", "windowed"], default="gather")
    p.add_argument("--compact-metadata", action="store_true")
    p.add_argument(
        "--graphs",
        action="store_true",
        help="capture through the shortlist on fully resident models",
    )
    p.add_argument("--pages", type=int, default=64, choices=(48, 64))
    a = p.parse_args()
    if a.repeats < 1 or not __debug__:
        raise ValueError("run at least once with Python assertions enabled")
    if a.out.exists():
        raise FileExistsError(a.out)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    start = time.perf_counter()
    model = Model(
        a.model,
        512,
        a.head,
        resident_layers=a.resident,
        scratch=a.scratch,
        compact_metadata=a.compact_metadata,
    )
    torch.cuda.empty_cache()
    r = Runner(model, a.pages, 16, a.kv, max_batch=4, graphs=a.graphs)
    if r.graphs != a.graphs:
        raise ValueError("graph mode requires a resident model")
    stream = model.stream
    record = {
        "version": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "model": a.model.name,
        "kv": a.kv,
        "head": model.head_type,
        "compact_metadata": model.compact_metadata,
        "head_windows": model.head.stats() if model.head_type == "windowed" else None,
        "prefill": model.prefill_math,
        "weights_mib": model.weight_bytes / 2**20,
        "cache_mib": r.kv.nbytes / 2**20,
        "resident": model.cfg.layers - (stream.count if stream else 0),
        "layers": model.cfg.layers,
        "graphs": r.graphs,
        "pages": a.pages,
        "gpu_free_after_load_mib": torch.cuda.mem_get_info()[0] / 2**20,
        "load_s": time.perf_counter() - start,
        "load_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "stream_layout": stream.stats() if stream else None,
        "trials": [],
    }
    print("weights ready", record["weights_mib"], record["load_s"], flush=True)

    def write():
        a.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")

    try:
        # Cold first-use and cyclic reuse of all slots must both return the
        # same logits. Test ragged batches before generating any free text.
        prompt = model.codec.chat([{"role": "user", "content": "Name one large ocean."}])
        tables = [list(range(k * 12, k * 12 + 12)) for k in range(4)]
        digests = []
        for _ in range(2):
            checks = []
            for i, t in enumerate(tables):
                checks.append(tensor_digest(r.prefill(prompt + [105] * i, 0, t)))
            inputs = [99, 122, 421, 1239]
            for pos in range(len(prompt), len(prompt) + 3):
                checks.append(tensor_digest(r.decode(inputs, [pos + i for i in range(4)], tables)))
            digests.append(checks)
        assert digests[0] == digests[1], "weight traffic changed repeated logits"
        record["repeated_logits"] = digests
        if a.compare:
            original = json.loads(a.compare.read_text(encoding="utf8"))
            assert original["model"] == a.model.name and original["kv"] == a.kv
            assert original["repeated_logits"] == digests
            record["compared_with"] = a.compare.name
            record["reference_resident"] = original["resident"]
            record["same_logits"] = True

        e = Engine(r, pack_prompts=True, sharing=False, chunk=512, policy="fifo")
        try:
            jobs = [
                e.submit(model.codec.chat([{"role": "user", "content": question}]), 48)
                for question in QUESTIONS
            ]
            e.run()
            record["checks"] = [
                {
                    "request": question,
                    "output": model.codec.decode(job.output),
                    "tokens": job.output,
                    "reason": job.reason,
                }
                for question, job in zip(QUESTIONS, jobs, strict=True)
            ]
            if a.compare:
                assert original["checks"] == record["checks"]
            print([c["output"][:60] for c in record["checks"]], flush=True)
            write()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            # Raw continuation with an exact output budget, no lookup drafts.
            raw = "Here are some numbered lines of text. " + "\n".join(
                f"{i}. The shelf contains {i * 3} green candles." for i in range(1, 40)
            )
            tokens = model.codec.encode(raw)
            for b in (1, 4):
                for trial in range(a.repeats):
                    prompts = [tokens[i * 7 : i * 7 + 128] for i in range(b)]
                    before = stream.stats()["h2d_projection_bytes"] if stream else 0
                    head_before = (
                        model.head.stats()["uploaded"] if model.head_type == "windowed" else 0
                    )
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    started = time.perf_counter()
                    rows = [e.submit(t, 16, ignore_eos=True, submitted=started) for t in prompts]
                    e.run()
                    elapsed = time.perf_counter() - started
                    moved = (stream.stats()["h2d_projection_bytes"] - before) if stream else 0
                    assert all(len(job.output) == 16 and job.reused == 0 for job in rows)
                    record["trials"].append(
                        {
                            "batch": b,
                            "index": trial,
                            "prompt": 128,
                            "output": 16,
                            "ids": [job.output for job in rows],
                            "prompt_sha256": [
                                hashlib.sha256(json.dumps(t).encode()).hexdigest() for t in prompts
                            ],
                            "packed_prompts": e.count["packed_prompts"],
                            "ttft_ms": [job.ttft_ms for job in rows],
                            "seconds": elapsed,
                            "total_tps": b * 16 / elapsed,
                            "decode_tps": b
                            * 15
                            / (
                                max(j.token_times[-1] for j in rows)
                                - min(j.token_times[0] for j in rows)
                            ),
                            "projection_upload_bytes": moved,
                            "vocabulary_upload_bytes": model.head.stats()["uploaded"] - head_before
                            if model.head_type == "windowed"
                            else 0,
                            "allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                            "reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                            "gpu_free_mib": torch.cuda.mem_get_info()[0] / 2**20,
                        }
                    )
                    if a.compare:
                        idx = len(record["trials"]) - 1
                        assert original["trials"][idx]["ids"] == record["trials"][idx]["ids"]
                    print(
                        b,
                        trial,
                        "t/s",
                        round(b * 16 / elapsed, 2),
                        "GiB",
                        round(moved / 2**30, 2),
                        flush=True,
                    )
                    write()
        finally:
            e.close()

        if a.teacher:
            import numpy as np

            from .quality import score

            logits = np.load(a.teacher / "logits.npy", mmap_mode="r")
            windows = np.load(a.teacher / "windows.npy")
            meta = json.loads((a.teacher / "reference.json").read_text())
            assert meta["model"] == a.model.name
            assert meta["windows_sha256"] == hashlib.sha256(windows.tobytes()).hexdigest()
            record["teacher"] = meta
            record["quality"] = score(model, windows, logits, a.kv, 8, block=16)
            print("teacher-forced", record["quality"]["prefill"], flush=True)
        record.update(
            stream_end=stream.stats() if stream else None,
            graph_replays=r.graph_replays,
            graph_buckets=sorted(r.captures),
            head_end=model.head.stats() if model.head_type == "windowed" else None,
            complete=True,
            retries=model.precision_retries,
        )
        write()
    finally:
        model.close()


if __name__ == "__main__":
    main()
