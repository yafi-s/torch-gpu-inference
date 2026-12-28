"""Collect completed matched-stack groups, preserving all raw measurements."""

import argparse
import json
import re
import shutil
from pathlib import Path

from .direct_stats import require, summarize


def collect(root, out, logs, label, recoveries=()):
    size = label.split("-")[0]
    engines = ["vllm", "control", "torch"] if size == "7b" else ["vllm", "torch"]
    meta = []
    partial = []
    pending = []
    for i in range(3, 6):
        for tag in engines:
            expected = f"direct-{label}-{tag}-{i}.json"
            candidates = [root / expected] + [
                root / f"direct-{size}-{name}-{tag}-{i}.json" for name in recoveries
            ]
            valid = []
            for f in candidates:
                if not f.is_file():
                    continue
                trial = json.loads(f.read_text(encoding="utf8"))
                if trial.get("finished"):
                    valid.append(f)
                else:
                    partial.append(f)
            require(len(valid) == 1, f"expected one complete run for {tag} launch {i}")
            pending.append((tag, i, valid[0], out / expected))
    for tag, i, src, dst in pending:
        if dst.exists():
            require(dst.read_bytes() == src.read_bytes(), "previous run differs")
        else:
            shutil.copyfile(src, dst)
        raw = json.loads(dst.read_text())
        require(raw["finished"], "incomplete")
        if tag == "vllm":
            lines = (
                (logs / f"{src.stem}.log").read_text(encoding="utf8", errors="replace").splitlines()
            )
            terms = (
                "Chunked prefill is enabled",
                "Using Transformers modeling backend",
                "Using FlashAttention version",
                "MarlinLinearKernel",
                "| FLASH_ATTN ",
                "Model loading took",
                "GPU KV cache size:",
                "Graph capturing finished",
                "Starting torch.compile",
                "Dynamo bytecode transform time",
                "torch.compile and initial profiling",
                "Reusing cached compile",
                "Using AOT-compiled function",
            )
            selected = [
                re.sub(r"^\(MainProcess pid=\d+\) ", "", x.strip())
                for x in lines
                if any(k in x for k in terms) and ":\\" not in x and len(x) < 500
            ]
            require(any("Using FlashAttention version 2" in x for x in selected), "backend missing")
            if size == "7b":
                require(any("MarlinLinearKernel" in x for x in selected), "no Marlin")
            require(any("Graph capturing finished" in x for x in selected), "graph not captured")
        else:
            selected = []
        mem = [
            list(map(float, x.split())) for x in (logs / f"{src.stem}.mem").read_text().splitlines()
        ]
        meta.append(
            {
                "engine": tag,
                "round": i,
                "load_evidence": selected,
                "min_system_commit_headroom_mib": min(r[1] for r in mem),
                "peak_device_used_including_load_mib": max(r[4] for r in mem),
            }
        )
        if src.name != dst.name:
            meta[-1]["resumed_from"] = src.name
    summary = summarize(out, label, engines, range(3, 6))
    dest = out / f"matched-{size}.json"
    result = {"label": label, "processes": meta, "summary": summary}
    if partial:
        result["interrupted"] = [p.name for p in partial]
        excluded = out / "incomplete"
        excluded.mkdir(exist_ok=True)
        for f in partial:
            if not (excluded / f.name).exists():
                shutil.copyfile(f, excluded / f.name)
    if dest.exists():
        require(json.loads(dest.read_text()) == result, "would replace prior summary")
    else:
        dest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    for row in summary:
        print(
            "{engine:>7} {batch} x {length:<4} {out_tps:7.2f} t/s   ratio {ratio:.3f}   {wins} wins, exact {identical}/{requests}".format(
                **row
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=Path, required=True)
    p.add_argument("--logs", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("evidence/direct"))
    p.add_argument("--label", required=True)
    p.add_argument("--recoveries", nargs="*", default=[])
    a = p.parse_args()
    collect(a.trials, a.out, a.logs, a.label, a.recoveries)
