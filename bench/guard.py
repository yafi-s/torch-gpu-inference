"""Monitor a local experiment and stop its child processes on resource pressure.

Use in a fresh output folder. The monitor never raises the host's memory limit,
changes power settings, changes clocks or terminates another user's workload.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from torch_gpu.capacity import MIB, available_commit


def reason(elapsed, temperature, free_gpu, commit, options):
    if elapsed >= options.seconds:
        return "time limit"
    if temperature >= options.max_temp:
        return "temperature threshold"
    if free_gpu < options.min_device_mib:
        return "device headroom"
    if commit is not None and commit < options.min_commit_mib:
        return "commit headroom"
    return None


def terminate(proc):
    import psutil

    try:
        owned = list(reversed(proc.children(recursive=True))) + [proc]
    except psutil.NoSuchProcess:
        return
    for child in owned:
        try:
            child.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(owned, timeout=5)
    for child in alive:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(alive, timeout=5)


def run(a):
    import psutil
    import pynvml as nv

    a.out.mkdir(parents=True, exist_ok=False)
    owner = psutil.Process()
    cpus = owner.cpu_affinity() if hasattr(owner, "cpu_affinity") else []
    nv.nvmlInit()
    try:
        device = nv.nvmlDeviceGetHandleByIndex(a.device)
        started = time.monotonic()

        def sample():
            mem = nv.nvmlDeviceGetMemoryInfo(device)
            virtual = available_commit()
            return (
                round(time.monotonic() - started, 4),
                nv.nvmlDeviceGetTemperature(device, nv.NVML_TEMPERATURE_GPU),
                int(mem.free // MIB),
                None if virtual is None else int(virtual // MIB),
            )

        with (
            (a.out / "usage.csv").open("x", encoding="utf8", newline="") as log,
            (a.out / "output.log").open("xb") as output,
        ):
            writer = csv.writer(log)
            writer.writerow(["elapsed_s", "temperature_c", "free_gpu_mib", "free_commit_mib"])
            row = sample()
            while row[1] > a.cool_to and row[0] < a.seconds:
                writer.writerow(row)
                log.flush()
                time.sleep(2)
                row = sample()
            writer.writerow(row)
            cause = reason(*row, a)
            status = 2
            if cause is None:
                cmd = [sys.executable, "-u", "-m", a.module, *a.arguments]
                kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
                p = psutil.Popen(
                    cmd, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, **kwargs
                )
                try:
                    if cpus and not set(p.cpu_affinity()).issubset(cpus):
                        cause = "child affinity widened"
                    while p.poll() is None and cause is None:
                        row = sample()
                        writer.writerow(row)
                        log.flush()
                        cause = reason(*row, a)
                        if cause is None:
                            time.sleep(0.1)
                finally:
                    if p.poll() is None:
                        terminate(p)
                    status = p.wait(timeout=10)
        report = {
            "affinity": cpus,
            "module": a.module,
            "gpu_index": a.device,
            "exit_code": status,
            "stop_reason": cause,
            "seconds": time.monotonic() - started,
            "commit_check": os.name == "nt",
            "thresholds": {
                key: getattr(a, key)
                for key in ["seconds", "min_commit_mib", "min_device_mib", "max_temp", "cool_to"]
            },
        }
        (a.out / "run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        print(json.dumps(report, indent=2))
        return 2 if cause else status
    finally:
        nv.nvmlShutdown()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", type=int, default=0, help="physical NVML index")
    p.add_argument("--seconds", type=int, default=900)
    p.add_argument("--min-commit-mib", type=int, default=740)
    p.add_argument("--min-device-mib", type=int, default=480)
    p.add_argument("--max-temp", type=int, default=86)
    p.add_argument("--cool-to", type=int, default=69)
    p.add_argument("module", help="torch_gpu or a local bench module")
    p.add_argument("arguments", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if not (
        a.module == "torch_gpu"
        or (
            a.module.startswith("bench.")
            and a.module[6:].isidentifier()
            and a.module != "bench.guard"
        )
    ):
        p.error("specify torch_gpu or a single local benchmark module")
    if min(a.seconds, a.min_commit_mib, a.min_device_mib) <= 0 or not 0 < a.cool_to < a.max_temp:
        p.error("invalid monitoring limits")
    raise SystemExit(run(a))


if __name__ == "__main__":
    main()
