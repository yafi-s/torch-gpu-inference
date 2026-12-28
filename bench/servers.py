"""Launch a temporary loopback server. Always reap only the child we started."""

import os
import secrets
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
import psutil


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def launch(command, log, *, timeout=120):
    number = port()
    argv = [str(x).replace("{port}", str(number)) for x in command]
    headers = {}
    if "llama-server" in Path(argv[0]).name:
        token = secrets.token_hex(24)
        argv.extend(["--api-key", token])
        headers["Authorization"] = "Bearer " + token
    path = Path(log)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as file:
        kwargs = (
            {"creationflags": subprocess.CREATE_NO_WINDOW}
            if os.name == "nt"
            else {"start_new_session": True}
        )
        proc = subprocess.Popen(
            argv, stdin=subprocess.DEVNULL, stdout=file, stderr=subprocess.STDOUT, **kwargs
        )
        child = psutil.Process(proc.pid)
        try:
            deadline = time.monotonic() + timeout
            address = f"http://127.0.0.1:{number}"
            with httpx.Client(
                base_url=address, headers=headers, timeout=timeout, trust_env=False
            ) as client:
                while True:
                    if proc.poll() is not None:
                        raise RuntimeError(f"process exited {proc.returncode}, inspect {path}")
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"startup timeout. Inspect {path}")
                    try:
                        if client.get("/health", timeout=2).status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(0.12)
                if hasattr(child, "cpu_affinity"):
                    allowed = set(psutil.Process().cpu_affinity())
                    if any(
                        not set(p.cpu_affinity()) <= allowed
                        for p in [child, *child.children(recursive=True)]
                    ):
                        raise RuntimeError("child affinity widened")
                yield client
        finally:
            if proc.poll() is None:
                targets = list(reversed(child.children(recursive=True))) + [child]
                for owned in targets:
                    try:
                        owned.terminate()
                    except psutil.NoSuchProcess:
                        pass
                _, alive = psutil.wait_procs(targets, timeout=8)
                for owned in alive:
                    try:
                        owned.kill()
                    except psutil.NoSuchProcess:
                        pass
                proc.wait(timeout=10)


def torch_server(
    model,
    batch=1,
    kv="int8",
    head="auto",
    sharing=False,
    pages=256,
    chunk=256,
    policy="adaptive",
    args=(),
):
    return [
        sys.executable,
        "-u",
        "-m",
        "torch_gpu",
        "serve",
        "--model",
        model,
        "--port",
        "{port}",
        "--batch",
        batch,
        "--kv",
        kv,
        "--head",
        head,
        "--pages",
        pages,
        "--context",
        4096,
        "--chunk",
        chunk,
        "--policy",
        policy,
        "--warm",
        *(() if sharing else ("--no-sharing",)),
        *args,
    ]


def llama_server(exe, gguf, batch=1, kv="f16", sharing=False, context=4096):
    mask = []
    if hasattr(psutil.Process(), "cpu_affinity"):
        bits = sum(1 << i for i in psutil.Process().cpu_affinity())
        mask = ["--cpu-mask", hex(bits), "--cpu-mask-batch", hex(bits)]
    return [
        exe,
        "--offline",
        "-m",
        gguf,
        "--host",
        "127.0.0.1",
        "--port",
        "{port}",
        "--no-webui",
        "--verbosity",
        4,
        "--threads-http",
        4,
        "-t",
        2,
        "-tb",
        2,
        "--poll",
        0,
        *mask,
        "-ngl",
        99,
        "--fit",
        "off",
        "--flash-attn",
        "on",
        "--parallel",
        batch,
        "-c",
        context,
        "-b",
        512,
        "-ub",
        512,
        "-ctk",
        kv,
        "-ctv",
        kv,
        *(["--cache-prompt"] if sharing else ["--no-cache-prompt", "-cram", 0]),
    ]
