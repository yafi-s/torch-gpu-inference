"""Download only public Qwen data files. Never loads model code or a user's HF credentials."""

import argparse
import hashlib
import time
from pathlib import Path

import requests

MODELS = {
    "14b": (
        "Qwen/Qwen2.5-14B-Instruct-AWQ",
        "539535859b135b0244c91f3e59816150c8056698",
        {
            "model-00001-of-00003.safetensors": "4e874dc3b1febb5b22fe74a8793066ae430d90cdbc51765d0a4eb44a82a1fbbd",
            "model-00002-of-00003.safetensors": "b3b25da74cc854cdc726956f8152f1dda8519c7bb7d4724ac12c1312463e61c8",
            "model-00003-of-00003.safetensors": "25b97bf28033ed4560387293ce76bd3dc55a22882fea005a10c137b6478dae85",
        },
    ),
    "small": (
        "Qwen/Qwen2.5-0.5B-Instruct",
        "7ae557604adf67be50417f59c2c2f167def9a775",
        {
            "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
        },
    ),
    "7b": (
        "Qwen/Qwen2.5-7B-Instruct-AWQ",
        "b25037543e9394b818fdfca67ab2a00ecc7dd641",
        {
            "model-00001-of-00002.safetensors": "4ad6e70f93823a9228931615e04b5e9293854c236fb4bd5f85e27f3b600605ad",
            "model-00002-of-00002.safetensors": "920a8cc9d3c81668f18014a69bb041ab8bab22a31640a713f90f5e7580e2f126",
        },
    ),
}


def matches(path, item):
    if not path.exists() or path.stat().st_size != item["size"]:
        return False
    with path.open("rb") as stream:
        if "lfs" in item:
            return hashlib.file_digest(stream, "sha256").hexdigest() == item["lfs"]["sha256"]
        h = hashlib.sha1(f"blob {item['size']}\0".encode())
        h.update(stream.read())
        return h.hexdigest() == item["blobId"]


def download(session, url, dest, item):
    if dest.exists():
        if matches(dest, item):
            print("verified", dest.name, flush=True)
            return
        raise ValueError(f"existing file differs at {dest}")
    part = dest.with_suffix(dest.suffix + ".partial")
    for retry in range(7):
        if matches(part, item):
            break
        try:
            start = part.stat().st_size if part.exists() else 0
            if start >= item["size"]:
                raise ValueError(f"wrong digest, preserved {part}")
            headers = {"Range": f"bytes={start}-"} if start else {}
            with session.get(url, stream=True, headers=headers, timeout=(15, 80)) as r:
                r.raise_for_status()
                mode = "wb"
                if r.status_code == 206:
                    if not r.headers["Content-Range"].startswith(f"bytes {start}-"):
                        raise ValueError("unexpected range")
                    mode = "ab"
                with part.open(mode) as out:
                    last = time.monotonic()
                    for chunk in r.iter_content(1024 * 1024):
                        if out.tell() + len(chunk) > item["size"]:
                            raise ValueError("response exceeds expected file length")
                        out.write(chunk)
                        if time.monotonic() - last > 10:
                            print(dest.name, f"{100 * out.tell() / item['size']:.1f}%", flush=True)
                            last = time.monotonic()
            if matches(part, item):
                break
        except requests.RequestException as err:
            print(
                "retry",
                dest.name,
                type(err).__name__,
                getattr(err.response, "status_code", ""),
                flush=True,
            )
            time.sleep(min(20, 2**retry))
    else:
        raise ValueError(f"download failed for {dest}")
    part.rename(dest)
    print("verified", dest.name, item["size"], flush=True)


def fetch(which, root):
    repo, rev, required = MODELS[which]
    dest = root / repo.split("/")[1]
    dest.mkdir(parents=True, exist_ok=True)
    print(repo, rev, flush=True)
    session = requests.Session()
    session.trust_env = False
    reply = session.get(
        f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true", timeout=20
    )
    reply.raise_for_status()
    info = reply.json()
    if info["sha"] != rev:
        raise ValueError("model revision mismatch")
    files = {f["rfilename"]: f for f in info["siblings"]}
    for name, sha in required.items():
        if files[name]["lfs"]["sha256"] != sha:
            raise ValueError(f"model manifest changed {name}")
    names = [
        "LICENSE",
        "config.json",
        "generation_config.json",
        "merges.txt",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
    ]
    if len(required) > 1:
        names.append("model.safetensors.index.json")
    for name in [*names, *required]:
        download(
            session, f"https://huggingface.co/{repo}/resolve/{rev}/{name}", dest / name, files[name]
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=MODELS)
    p.add_argument("--root", type=Path, default=Path("models"))
    args = p.parse_args()
    for which in args.models:
        fetch(which, args.root)
