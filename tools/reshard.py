"""Bound Windows copy-on-write reservation for external loaders that mmap a shard.

Copy each tensor's original byte span unchanged. The tokenizer, configuration and
license are copied verbatim. Verify shape, type and digest of every output tensor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
from pathlib import Path

from safetensors import safe_open


def index(root):
    result = {}
    for file in sorted(root.glob("model*.safetensors")):
        with file.open("rb") as f:
            length = struct.unpack("<Q", f.read(8))[0]
            if length > 100_000_000:
                raise ValueError("invalid header size")
            info = json.loads(f.read(length))
        with safe_open(file, framework="pt", backend="pread") as check:
            if set(check.keys()) != set(info) - {"__metadata__"}:
                raise ValueError("invalid header")
        for name, item in info.items():
            if name == "__metadata__":
                continue
            if name in result:
                raise ValueError(f"duplicate tensor {name}")
            a, b = item["data_offsets"]
            result[name] = (item["dtype"], item["shape"], file, 8 + length + a, b - a)
    if not result:
        raise ValueError("no weights")
    return result


def digest(item, output=None):
    _, _, path, offset, count = item
    h = hashlib.sha256()
    with path.open("rb") as f:
        f.seek(offset)
        while count:
            buf = f.read(min(count, 4 << 20))
            if not buf:
                raise EOFError("short tensor")
            h.update(buf)
            if output is not None:
                output.write(buf)
            count -= len(buf)
    return h.hexdigest()


def reshard(root, dest, budget):
    original = index(root)
    groups = []
    size = 0
    for name, entry in original.items():
        if not groups or size + entry[-1] > budget:
            groups.append([])
            size = 0
        groups[-1].append(name)
        size += entry[-1]
    dest.mkdir(parents=True, exist_ok=False)
    for name in (
        "LICENSE",
        "config.json",
        "tokenizer_config.json",
        "generation_config.json",
        "tokenizer.json",
        "merges.txt",
        "vocab.json",
    ):
        shutil.copyfile(root / name, dest / name)
    mapping = {}
    hashes = {}
    for i, group in enumerate(groups):
        path = dest / f"model-{i + 1:05d}-of-{len(groups):05d}.safetensors"
        header = {"__metadata__": {"format": "pt"}}
        off = 0
        for key in group:
            dtype, shape, _, _, n = original[key]
            header[key] = dict(dtype=dtype, shape=shape, data_offsets=[off, off + n])
            mapping[key] = path.name
            off += n
        prefix = json.dumps(header, separators=(",", ":")).encode()
        prefix += b" " * (-len(prefix) % 8)
        with path.open("xb") as f:
            f.write(struct.pack("<Q", len(prefix)))
            f.write(prefix)
            for key in group:
                hashes[key] = digest(original[key], f)
    total = sum(item[-1] for item in original.values())
    data = {"metadata": {"total_size": total}, "weight_map": mapping}
    (dest / "model.safetensors.index.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf8"
    )
    final = index(dest)
    if final.keys() != original.keys():
        raise ValueError("tensor list changed")
    for key, item in final.items():
        if original[key][:2] != item[:2] or digest(item) != hashes[key]:
            raise ValueError(f"failed to verify {key}")
    manifest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    print(
        json.dumps(
            {
                "model": root.name,
                "tensors": len(final),
                "bytes": total,
                "input_files": len(list(root.glob("model*.safetensors"))),
                "output_files": len(groups),
                "group_limit_mib": budget // (1 << 20),
                "largest_file": max(f.stat().st_size for f in dest.glob("model*.safetensors")),
                "identical_payloads": True,
                "sha256_of_sorted_hashes": manifest,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--mib", type=int, default=128)
    a = p.parse_args()
    reshard(a.src, a.dest, a.mib << 20)
