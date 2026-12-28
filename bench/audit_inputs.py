"""Rebuild public dataset inputs and compare with saved digests. Local files only.

This can recheck model files, prompt matching and numeric reference labels
without the model runtime. The recorded answer text is deliberately absent,
so extraction from the generated text still requires an inference rerun.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from decimal import Decimal
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from tools.fetch import MODELS

from .answers import DIGEST, INSTRUCTION, raw_rows
from .direct import VAL, digest, requests
from .traffic import trace

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evidence"
TEST = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def windows(v, record):
    length = record["length"] + 1
    subset = [v[i * length : i * length + length] for i in record["block_indices"]]
    a = np.asarray(subset, dtype="<i8")
    require(a.shape == (record["count"], length), "window shape")
    require(hashlib.sha256(a.tobytes()).hexdigest() == record["windows_sha256"], "window mismatch")
    return a.shape[0] * (length - 1)


def template(instruction, question):
    return (
        f"<|im_start|>system\n{instruction}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
    )


def verify(model_root, corpus, include_weights):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    result = {"models": {}, "datasets": {}, "checked": {}}
    tokenizers = {}
    for key, (name, rev, expected) in MODELS.items():
        path = model_root / name.split("/")[-1]
        tokenizers[key] = Tokenizer.from_file(str(path / "tokenizer.json"))
        record = {
            "repo": name,
            "revision": rev,
            "tokenizer": sha(path / "tokenizer.json"),
            "files": {},
        }
        if include_weights:
            for file, target in expected.items():
                actual = sha(path / file)
                require(actual == target, f"changed checkpoint {name}/{file}")
                record["files"][file] = {"bytes": (path / file).stat().st_size, "sha256": actual}
                print(key, file, "verified", flush=True)
        result["models"][key] = record
    sizes = {name.split("/")[-1]: key for key, (name, _, _) in MODELS.items()}
    valid = {}
    held = {}
    for split, target, store in [("validation", VAL, valid), ("test", TEST, held)]:
        path = corpus / "wikitext-2-raw-v1" / f"{split}-00000-of-00001.parquet"
        require(sha(path) == target, "wrong text source")
        result["datasets"]["wikitext-" + split] = target
        text = "\n\n".join(
            pq.read_table(path, columns=["text"], use_threads=False)["text"].to_pylist()
        )
        for key, tok in tokenizers.items():
            store[key] = tok.encode(text, add_special_tokens=False).ids
    count = groups = 0
    files = sorted((DATA / "direct").glob("direct-*.json"))
    files.extend(sorted((DATA / "factors").glob("direct-*.json")))
    for file in files:
        d = read(file)
        corpus_ids = valid[sizes[d["model"]]]
        require(d["source_tokens"] == digest(corpus_ids), f"wrong tokenization {file.name}")
        for t in d["trials"]:
            rebuilt = requests(corpus_ids, t["batch"], t["length"], d["round"], t["repeat"])
            require([digest(ids) for ids in rebuilt] == t["input_hashes"], file.name)
            count += len(rebuilt)
            groups += 1
    result["checked"].update(
        direct_files=len(files),
        direct_groups_including_warmups=groups,
        direct_requests_including_warmups=count,
    )
    count = 0
    for path in sorted((DATA / "traffic").glob("traffic-*.json")):
        d = read(path)
        for key, case in d["cases"].items():
            rebuilt = trace(valid["7b"], key, d["run"])
            for (arrival, ids), rec in zip(rebuilt, case["requests"], strict=True):
                require(
                    (arrival, len(ids), digest(ids))
                    == (rec["due"], rec["tokens"], rec["input_hash"]),
                    f"unmatched arrival {path.name}",
                )
                count += 1
    require(count == 504, "wrong arrival count")
    result["checked"]["traffic_requests"] = count
    sources = {}
    for file in (
        "confirm-7b-control",
        "confirm-7b-speed",
        "confirm-small-all",
        "layer-eval-7b",
        "layer-eval-small",
        "staging-14b",
        "tiled-quality-7b",
    ):
        record = read(DATA / f"{file}.json")["teacher"]
        sources[file] = windows(held[sizes[record["model"]]], record)
    r = read(DATA / "bounded-7b.json")["collection"]
    sources["bounded-7b"] = windows(
        held["7b"],
        dict(length=256, count=64, block_indices=r["indices"], windows_sha256=r["input_sha256"]),
    )
    result["checked"]["windows_by_artifact"] = sources
    for split in ("test", "train"):
        path = corpus / "gsm8k" / "main" / f"{split}-00000-of-00001.parquet"
        require(sha(path) == DIGEST[split], "GSM8K source changed")
        result["datasets"]["gsm8k-" + split] = DIGEST[split]
        samples = pq.read_table(path, columns=["question", "answer"], use_threads=False).to_pylist()
        if split == "test":
            for profile in ("control", "speed"):
                answers = raw_rows(DATA / "answers", profile, split, 1319)
                for q, rec in zip(samples, answers, strict=True):
                    ids = (
                        tokenizers["7b"]
                        .encode(template(INSTRUCTION, q["question"]), add_special_tokens=False)
                        .ids
                    )
                    gold = Decimal(q["answer"].rsplit("####", 1)[1].strip().replace(",", ""))
                    require(Decimal(rec["gold"]) == gold, "incorrect gold label")
                    require(
                        (rec["input"], rec["prompt_hash"]) == (len(ids), digest(ids)),
                        "prompt mismatch",
                    )
            result["checked"]["paired_gsm8k_references"] = len(samples)
        else:
            count = 0
            for file in (DATA / "demand").glob("trace-*.json"):
                d = read(file)
                for group in d["groups"]:
                    instruction = d["config"]["instructions"][group["phase"]]
                    for item in group["rows"]:
                        t = template(instruction, samples[item["id"]]["question"])
                        ids = tokenizers["7b"].encode(t, add_special_tokens=False).ids
                        require(
                            (len(ids), digest(ids)) == (item["n"], item["input"]),
                            "wrong demand inputs",
                        )
                        count += 1
            require(count == 432, "missing training question")
            result["checked"]["demand_requests"] = count
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--weights", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    data = verify(a.models, a.corpus, a.weights)
    print(json.dumps(data["checked"], indent=2))
    if a.out:
        with a.out.open("x", encoding="utf8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
