"""Run a small post-release latency diagnostic on the packaged server."""

import argparse
import asyncio
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import httpx
from tokenizers import Tokenizer


async def ask(client, prompt):
    started = time.perf_counter()
    output = []
    times = []
    usage = None
    done = False
    async with client.stream(
        "POST",
        "/v1/completions",
        json=dict(
            model="local",
            prompt=prompt,
            max_tokens=24,
            stream=True,
            temperature=0,
            stream_options=dict(include_usage=True),
        ),
    ) as reply:
        reply.raise_for_status()
        async for line in reply.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            value = json.loads(data)
            if value.get("usage"):
                usage = value["usage"]
            for choice in value["choices"]:
                times.append(1000 * (time.perf_counter() - started))
                output.append(choice["text"])
    if not done or usage["completion_tokens"] != len(times) or usage["prompt_tokens"] != 128:
        raise RuntimeError("incomplete response")
    return dict(
        stamps_ms=times,
        text_digest=hashlib.sha256("".join(output).encode()).hexdigest(),
        usage=usage,
    )


async def probe(base, tokenizer, report):
    from bench.client import prompt

    async with httpx.AsyncClient(base_url=base, timeout=150, trust_env=False) as client:

        async def state():
            r = await client.get("/api/state")
            return r.raise_for_status().json()

        async def wait(count):
            for _ in range(150):
                v = await state()
                if not v["pool"]["busy"] and v["stats"]["completed"] == count:
                    return v
                await asyncio.sleep(0.05)
            raise RuntimeError("still busy")

        await ask(client, prompt(tokenizer, 128, 90)[0])
        await wait(1)
        count = 1
        for pair, order in enumerate([["adaptive", "fifo"], ["fifo", "adaptive"]]):
            texts = [prompt(tokenizer, 128, 200 + 8 * pair + i)[0] for i in range(8)]
            for mode in order:
                (await client.post("/api/clear", json={})).raise_for_status()
                (await client.post("/api/policy", json={"policy": mode})).raise_for_status()
                begin = time.perf_counter()
                rows = await asyncio.gather(*(ask(client, t) for t in texts))
                duration = time.perf_counter() - begin
                count += len(rows)
                v = await wait(count)
                if v["policy"] != mode or v["stats"]["failed"] or v["stats"]["reused"]:
                    raise RuntimeError("cache hit or bad trial")
                item = dict(
                    pair=pair,
                    mode=mode,
                    seconds=duration,
                    rows=rows,
                    first_ms=statistics.median(x["stamps_ms"][0] for x in rows),
                    last_first_ms=max(x["stamps_ms"][0] for x in rows),
                )
                report["trials"].append(item)
                print(
                    pair,
                    mode,
                    round(duration, 2),
                    round(item["first_ms"]),
                    round(item["last_first_ms"]),
                    flush=True,
                )
        report["stats"] = v["stats"]
        report["pool"] = v["pool"]
        (await client.post("/api/clear", json={})).raise_for_status()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    sys.path.insert(0, str(a.repo.resolve()))
    from bench.servers import launch

    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    a.out.mkdir(parents=True, exist_ok=False)
    args = [
        "--kv",
        "int8",
        "--pages",
        128,
        "--context",
        2048,
        "--batch",
        8,
        "--resident-layers",
        33,
        "--head",
        "windowed",
        "--scratch",
        a.out,
        "--reservation",
        "elastic",
        "--chunk",
        512,
        "--pack-prompts",
        "--warm",
        "--host-mib",
        32,
    ]
    report = dict(model=a.model.name, slots=8, resident=33, requests=8, each=24, trials=[])
    with launch(
        [a.exe, "serve", "--model", a.model, "--port", "{port}", *args], a.out / "server.log"
    ) as client:
        asyncio.run(probe(str(client.base_url), tok, report))
    (a.out / "scheduler-probe.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
