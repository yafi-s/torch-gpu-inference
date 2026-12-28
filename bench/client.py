"""SSE measurements from the user's side of a loopback connection."""

import hashlib
import json
import time


def prompt(tokenizer, length, index=0):
    # Deterministic prefix of an unfinished numbered document. Preserve complete
    # token boundaries in the prompt supplied to both engines.
    text = f"Section {index}. Inventory records and reference numbers.\n"
    text += "\n".join(
        f"{j}. Package number {320 + j} is assigned to shelf {913 - j} in the warehouse."
        for j in range(1, 325)
    )
    ids = tokenizer.encode(text, add_special_tokens=False).ids[:length]
    result = tokenizer.decode(ids, skip_special_tokens=False)
    if tokenizer.encode(result, add_special_tokens=False).ids != ids or len(ids) != length:
        raise ValueError("ambiguous prompt length")
    return result, ids


def stream(client, text, limit=64, extra=None, path="/v1/completions"):
    options = {
        "prompt": text,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": limit,
        **(extra or {}),
    }
    chunks, stamps = [], []
    usage = timings = finish = None
    done = False
    start = time.perf_counter()
    with client.stream("POST", path, json=options, timeout=90) as response:
        if response.status_code != 200:
            raise RuntimeError(response.read()[:500])
        for line in response.iter_lines():
            if not line.startswith("data:"):
                continue
            s = line[5:].strip()
            if s == "[DONE]":
                done = True
                break
            data = json.loads(s)
            if "error" in data:
                raise RuntimeError(data["error"])
            if data.get("usage"):
                usage = data["usage"]
            if data.get("timings"):
                timings = data["timings"]
            if not data.get("choices"):
                continue
            choice = data["choices"][0]
            if choice.get("text"):
                stamps.append(time.perf_counter() - start)
                chunks.append(choice["text"])
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    elapsed = time.perf_counter() - start
    if not stamps or not done or not usage or not finish:
        raise RuntimeError((len(stamps), done, finish, usage))
    n = usage["completion_tokens"]
    observed = stamps[-1] - stamps[0]
    return {
        "tokens": n,
        "prompt": usage["prompt_tokens"],
        "finish": finish,
        "ttft_ms": 1000 * stamps[0],
        "elapsed_ms": elapsed * 1000,
        "end_to_end_tps": n / elapsed,
        "decode_tps": (n - 1) / observed if observed and n > 1 else None,
        "events": len(stamps),
        "last_text_ms": stamps[-1] * 1000,
        "text_sha256": hashlib.sha256("".join(chunks).encode()).hexdigest(),
        "timings": timings,
    }, "".join(chunks)
