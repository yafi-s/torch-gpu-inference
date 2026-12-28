"""Three local, streaming requests. Run while the dashboard is serving 7B.

Uses only the Python standard library and a direct loopback connection.
Nothing is reset. Random, run-local tenant names avoid old cache entries.
"""

from __future__ import annotations

import argparse
import http.client
import json
import secrets
import time
from pathlib import Path


def inventory():
    colors = ("AMBER", "SILVER", "JADE", "AZURE", "VIOLET", "GOLD")
    rows = []
    for i in range(36):
        name = {8: "Helen", 25: "Kiran"}.get(i, f"client-{i + 1:02d}")
        rows.append(f"Shelf {100 + i}, owner {name}, crate label {colors[i % len(colors)]}.")
    return "Read the warehouse log. Give just the requested uppercase label.\n" + "\n".join(rows)


def streamed(port, tenant, text):
    data = {
        "model": "local",
        "messages": [{"role": "user", "content": text}],
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": 16,
    }
    headers = {"Content-Type": "application/json", "X-Tenant": tenant}
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=150)
    first = None
    output = []
    usage = None
    finished = False
    started = time.perf_counter()
    try:
        client.request("POST", "/v1/chat/completions", json.dumps(data).encode(), headers)
        response = client.getresponse()
        if response.status != 200:
            raise RuntimeError(response.read().decode())
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                finished = True
                break
            event = json.loads(payload)
            if "error" in event:
                raise RuntimeError(event["error"]["message"])
            identifier = event["id"]
            if event.get("usage"):
                usage = event["usage"]
            for choice in event["choices"]:
                token = choice["delta"].get("content", "")
                if token:
                    if first is None:
                        first = time.perf_counter()
                    output.append(token)
                    print(token, end="", flush=True)
        if not finished or first is None or not usage:
            raise RuntimeError("incomplete response")
        print()
    finally:
        client.close()
    return identifier, usage, "".join(output).strip(), 1000 * (first - started)


def lookup(port, key):
    for _ in range(30):
        client = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            client.request("GET", "/api/state")
            state = json.load(client.getresponse())
        finally:
            client.close()
        for r in state["requests"]:
            if r["id"] == key and r["state"] == "done":
                return r
        time.sleep(0.08)
    raise RuntimeError("request no longer in dashboard history")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8123)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if not 1024 <= a.port <= 65535:
        p.error("invalid port")
    if a.out and a.out.exists():
        p.error("choose a fresh output path")
    document = inventory()
    tenant = "demo-" + secrets.token_hex(6)
    rows = []
    for i, (section, name, gold) in enumerate(
        [("A", "Helen", "JADE"), ("A", "Kiran", "SILVER"), ("B", "Kiran", "SILVER")]
    ):
        print(f"Tenant {section} asks for {name}'s label. ", end="", flush=True)
        prompt = document + f"\n\nWhat is the label for {name}?"
        key, usage, answer, ms = streamed(a.port, tenant + section, prompt)
        rec = lookup(a.port, key)
        print(
            f"  {ms:.1f} ms to first text, {rec['reused']} of {rec['prompt']} prompt tokens reused"
        )
        rows.append(
            dict(
                index=i,
                tenant=section,
                owner=name,
                answer=answer,
                expected=gold,
                client_first_text_ms=ms,
                engine_first_token_ms=rec["ttft_ms"],
                reused=rec["reused"],
                restored=rec["restored"],
                usage=usage,
            )
        )
    facts = dict(
        correct=sum(r["answer"] == r["expected"] for r in rows),
        cold=rows[0]["reused"] == 0,
        same_tenant_hit=rows[1]["reused"] > 0,
        separate_tenant_cold=rows[2]["reused"] == 0,
    )
    print(f"{facts['correct']}/3 labels correct. Cache namespaces do not authenticate callers.")
    if a.out:
        with a.out.open("x", encoding="utf8") as f:
            json.dump(dict(requests=rows, results=facts), f, indent=2)
            f.write("\n")
    if not facts["separate_tenant_cold"]:
        raise RuntimeError("unexpected reuse in a fresh namespace")


if __name__ == "__main__":
    main()
