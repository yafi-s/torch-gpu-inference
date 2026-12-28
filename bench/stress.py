"""Bounded, concurrent end-to-end reliability checks over loopback HTTP."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from .servers import launch, torch_server


async def scenario(base, runs, result):
    async with httpx.AsyncClient(base_url=base, timeout=90, trust_env=False) as client:

        async def state():
            response = await client.get("/api/state")
            value = response.raise_for_status().json()
            if not value["healthy"]:
                raise RuntimeError("engine stopped")
            pages = value["pool"]
            assert pages["busy"] + pages["idle"] + pages["free"] == pages["pages"]
            return value

        async def wait_for(predicate, limit=75):
            end = time.monotonic() + limit
            while time.monotonic() < end:
                snap = await state()
                if predicate(snap):
                    return snap
                await asyncio.sleep(0.08)
            raise TimeoutError("missing expected state transition")

        async def idle(min_complete):
            return await wait_for(
                lambda s: (
                    not (s["stats"]["active"] + s["stats"]["queued"])
                    and s["stats"]["completed"] >= min_complete
                )
            )

        async def control(action, data=None, expected=200):
            reply = await client.post("/api/" + action, json=data or {})
            assert reply.status_code == expected, (action, reply.status_code, reply.text[:200])
            return reply.json()

        async def request(text, stream, limit=35, tenant="soak", options=None, cutoff=0):
            fields = {
                "model": "local",
                "prompt": text,
                "max_tokens": limit,
                "temperature": 0.0,
                "stream": stream,
                **(options or {}),
            }
            headers = {"X-Tenant": tenant}
            endpoint = "/v1/completions"
            begin = time.perf_counter()
            if stream:
                fields["stream_options"] = {"include_usage": True}
                out = []
                usage = None
                finished = 0
                done = False
                events = 0
                async with client.stream("POST", endpoint, json=fields, headers=headers) as r:
                    r.raise_for_status()
                    async for line in r.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            done = True
                            break
                        msg = json.loads(payload)
                        if msg.get("usage"):
                            usage = msg["usage"]
                        if msg.get("choices"):
                            c = msg["choices"][0]
                            out.append(c["text"])
                            events += 1
                            finished += int(c["finish_reason"] is not None)
                        if cutoff and events >= cutoff:
                            return {"abandoned": msg["id"]}
                assert done and usage and finished == 1
                assert events == usage["completion_tokens"] and events <= limit
                text = "".join(out)
            else:
                response = await client.post(endpoint, json=fields, headers=headers)
                message = response.raise_for_status().json()
                usage = message["usage"]
                text = message["choices"][0]["text"]
            assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
            return {
                "ms": 1000 * (time.perf_counter() - begin),
                "stream": stream,
                "digest": hashlib.sha256(text.encode("utf8")).hexdigest(),
                **usage,
            }

        first = await state()
        result.update(model=first["model"], device=first["device"], precision=first["runtime"])
        assert first["stats"]["completed"] == 0
        source = "List the first ten perfect squares in order. Use a comma after each number. " * 3
        # A real stream and a non-stream request, including a final incomplete
        # Unicode codepoint if the model happens to end in the middle of one.
        one = await request(source, True)
        await control("clear")
        two = await request(source, False)
        assert one["digest"] == two["digest"]
        result["stream_equivalence"] = [one, two]
        tiny = await request(source, False, options={"temperature": 0.7, "top_p": 1e-60, "seed": 7})
        result["tiny_top_p"] = tiny
        await request(source, True, limit=256, cutoff=2)
        await wait_for(lambda s: s["stats"]["cancelled"] >= 1)
        await idle(3)
        await control("tuning", {"packing": True, "lookahead": 7})
        await wait_for(lambda s: s["runtime"]["packing"] and s["runtime"]["lookahead"] == 7)
        repetitive = "Inventory log. " + "Warehouse item label red, volume two liters.\n" * 12
        draft = await request(repetitive, True, limit=80)
        await idle(4)
        await control("tuning", {"packing": True, "lookahead": 0})
        await control("clear")
        plain = await request(repetitive, False, limit=80)
        result["draft_stream"] = {
            "draft": draft,
            "plain": plain,
            "same": plain["digest"] == draft["digest"],
        }
        burst = await control("workload", {"count": 16, "max_tokens": 64, "pattern": "mixed"})
        await wait_for(lambda s: s["stats"]["active"] >= 1)
        await control("tuning", {"packing": False, "lookahead": 0}, 400)
        await control("clear", {}, 400)
        cancelled = await control("cancel", {"id": burst["ids"][-1]})
        assert cancelled["cancelled"]
        count = 5 + 15
        await idle(count)
        result["rounds"] = []
        for k in range(runs):
            policy = ("adaptive", "fifo", "prefix")[k % 3]
            await control("policy", {"policy": policy})
            length = (8, 16, 24, 32)[k % 4]
            jobs = [
                request(
                    f"Series {j}.\n"
                    + ("Compute the average of integers in a sequence. " * (1 + ((j + k) % 12)))
                    + f" Start at {k + 3}.",
                    bool(j % 2),
                    limit=length,
                    tenant=f"session-{j % 4}",
                )
                for j in range(8)
            ]
            values = await asyncio.gather(*jobs)
            count += len(values)
            current = await idle(count)
            assert current["pool"]["busy"] == 0 and not current["stats"]["failed"]
            result["rounds"].append(
                {
                    "round": k,
                    "policy": policy,
                    "allocated_mib": current["gpu"]["allocated_mib"],
                    "reserved_mib": current["gpu"]["reserved_mib"],
                    "history_items": len(current["requests"]),
                    "cached": current["pool"]["cached"],
                    "requests": values,
                }
            )
            print(
                k, count, current["gpu"]["allocated_mib"], current["pool"]["evictions"], flush=True
            )
        await control("clear")
        final = await wait_for(
            lambda s: (
                s["pool"]["free"] == s["pool"]["pages"]
                and (not s.get("archive") or s["archive"]["cached_pages"] == 0)
            )
        )
        assert final["stats"]["completed"] == count
        assert final["stats"]["cancelled"] == 2 and final["stats"]["failed"] == 0
        assert len(final["requests"]) <= 64
        assert final["stats"]["packed_prompts"] > 0
        assert final["stats"]["accepted"] > 0
        result["end"] = {
            k: final[k] for k in ("stats", "pool", "runtime", "archive", "gpu", "page_peaks")
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--runs", type=int, default=24)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    result = {"began": datetime.now(timezone.utc).isoformat()}
    cmd = torch_server(
        a.model, batch=8, pages=128, sharing=True, chunk=512, args=("--host-mib", 32)
    )
    with launch(cmd, a.log) as client:
        asyncio.run(scenario(str(client.base_url), a.runs, result))
    result["finished"] = datetime.now(timezone.utc).isoformat()
    a.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
