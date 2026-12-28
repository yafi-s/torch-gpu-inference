"""Exercise real localhost routes, record a bounded trace and export standalone replay."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

from .servers import launch, torch_server


def export(frames, dest, start=None):
    static = Path(__file__).resolve().parents[1] / "torch_gpu" / "static"
    html = (static / "index.html").read_text(encoding="utf8")
    css = (static / "dashboard.css").read_text(encoding="utf8")
    js = (static / "dashboard.js").read_text(encoding="utf8")
    if start is None:
        actives = [
            (i, s)
            for i, s in enumerate(frames)
            if s["stats"]["active"] >= 4 and "shared" in s["pages"] and s["stats"]["queued"] > 0
        ]
        if not actives:
            actives = list(enumerate(frames))
        start = max(actives, key=lambda item: (item[1]["stats"]["active"], item[0]))[0]
    payload = json.dumps(frames, separators=(",", ":"), allow_nan=False, ensure_ascii=True)
    payload = payload.replace("<", "\\u003c")
    html = html.replace('<link rel="stylesheet" href="dashboard.css">', f"<style>{css}</style>")
    header = f"<script>window.TORCH_REPLAY={payload};window.TORCH_FRAME={start};</script>"
    html = html.replace('<script src="dashboard.js" defer></script>', header)
    html = html.replace("</body>", "<script>" + js + "</script></body>")
    dest.write_text(html, encoding="utf8")
    print("standalone replay", dest.name, len(frames), "frames, starts at", start)


def record(client, output, browser=None):
    frames = []

    def snapshot():
        state = client.get("/api/state").raise_for_status().json()
        assert state["healthy"]
        if not frames or frames[-1]["time"] != state["time"]:
            frames.append(state)
        return state

    def post(thing, **fields):
        return client.post("/api/" + thing, json=fields).raise_for_status().json()

    def until_done():
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            stats = snapshot()["stats"]
            if not stats["active"] and not stats["queued"]:
                return
            time.sleep(0.09)
        raise TimeoutError("demo failed to drain")

    first = snapshot()
    browser_checks = {}
    if browser:
        import re

        from playwright.sync_api import expect

        page = browser.new_page(viewport={"width": 1490, "height": 1010}, device_scale_factor=1)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(str(client.base_url))
        page.locator("#labTab").click()
        page.locator("#prompt").fill("Give a two-sentence explanation of a KV cache.")
        page.locator("#maxTokens").fill("100")
        page.locator("#generate").click()
        expect(page.locator("#response")).to_have_text(re.compile(r"[\s\S]{9,}"), timeout=20000)
        expect(page.locator("#generate")).to_be_visible(timeout=20000)
        expect(page.locator("#generate")).to_be_enabled(timeout=20000)
        text = page.locator("#response").inner_text()
        assert len(text) > 8
        page.screenshot(path=str(output / "playground.png"))
        browser_checks.update(generation=text)
        page.locator("#monitorTab").click()
        page.locator("#policy").select_option("fifo")
        page.wait_for_timeout(400)
        assert snapshot()["policy"] == "fifo"
        page.locator("#launch").click()
        page.locator("#count").fill("8")
        page.locator("#limit").fill("96")
        page.locator("#run").click()
        page.wait_for_timeout(475)
        assert snapshot()["stats"]["active"]
        until_done()
        page.locator("#policy").select_option("adaptive")
        page.wait_for_timeout(400)
        assert snapshot()["policy"] == "adaptive"
    for i, style in enumerate(("distinct", "shared", "mixed", "shared", "distinct", "mixed")):
        post("clear")
        post("policy", policy=("fifo", "prefix", "adaptive", "adaptive", "prefix", "adaptive")[i])
        receipt = post("workload", pattern=style, count=16, max_tokens=110)
        if i == 1:
            assert post("cancel", id=receipt["ids"][-1])["cancelled"]
        time.sleep(0.24)
        snapshot()
        if browser and i in [3, 5]:
            page.wait_for_timeout(575)
            page.screenshot(path=str(output / f"monitor-{i}.png"), full_page=True)
            page.locator("#decisionTab").click()
            page.screenshot(path=str(output / f"scheduler-{i}.png"), full_page=True)
            page.locator("#monitorTab").click()
        until_done()
        time.sleep(0.24)
        snapshot()
    if browser:
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(300)
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        page.screenshot(path=str(output / "mobile.png"), full_page=True)
        browser_checks["page_errors"] = errors
        assert not errors, errors
        page.close()
    last = snapshot()
    assert not last["pool"]["busy"] and not last["stats"]["failed"]
    assert last["stats"]["cancelled"] == 1 and last["stats"]["completed"] >= 95
    assert last["stats"]["reused"] > 0
    stats = {
        "model": first["model"],
        "frames": len(frames),
        "elapsed_s": last["time"] - first["time"],
        "gpu": last["device"],
        "final": last["stats"],
        "browser_checks": browser_checks,
    }
    (output / "run.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8")
    with gzip.open(output / "frames.json.gz", "wt", encoding="utf8") as stream:
        json.dump(frames, stream, separators=(",", ":"), allow_nan=False)
    print(json.dumps(stats, indent=2))
    export(frames, output / "Torch-GPU-Inference.html")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chromium", type=Path)
    p.add_argument("--replay", type=Path)
    a = p.parse_args()
    if a.replay:
        with gzip.open(a.replay, "rt", encoding="utf8") as f:
            export(json.load(f), a.out)
        return
    if a.model is None:
        p.error("--model directory required")
    a.out.mkdir(parents=True, exist_ok=False)
    cmd = torch_server(a.model, batch=8, pages=100, sharing=True)
    with launch(cmd, a.out / "server.log") as client:
        if a.chromium:
            from playwright.sync_api import sync_playwright

            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    executable_path=str(a.chromium),
                    headless=True,
                    args=["--disable-gpu", "--disable-background-networking"],
                )
                try:
                    record(client, a.out, browser)
                finally:
                    browser.close()
        else:
            record(client, a.out)


if __name__ == "__main__":
    main()
