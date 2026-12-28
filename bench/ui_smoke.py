"""Exercise the installed Windows launcher and real dashboard without stealing focus."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from .servers import launch


def check(client, browser, dest):
    errors = []
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    page.on("pageerror", lambda error: errors.append(str(error)))
    base = str(client.base_url).rstrip("/")
    external = []
    page.on(
        "request",
        lambda req: external.append(req.url) if not req.url.startswith(base + "/") else None,
    )

    def state():
        return client.get("/api/state").raise_for_status().json()

    def wait_for(fn):
        until = time.monotonic() + 45
        while time.monotonic() < until:
            s = state()
            if fn(s):
                return s
            page.wait_for_timeout(110)
        raise TimeoutError("dashboard did not see the expected state")

    page.goto(base + "/")
    expect(page.locator("#status")).to_have_text("Live", timeout=15000)
    initial = state()
    assert initial["archive"]["bytes"] == 64 << 20
    assert initial["runtime"]["packing"] is False
    assert initial["runtime"]["lookahead"] == 0
    assert initial["reservation"]["mode"] == "full"
    assert initial["runtime"]["prompt_attention"] == "tiled"
    page.locator("#decisionTab").click()
    expect(page.locator("#runtimePanel")).to_be_visible()
    expect(page.locator("#attentionMode")).to_have_text("CUDA tiles")
    expect(page.locator("#reservationPanel")).to_be_visible()
    page.locator("#packing").select_option("on")
    page.locator("#lookahead").select_option("7")
    page.locator("#reservation").select_option("elastic")
    page.locator("#tuneRuntime").click()
    page.locator("#confirmAction").click()
    wait_for(
        lambda s: (
            s["runtime"]["packing"] is True
            and s["runtime"]["lookahead"] == 7
            and s["reservation"]["mode"] == "elastic"
        )
    )
    page.locator("#labTab").click()
    passage = (
        "The GPU stores only the active KV pages. The CPU records the owners. "
        "When a request ends, the allocator can reuse the free pages. "
    )
    page.locator("#prompt").fill("Repeat the passage exactly and add nothing else.\n" + passage * 3)
    page.locator("#maxTokens").fill("144")
    page.locator("#generate").click()
    expect(page.locator("#stop")).to_be_hidden(timeout=25000)
    expect(page.locator("#generate")).to_be_visible(timeout=25000)
    done = wait_for(lambda s: s["stats"]["completed"] == 1)
    assert done["stats"]["accepted"] > 0
    text = page.locator("#response").inner_text()
    assert len(text) > 150 and "GPU" in text
    page.screenshot(path=str(dest / "playground.png"))
    page.locator("#monitorTab").click()
    for pattern in ("shared", "distinct", "mixed"):
        base_count = state()["stats"]["completed"]
        page.locator("#launch").click()
        page.locator("#pattern").select_option(pattern)
        page.locator("#count").fill("16")
        page.locator("#limit").fill("92")
        page.locator("#run").click()
        wait_for(lambda s: s["stats"]["active"] > 1)
        if pattern == "mixed":
            page.wait_for_timeout(800)
            page.screenshot(path=str(dest / "monitor.png"))
        wait_for(lambda s: s["stats"]["completed"] == base_count + 16)
    page.locator("#decisionTab").click()
    expect(page.locator("#notice")).to_be_hidden(timeout=6000)
    page.wait_for_timeout(380)
    page.screenshot(path=str(dest / "settings.png"), full_page=True)
    assert state()["stats"]["packed_prompts"] > 0
    page.set_viewport_size({"width": 390, "height": 844})
    page.wait_for_timeout(400)
    page.screenshot(path=str(dest / "settings-mobile.png"), full_page=True)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.locator("#lookahead").select_option("0")
    page.locator("#reservation").select_option("adaptive")
    page.locator("#tuneRuntime").click()
    wait_for(lambda s: s["reservation"]["mode"] == "adaptive")
    expect(page.locator("#reservationMode")).to_have_text("Estimate by tenant")
    page.locator("#reservation").select_option("full")
    page.locator("#tuneRuntime").click()
    new = wait_for(lambda s: s["runtime"]["lookahead"] == 0 and s["reservation"]["mode"] == "full")
    assert new["reservation"]["growth_pages"] > 0
    assert new["stats"]["failed"] == 0 and new["pool"]["busy"] == 0
    assert not errors and not external, (errors, external)
    result = {
        "model": new["model"],
        "device": new["device"],
        "headless": True,
        "external": external,
        "errors": errors,
        "mobile": 390,
        "run": new["stats"],
        "runtime": new["runtime"],
        "reservation": new["reservation"],
        "page_peaks": new["page_peaks"],
        "host": new["archive"],
        "output": text,
    }
    page.close()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chromium", type=Path, required=True)
    p.add_argument("--dest", type=Path, required=True)
    a = p.parse_args()
    a.dest.mkdir(parents=True, exist_ok=False)
    launcher = Path(__file__).resolve().parents[1] / "tools" / "Start.ps1"
    cmd = [
        "powershell.exe",
        "-NoProfile",
        "-File",
        launcher,
        "-Model",
        "7b",
        "-NoBrowser",
        "-CacheKernels",
        "-PromptAttention",
        "tiled",
        "-HostMiB",
        64,
        "-Pages",
        128,
        "-Port",
        "{port}",
    ]
    with launch(cmd, a.dest / "service.log") as client:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                executable_path=str(a.chromium),
                headless=True,
                args=["--disable-gpu", "--disable-background-networking"],
            )
            try:
                result = check(client, browser, a.dest)
            finally:
                browser.close()
    (a.dest / "audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(result["run"])


if __name__ == "__main__":
    main()
