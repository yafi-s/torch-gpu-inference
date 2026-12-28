"""Render and exercise the two offline deliverables without connecting to a server."""

import argparse
import csv
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def check_answers(page):
    tab = page.locator('[data-view="answers"]')
    assert tab.is_hidden()  # The preceding CSV checks finish on 0.5B.
    page.locator('[data-size="7b"]').click()
    tab.click()
    assert page.locator("#download").is_hidden()
    assert page.locator("#answerRates strong").all_text_contents() == ["73.24%", "73.77%"]
    assert "−0.61, +1.67" in page.locator("#contrast").inner_text()
    assert page.locator("#pairedOutcomes td").all_text_contents() == ["939", "27", "34", "319"]
    assert "216" in page.locator("#ruleNote").inner_text()
    first = page.locator("#answerRows tbody tr").first.locator("td")
    assert first.all_text_contents() == ["44", "20", "10", "✓ 20", "Different"]
    assert page.locator("#answerRange").inner_text() == "1–8 of 33 pairs"
    page.locator("#nextAnswers").click()
    assert first.first.inner_text() == "267"
    page.locator("#prevAnswers").click()
    assert first.first.inner_text() == "44"
    select = page.locator("#answerFilter")
    select.select_option("format")
    assert page.locator("#answerRange").inner_text() == "1–8 of 239 pairs"
    assert first.all_text_contents()[:4] == ["0", "18", "—", "—"]
    page.locator('[data-rule="diagnostic"]').click()
    assert first.all_text_contents()[:4] == ["0", "18", "✓ 18*", "✓ 18*"]
    assert page.locator("#answerRates strong").all_text_contents() == ["87.72%", "88.32%"]
    assert "−0.15, +1.36" in page.locator("#contrast").inner_text()
    assert page.locator("#pairedOutcomes td").all_text_contents() == ["1,147", "10", "18", "144"]
    select.select_option("different")
    assert page.locator("#answerRange").inner_text() == "1–8 of 41 pairs"
    assert first.all_text_contents()[:4] == ["2", "70000", "150000", "195000*"]
    select.select_option("all")
    assert page.locator("#answerRange").inner_text() == "1–8 of 1,319 pairs"
    select.select_option("different")
    page.locator('[data-rule="strict"]').click()
    page.locator('[data-size="small"]').click()
    assert tab.is_hidden() and page.locator("#answers").is_hidden()
    assert page.locator("#direct").is_visible()


def check_traffic(page):
    page.locator('[data-view="traffic"]').click()
    assert page.locator("#download").is_hidden()
    assert "250.61" in page.locator("#trafficStats").inner_text()
    assert "1,933 ms" in page.locator("#trafficStats").inner_text()
    assert "628.5 ms" in page.locator("#trafficStats").inner_text()
    for scenario, count, hits in [
        ("independent", 16, "0%"),
        ("shared", 16, "78.125%"),
        ("arrivals", 24, "25%"),
    ]:
        page.locator(f'[data-scenario="{scenario}"]').click()
        assert f"({hits})" in page.locator("#reuse").inner_text()
        for launch in (2, 1, 0):
            page.locator(f'[data-round="{launch}"]').click()
            assert page.locator("#timelines button").count() == count
            assert page.locator("#timelines .timeLane").count() == 3 * count
            page.locator("#timelines button").last.click()
            details = page.locator("#trafficReadout").inner_text()
            assert f"Request {count}" in details
            assert ("3.450 s" if count == 24 else "0.000 s") in details
            assert details.count("Finish") == 3
    page.locator("#timelines button").first.click()
    page.locator('[data-size="small"]').click()
    assert page.locator('[data-view="traffic"]').is_hidden()
    assert page.locator("#direct").is_visible()
    page.locator('[data-size="7b"]').click()


def check_context(page):
    page.locator('[data-view="context"]').click()
    assert "19.30 s" in page.locator("#promptResult").inner_text()
    assert "12.70 s" in page.locator("#promptResult").inner_text()
    assert "1.516×" in page.locator(".promptPairs").inner_text()
    assert "19.22 s" in page.locator("#otherBody").inner_text()
    assert page.locator("#pairChoice option").count() == 15
    page.locator("#pairChoice").select_option("12")
    assert "SILVER" in page.locator("#promptDetail").inner_text()
    page.locator("#pairChoice").select_option("14")
    assert "CORAL" in page.locator("#promptDetail").inner_text()
    assert page.locator("[data-probe]").count() == 15
    page.locator("[data-probe]").first.click()
    assert "512" in page.locator("#probe").inner_text()


def check(browser, dest):
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    page.set_default_timeout(4000)
    errors = []
    remote = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on(
        "request", lambda r: remote.append(r.url) if r.url.startswith(("http:", "https:")) else None
    )
    page.goto((ROOT / "artifacts/benchmarks.html").as_uri())
    assert page.locator('[data-stack="wave"]').get_attribute("aria-pressed") == "true"
    assert "80 of 80" in page.locator("#overall").inner_text()
    assert "141 of 240" in page.locator("#overall").inner_text()
    assert "16,384" in page.locator("#boundNote").inner_text()
    assert page.locator("#legend span").count() == 4
    page.screenshot(path=str(dest / "explorer.png"), full_page=True)
    exports = []
    for size in ("7b", "small"):
        page.locator(f'[data-size="{size}"]').click()
        if size == "small":
            assert page.locator('[data-stack="wave"]').is_hidden()
            assert page.locator('[data-stack="matched"]').get_attribute("aria-pressed") == "true"
        for stack in ("wave", "original", "matched") if size == "7b" else ("original", "matched"):
            page.locator(f'[data-stack="{stack}"]').click()
            with page.expect_download() as info:
                page.locator("#download").click()
            path = dest / f"{size}-{stack}.csv"
            info.value.save_as(str(path))
            with path.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == (720 if stack == "wave" else 360 if size == "7b" else 180)
            launches = sorted({int(row["round"]) for row in rows})
            expected = {"wave": [6, 7, 8, 9], "matched": [3, 4, 5], "original": [0, 1, 2]}
            assert launches == expected[stack]
            assert page.locator("#launch button:visible").count() == len(launches)
            assert all(len(row["input_sha256"]) == 64 for row in rows)
            exports.append(dict(size=size, stack=stack, rows=len(rows), rounds=launches))
            for metric in ("first", "rate"):
                page.locator(f'[data-metric="{metric}"]').click()
            for launch, recorded in enumerate(launches):
                button = page.locator(f'[data-run="{launch}"]')
                button.click()
                assert button.get_attribute("aria-label") == f"Round {recorded}"
            if stack == "wave":
                bounded = [r for r in rows if r["candidate"] == "Torch bounded"]
                assert len(bounded) == 240
                assert sum(r["all_ids_equal"] == "true" for r in bounded) == 219
                page.locator("#profile").select_option("bounded")
                assert "48 of 80" in page.locator("#overall").inner_text()
                assert "219 of 240" in page.locator("#overall").inner_text()
                page.locator("#reference").select_option("control")
                assert "80 of 80" in page.locator("#overall").inner_text()
                assert "240 of 240" in page.locator("#overall").inner_text()
                assert "Control tok/s" in page.locator("#trials").inner_text()
                page.locator("#repeat").select_option("3")
                page.locator("#request").select_option("7")
                assert "All 96 IDs match" in page.locator("#tokenNote").inner_text()
                page.locator("#tokens").press("ArrowRight")
                assert "Token 2 / 96" in page.locator("#tokenReadout").inner_text()
                page.screenshot(path=str(dest / "bounded-control.png"), full_page=True)
            else:
                assert page.locator("#referenceRow").is_hidden()
                assert page.locator("#profile").input_value() != "bounded"
    check_answers(page)
    page.locator('[data-size="7b"]').click()
    check_traffic(page)
    check_context(page)
    for width in (1440, 1024, 768, 390, 320):
        page.set_viewport_size({"width": width, "height": 950})
        for view in ("direct", "traffic", "answers", "quality", "context", "lookup", "http"):
            page.locator(f'[data-view="{view}"]').click()
            page.wait_for_timeout(55)
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), (width, view)
            if width <= 390:
                assert page.locator(".scroll:visible.wide").count(), (width, view)
            if width in [1440, 390] and view in [
                "quality",
                "direct",
                "answers",
                "traffic",
                "context",
            ]:
                page.screenshot(
                    path=str(dest / f"explorer-{view}-{width}.png"),
                    full_page=view in ("answers", "traffic", "context"),
                )
    page.set_viewport_size({"width": 1440, "height": 1000})
    page.goto((ROOT / "artifacts/replay.html").as_uri())
    assert page.locator("#status").inner_text() == "Trace replay"
    before = page.locator("#seek").input_value()
    page.locator("#toggleReplay").click()
    page.wait_for_timeout(820)
    assert page.locator("#seek").input_value() != before
    page.locator("#decisionTab").click()
    page.locator("#monitorTab").click()
    assert not remote and not errors, (remote, errors)
    data = dict(
        exports=exports,
        views=7,
        traffic_traces=27,
        matched_long_prompts=15,
        answer_rules=["strict", "diagnostic"],
        widths=[1440, 1024, 768, 390, 320],
        replay_advanced=True,
        remote_requests=remote,
        errors=errors,
    )
    (dest / "audit.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    print(data)
    page.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chromium", type=Path, required=True)
    p.add_argument("--dest", type=Path, required=True)
    a = p.parse_args()
    a.dest.mkdir(parents=True, exist_ok=False)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=str(a.chromium),
            headless=True,
            args=["--disable-gpu", "--disable-background-networking"],
        )
        try:
            check(browser, a.dest)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
