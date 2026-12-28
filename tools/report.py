"""Build a vector PDF from the measurement bundles. Run from the repository root."""

from __future__ import annotations

import gzip
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "output" / "pdf" / "Torch-GPU-Inference.pdf"
DEST.parent.mkdir(exist_ok=True, parents=True)
W, H = 612, 792
L, R = 44, W - 44
PAPER = "#FBFAF7"
INK = "#171D23"
SLATE = "#4A5963"
MUTED = "#586973"
RULE = "#D2D8D8"
WASH = "#EEF1EE"
FIRE = "#C84315"
ORANGE = "#FF743F"
TEAL = "#087B73"
MINT = "#6CD8C1"
WHITE = "#FFFFFF"

fonts = Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts"
for tag, face, alt in [
    ("book", "segoeui.ttf", "DejaVuSans.ttf"),
    ("bold", "segoeuib.ttf", "DejaVuSans-Bold.ttf"),
    ("display", "georgia.ttf", "DejaVuSerif.ttf"),
    ("mono", "consola.ttf", "DejaVuSansMono.ttf"),
]:
    f = fonts / face
    if not f.exists():
        f = Path("/usr/share/fonts/truetype/dejavu") / alt
    pdfmetrics.registerFont(TTFont(tag, str(f)))


def read(name):
    return json.loads((ROOT / "evidence" / name).read_text(encoding="utf8"))


C = canvas.Canvas(str(DEST), pagesize=(W, H), pageCompression=1, invariant=1)
C.setTitle("Torch GPU Inference | Serving 7B on 8 GiB")
C.setAuthor("Torch GPU Inference project")
C.setSubject("Measured generation, memory tradeoffs and numerical fidelity on one NVIDIA RTX 3070")
C.setCreator("Torch GPU Inference evidence builder")


def rect(x, y, w, h, color):
    C.setFillColor(HexColor(color))
    C.rect(x, H - y - h, w, h, fill=1, stroke=0)


def line(x, y, x2, y2, color=RULE, width=0.55):
    C.setLineWidth(width)
    C.setStrokeColor(HexColor(color))
    C.line(x, H - y, x2, H - y2)


def dot(x, y, color=FIRE, r=3.5):
    C.setFillColor(HexColor(color))
    C.circle(x, H - y, r, fill=1, stroke=0)


def text(x, y, s, size=10, font="book", color=INK, align="left", maxw=None):
    s = str(s)
    bounds = pdfmetrics.stringWidth(s, font, size)
    if maxw and bounds > maxw + 0.2:
        if bounds > maxw * 1.13:
            raise ValueError((s, round(bounds, 1), maxw))
        size = size * maxw / bounds
        bounds = maxw
    left = x - ({"left": 0, "right": bounds, "center": bounds / 2}[align])
    if left < 1 or left + bounds > W - 1:
        raise ValueError((s, x, y))
    C.setFillColor(HexColor(color))
    C.setFont(font, size)
    C.drawString(left, H - y, s)


def para(x, y, s, width=R - L, size=10.8, leading=16.1, color=SLATE, font="book", limit=None):
    for t in simpleSplit(s, font, size, width):
        text(x, y, t, size, font, color)
        y += leading
    if limit is not None and y - leading > limit:
        raise ValueError((s[:54], y - leading, limit))
    return y


def label(x, y, s, color=MUTED):
    text(x, y, s.upper(), 9, "mono", color)


def mark(x, y, scale=1):
    for i, h in enumerate((8, 14, 20)):
        rect(x + 5 * scale * i, y - h * scale, 3.5 * scale, h * scale, ORANGE if i == 2 else FIRE)


def section(num, tag, title, deck):
    C.bookmarkPage(str(num))
    C.addOutlineEntry(title, str(num), 0)
    rect(0, 0, W, H, PAPER)
    mark(L, 39, 0.7)
    text(L + 17, 38, "Torch GPU Inference", 10, "bold")
    text(R, 38, f"{num:02d}    /    {tag.upper()}", 9, "mono", SLATE, "right")
    line(L, 50, R, 50)
    text(L, 95, title, 27.5, "display", INK, maxw=R - L)
    para(L, 121, deck, size=11.1, leading=16.3, limit=160)


def finish(num, source):
    line(L, 743, R, 743)
    text(L, 761, source, 8.4, "mono", MUTED, maxw=475)
    text(R, 761, f"{num:02d}", 9.5, "bold", INK, "right")
    C.showPage()


def table(y, columns, rows, widths, *, step=27, accents=None, size=9.7):
    assert sum(widths) == R - L, (widths, sum(widths))
    labels = [columns, *rows]
    for i, vals in enumerate(labels):
        assert len(vals) == len(widths)
        if not i:
            rect(L, y, R - L, step, INK)
        elif i % 2 == 1:
            rect(L, y, R - L, step, WASH)
        x = L
        for j, (v, w) in enumerate(zip(vals, widths)):
            tone = (accents or {}).get(j, INK) if i else WHITE
            font = "bold" if (not i or j == 0) else "mono"
            text(
                x + 8 if j == 0 else x + w - 8,
                y + step * 0.5 + 3.5,
                v,
                size if i else 8.8,
                font,
                tone,
                "left" if j == 0 else "right",
                w - 14,
            )
            x += w
        y += step
    line(L, y, R, y)
    return y


def note(y, title, body, limit=725):
    rect(L, y - 10, 2.5, limit - y + 11, TEAL)
    text(L + 13, y, title, 11.2, "bold")
    para(L + 13, y + 20, body, R - L - 19, 10.2, 14.7, SLATE, limit=limit)


def legend(x, y, pairs):
    for s, c in pairs:
        dot(x, y - 3, c, 3.3)
        text(x + 9, y, s, 9, "book", SLATE)
        x += pdfmetrics.stringWidth(s, "book", 9) + 37


def bar(x, y, v, limit, width, color, height=9, track=True):
    if track:
        rect(x, y - height / 2, width, height, "#E5E8E5")
    rect(x, y - height / 2, width * min(v / limit, 1.0), height, color)


def subtitle(y, caption):
    text(L, y, caption, 13.1, "bold")


def two(y, a, b, limit):
    for i, (title, body) in enumerate([a, b]):
        x = L + i * 272
        text(x, y, title, 11.8, "bold")
        para(x, y + 21, body, 250, 10.4, 15.2, limit=limit)


def indexed(name):
    return {(v["batch"], v["length"], v["engine"]): v for v in read(name)["summary"]}


def cover():
    C.bookmarkPage("1")
    C.addOutlineEntry("Serving 7B on 8 GiB", "1", 0)
    rect(0, 0, W, H, INK)
    mark(L, 56, 1.15)
    text(L + 28, 55, "Torch GPU Inference", 14, "bold", WHITE)
    text(R, 54, "ENGINEERING REPORT    /    DEC 2026", 9, "mono", "#C0CED1", "right")
    line(L, 74, R, 74, "#43505A")
    text(L, 151, "Serving 7B", 49, "display", PAPER)
    text(L, 207, "on 8 GiB", 49, "display", ORANGE)
    para(
        L,
        247,
        "One RTX 3070, a Rust page manager and a CUDA inference engine. We measured what happens when memory, arithmetic and request order change together.",
        450,
        13,
        19.5,
        "#DAE2E2",
        limit=300,
    )
    frames = json.loads(gzip.decompress((ROOT / "evidence/dashboard/frames.json.gz").read_bytes()))
    snapshots = [f for f in frames if f["stats"]["active"] > 0]
    states = {
        "private": ORANGE,
        "active": "#FFBC63",
        "cached": "#8E82D5",
        "shared": MINT,
        "free": "#33404B",
    }
    top = 329
    label(L, top, "Physical page states over one recorded service run", "#BEC9CA")
    # 100 physical page IDs, sampled at 52 evenly spaced observation indices.
    for x in range(52):
        frame = snapshots[round(x * (len(snapshots) - 1) / 51)]
        assert len(frame["pages"]) == 100
        for y, value in enumerate(frame["pages"]):
            rect(L + 10.08 * x, top + 15 + y * 1.82, 8.7, 1.5, states[value])
    for i, (name, color) in enumerate(states.items()):
        rect(L + 104 * i, top + 213, 7, 7, color)
        text(L + 104 * i + 12, top + 220, name.capitalize(), 8.7, "mono", PAPER)
    line(L, 585, R, 585, "#43505A")
    for x, v, s in [
        (L, f"{big[1, 512, 'torch']['out_tps']:.1f}", "output tok/s"),
        (228, "32,000", "prompt tokens"),
        (412, "99.24%", "top-token agreement"),
    ]:
        text(x, 636, v, 28, "bold", WHITE)
        text(x, 654, s, 9, "mono", "#C0CED1")
    para(
        L,
        696,
        "Three different measurements. Left, a 512-token input with 96 new tokens. Middle, a synthetic retrieval test. Right, teacher-forced next-token predictions on 16,384 targets. None measures a commercial service.",
        width=505,
        size=10.1,
        leading=14.6,
        color="#B9C8CD",
        limit=740,
    )
    C.showPage()


SHAPES = [(1, 128), (1, 512), (1, 2048), (4, 512), (8, 128)]
big = indexed("direct/wave-summary.json")
small = indexed("direct/matched-small.json")


def throughput():
    section(
        2,
        "Direct comparison",
        "Faster, with a precision tradeoff",
        "The speed profile beat a compiled Windows build of vLLM in all 80 paired groups. With the original KV precision, the bounded head won all 48 single-request comparisons but trailed in the 32 batched groups.",
    )
    label(L, 186, "Paired throughput change vs Windows vLLM")
    legend(L + 4, 208, [("FP16 control", SLATE), ("Bounded head", TEAL), ("Speed profile", FIRE)])

    def graph_x(v):
        return 191 + ((v + 0.10) / 0.36) * 348

    for v in (-0.10, 0, 0.10, 0.20, 0.25):
        line(graph_x(v), 240, graph_x(v), 397, SLATE if v == 0 else RULE, 0.9 if v == 0 else 0.5)
        text(graph_x(v), 231, f"{v:+.0%}" if v else "0", 8.5, "mono", MUTED, "center")
    for i, (b, n) in enumerate(SHAPES):
        y = 255 + 32 * i
        text(L, y + 3, f"{b} × {n:,} tokens", 10, "mono")
        for j, (tag, col) in enumerate([("control", SLATE), ("bounded", TEAL), ("torch", FIRE)]):
            d = big[b, n, tag]
            yy = y - 9 + 9 * j
            x = graph_x(d["ratio"] - 1)
            line(graph_x(0), yy, x, yy, col, 1.8)
            dot(x, yy, col, 2.9)
            adj = 7 if d["ratio"] >= 1 else -7
            text(
                x + adj,
                yy + 2.7,
                f"{d['ratio'] - 1:+.1%}",
                8.1,
                "mono",
                col,
                "left" if adj > 0 else "right",
            )
    subtitle(435, "Generated tokens per second, including prompt processing")
    rows = []
    for b, n in SHAPES:
        data = [big[b, n, t] for t in ("vllm", "control", "bounded", "torch")]
        rows.append(
            [
                f"{b} × {n:,}",
                *[f"{d['out_tps']:.2f}" for d in data],
            ]
        )
    table(
        452,
        ["Batch × input", "vLLM", "Control", "Bounded", "Speed"],
        rows,
        [128, 84, 93, 94, 125],
        accents={3: TEAL, 4: FIRE},
    )
    para(
        L,
        637,
        "Each cell is the median of 16 groups from four launches. The chart uses the median of within-pair ratios. Each request generated 96 tokens with prefix reuse and draft lookup off.",
        size=10.4,
        leading=15,
        limit=673,
    )
    para(
        L,
        701,
        "All runs used the same 7B AWQ checkpoint. Speed uses INT8 KV, a fixed shortlist and segmented prompt accumulation. Bounded and control use FP16 KV and FP32 prompt accumulation.",
        size=10.4,
        leading=15,
        limit=733,
    )
    finish(2, "evidence/direct/wave-summary.json  /  docs/FOUR_WAY.md")


def latency():
    section(
        3,
        "Latency and agreement",
        "The first token and the last",
        "A user sees the first token before the whole response is ready. For concurrent requests, that delay depends on which prompt the scheduler admits first.",
    )
    subtitle(184, "Time to first token, 7B")
    rows = []
    for b, n in SHAPES:
        data = [big[b, n, t] for t in ("vllm", "control", "bounded", "torch")]
        rows.append(
            [
                f"{b} × {n:,}",
                *[f"{d['median_first_ms']:.1f}" for d in data],
            ]
        )
    table(
        201,
        ["Batch × input", "vLLM, ms", "Control, ms", "Bounded, ms", "Speed, ms"],
        rows,
        [112, 91, 101, 96, 124],
        accents={3: TEAL, 4: FIRE},
    )
    para(
        L,
        385,
        "Medians across requests. At 4 × 512, the median time until all four users had a first token was 674.6 ms for vLLM, 787.3 ms for bounded and 586.4 ms for speed.",
        size=10.2,
        leading=15,
        limit=410,
    )
    subtitle(441, "How often did the engine reproduce vLLM’s tokens?")
    for j, (tag, title) in enumerate(
        [("control", "Precision control"), ("bounded", "Bounded head"), ("torch", "Speed profile")]
    ):
        y = 469 + j * 42
        data = [big[b, n, tag] for b, n in SHAPES]
        a, b = sum(v["first_equal"] for v in data), sum(v["identical"] for v in data)
        text(L, y + 2, title, 10.6, "bold")
        for i, (v, col, lbl) in enumerate([(a, TEAL, "first"), (b, FIRE, "all 96")]):
            bar(171, y + 15 * i, v, 240, 277, col, 9)
            text(R, y + 15 * i + 3, f"{v}/240  {lbl}", 9.4, "mono", col, "right")
    para(
        L,
        600,
        "The bounded head reproduced all 240 control outputs and outpaced the control in all 80 groups. A different reduction order in vLLM or a change in numerical precision can select another token near a tie.",
        size=10.6,
        leading=15.6,
        limit=642,
    )
    note(
        673,
        "What this means for evaluation",
        "Matching a continuation measures reproducibility. Page 4 tests predictions with a fixed history. Page 14 compares actual math answers, and page 15 examines the bounded head.",
    )
    finish(3, "bench/direct.py  /  bench/sweep.py  /  240 requests per profile")


def quality():
    section(
        4,
        "Fidelity",
        "The cost of a smaller cache",
        "A separate implementation ran dense Transformers decoder layers on the same AWQ weights. Each method saw the same history at each position. These are next-token results on fresh WikiText-2 raw test windows.",
    )
    data = [
        *read("confirm-7b-control.json")["variants"],
        *read("confirm-7b-speed.json")["variants"],
    ]
    subtitle(182, "Relative change in perplexity versus dense 7B")
    label(L, 204, "Lower is better     /     paired 95% intervals")

    def xx(x):
        return 184 + (x + 0.5) * 48

    for v in [0, 1, 2, 3, 4, 5, 6]:
        line(xx(v), 231, xx(v), 351, SLATE if v == 0 else RULE, 0.8 if v == 0 else 0.45)
        text(xx(v), 223, f"{v}%", 8.5, "mono", SLATE, "center")
    for i, (v, col) in enumerate(zip(data, [SLATE, TEAL, FIRE])):
        y = 251 + i * 42
        d = v["prefill"]
        lo, hi = d["ppl_pct_block_ci95"]
        text(L, y + 3, ["FP16 control", "INT8 + refinement", "INT4 + refinement"][i], 10.4, "bold")
        line(xx(lo), y, xx(hi), y, col, 2)
        for z in (lo, hi):
            line(xx(z), y - 4, xx(z), y + 4, col, 1)
        dot(xx(d["ppl_pct"]), y, col, 4)
        text(R, y + 3, f"{d['ppl_pct']:+.3f}%", 9.6, "mono", col, "right")
    table(
        377,
        ["Configuration", "Perplexity", "Agreement", "Top-1 hit", "Cache B/token"],
        [
            [
                title,
                f"{r['prefill']['ppl']:.4f}",
                f"{r['prefill']['argmax_equal']:.2%}",
                f"{r['prefill']['top1']:.2%}",
                f"{r['kv_bytes_token']:,}",
            ]
            for title, r in zip(["Control", "Speed / INT8", "Optional INT4"], data)
        ],
        [116, 94, 98, 87, 129],
        step=28,
        accents={2: TEAL},
    )
    para(
        L,
        514,
        "Reference perplexity was 13.9002. Agreement counts the same highest-scoring token as the reference. Top-1 hit counts predictions that match the actual next token. Cache bytes include scales across all layers, excluding weights, indexes and scratch space.",
        size=10.3,
        leading=15,
        limit=563,
    )
    two(
        596,
        (
            "How we held out data",
            "The 32 original test windows informed development. We excluded them and selected 64 new, nonoverlapping blocks. Each provided 256 next-token targets. A separate pass replayed 16 suffix positions per block through the decode graphs.",
        ),
        (
            "What the interval measures",
            "We resampled whole blocks in matched pairs 10,000 times. This measures variation across the sampled text. It cannot establish that a continuation is factually correct, or that the result transfers to other models or applications.",
        ),
        718,
    )
    finish(4, "evidence/confirm-7b-{control,speed}.json  /  bench/reference.py")


def correction():
    section(
        5,
        "Failure analysis",
        "The keys broke first",
        "Our first 4-bit cache looked promising in isolated kernel tests. It failed when connected to Qwen. The cache spent most of its limited range representing a large predictable component of each key.",
    )
    subtitle(184, "Highest-scoring token agreement, development sample")
    legend(L + 4, 209, [("Initial key storage", SLATE), ("Rotated offset removed", TEAL)])
    orig = read("quality-7b-v1.json")["variants"]
    centered = read("quality-7b-rotary.json")["variants"]
    for i, kind in enumerate(["int8", "int4"]):
        y = 248 + i * 65
        text(L, y + 13, kind.upper(), 11, "bold")
        for j, (src, col) in enumerate([(orig, SLATE), (centered, TEAL)]):
            r = next(v for v in src if v["head"] == "fp16" and v["kv"] == kind)
            a = r["prefill"]["argmax_equal"]
            bar(130, y + 21 * j, a, 1, 358, col, 12)
            text(R, y + 21 * j + 3, f"{a:.2%}", 10, "mono", col, "right")
    para(
        L,
        368,
        "Both runs used the original output head. On these 8,192 diagnostic targets, INT4 perplexity fell from 43,225.53 to 14.98 after correction. The correction repaired the quantizer. The reference still had lower perplexity.",
        size=10.3,
        leading=15.2,
        limit=408,
    )
    rect(L, 427, R - L, 84, INK)
    text(L + 16, 452, "Store", 10, "bold", MINT)
    text(L + 100, 452, "quantize( key[t] - rotate( bias, t ) )", 11.3, "mono", PAPER)
    line(L + 16, 467, R - 16, 467, "#455058")
    text(L + 16, 491, "Read", 10, "bold", ORANGE)
    text(L + 100, 491, "dequantize( page[slot] ) + rotate( bias, t )", 11.3, "mono", PAPER)
    para(
        L,
        538,
        "The position t belongs to the sequence. A physical slot can be recycled, scattered or shared, so its address cannot supply the rotation. The kernel uses the existing bias vector and rotary tables without storing a second array of full-size keys.",
        size=10.6,
        leading=15.8,
        limit=595,
    )
    note(
        638,
        "Related work",
        "The offset mechanism is described in Local Affine Quantization for KV Caches (arXiv 2612.03029). Earlier results on key and value asymmetry include KIVI (arXiv 2402.02750). Our contribution here is the fused implementation, its integration with paged storage and a measured failure analysis on this machine.",
        711,
    )
    finish(5, "evidence/quality-7b-v1.json  /  evidence/quality-7b-rotary.json")


def memory():
    section(
        6,
        "Memory hierarchy",
        "Where the weights live",
        "The 7B checkpoint contains 5.57 GB of tensor data. Its two large vocabulary matrices are useful in different ways. Moving work across the PCIe link only pays when the engine can avoid a much larger read.",
    )
    label(L, 185, "Highest measured PyTorch allocation, direct 7B trials")
    for i, (tag, name, col) in enumerate(
        [
            ("vllm", "vLLM", SLATE),
            ("control", "Control", SLATE),
            ("bounded", "Bounded", TEAL),
            ("torch", "Speed", FIRE),
        ]
    ):
        y = 211 + i * 31
        v = max(b["peak_allocated_mib"] for (a, z, t), b in big.items() if t == tag)
        text(L, y + 3, name, 10, "bold")
        bar(128, y, v, 8192, 350, col, 16)
        text(R, y + 3, f"{v / 1024:.2f} GiB", 10, "mono", col, "right")
    para(
        L,
        342,
        "These counters cover PyTorch allocations. The port reserved more KV capacity. Torch uses file-backed input embeddings. The two faster profiles also pin the original output matrix in RAM. Total machine memory is higher.",
        size=10.4,
        leading=15.2,
        limit=391,
    )
    subtitle(421, "Speed profile, two passes per output token")
    rect(L, 443, R - L, 104, WASH)
    columns = [
        ("152,064 rows", "INT4 score on GPU"),
        ("64 candidates", "FP16 rows over PCIe"),
        ("1 token", "Greedy selection"),
    ]
    for i, (a, b) in enumerate(columns):
        x = L + 14 + 175 * i
        text(x, 484, a, 14, "bold", TEAL if i == 1 else INK)
        text(x, 506, b, 9.4, "book", SLATE)
        if i < 2:
            line(x + 128, 482, x + 151, 482, FIRE, 1.3)
            line(x + 146, 477, x + 151, 482, FIRE, 1.3)
            line(x + 146, 487, x + 151, 482, FIRE, 1.3)
    two(
        584,
        (
            "Input embeddings",
            "The engine reads the requested rows from the checkpoint on the CPU. The current loader maps these inputs read-only to reduce Windows commit pressure. It sends only those rows to the GPU.",
        ),
        (
            "Vocabulary projection",
            "A pinned 1,039.5 MiB host copy provides the 64 selected rows. That is 448 KiB per query. Scores outside the shortlist remain approximate, so this method can miss the correct candidate or change sampling probabilities.",
        ),
        712,
    )
    finish(6, "torch_gpu/refine.py  /  torch_gpu/kernels/refine.cu  /  evidence/direct")


def scheduling():
    section(
        7,
        "Scheduling",
        "Which request goes next?",
        "A pool of 68 physical pages serves up to eight active requests. The scheduler prices each extra busy page, uses measured prompt costs and limits how often another request can pass the oldest one.",
    )
    data = read("queue-stable.json")["results"]

    def med(scenario, policy, warm, key):
        return median(
            v[key]
            for v in data
            if v["scenario"] == scenario and v["policy"] == policy and v["warm"] == warm
        )

    subtitle(183, "Fixed-order mode, median group throughput")
    rows = []
    for s in ("shared", "mixed", "distinct"):
        for w in [False, True]:
            rows.append(
                [
                    f"{s.capitalize()} / {'warm' if w else 'cold'}",
                    *[
                        f"{med(s, p, w, 'output_tps'):.1f}"
                        for p in ("no-share", "fifo", "prefix", "adaptive")
                    ],
                ]
            )
    table(
        203,
        ["16 requests", "No reuse", "FIFO", "Prefix first", "Adaptive"],
        rows,
        [156, 92, 75, 103, 98],
        accents={4: TEAL},
    )
    para(
        L,
        418,
        "Units are output tokens/s. A warm group repeats the same traffic after a full pass. The no-reuse baseline uses FIFO. Each figure is the median of three seeded arrival orders. All variants pay for prompt processing.",
        size=10.5,
        leading=15.4,
        limit=459,
    )
    subtitle(489, "Where prefix priority won")
    mixed = med("mixed", "adaptive", False, "output_tps")
    prefix = med("mixed", "prefix", False, "output_tps")
    para(
        L,
        512,
        f"On cold mixed traffic, longest-prefix-first served {prefix:.1f} tokens/s versus {mixed:.1f} for the adaptive policy. A waiting-time bound can give up cache hits. With distinct cold prompts, prefix lookup provides little benefit. These are synthetic bursts, not traces from a production service.",
        size=10.6,
        leading=15.7,
        limit=565,
    )

    def exact(rows):
        result = defaultdict(set)
        for v in rows:
            for idx, r in enumerate(v["rows"]):
                result[v["scenario"], v["seed"], v["warm"], idx].add(r["sha256"])
        return sum(len(s) == 1 for s in result.values())

    fast = exact(read("queue-fp16_64.json")["results"])
    strict = exact(data)
    note(
        611,
        "A separate mode for repeatable experiments",
        f"All four policies emitted the same token IDs for {strict}/288 requests with fixed reduction order, versus {fast}/288 in the fast run. The fixed mode uses FP32 prompt accumulation and one attention reduction shape across chunk boundaries. This check covers the measured 7B traces only.",
        699,
    )
    finish(7, "evidence/queue-stable.json  /  evidence/queue-fp16_64.json")


def tier():
    section(
        8,
        "Prefix reuse",
        "Keeping evicted work in RAM",
        "The GPU cache can fit one whole document in this experiment. A second Rust index tracks complete prefixes in a 128 MiB memory slab. A CUDA kernel transfers the original packed bytes and scales between the two tiers.",
    )
    d = read("tier-7b.json")
    groups = d["results"]

    def cells(s, m):
        return [v for v in groups if v["scenario"] == s and v["mode"] == m]

    def sec(s, m):
        return median(v["seconds"] for v in cells(s, m))

    subtitle(181, "Elapsed time for 16 requests, lower is better")
    legend(L + 4, 207, [("GPU only", SLATE), ("Copy all", FIRE), ("Adaptive staging", TEAL)])
    maximum = max(r["seconds"] for r in groups)
    for i, (scenario, label_) in enumerate(
        [("churn", "Four documents"), ("unique", "All distinct"), ("resident", "One repeated")]
    ):
        y = 244 + 82 * i
        text(L, y + 18, label_, 10.3, "bold")
        for j, (s, col) in enumerate([("gpu", SLATE), ("always", FIRE), ("adaptive", TEAL)]):
            t = sec(scenario, s)
            bar(166, y + j * 15, t, maximum, 345, col, 9)
            text(R, y + j * 15 + 3, f"{t:.2f}s", 9.3, "mono", col, "right")
    para(
        L,
        476,
        "Four passes, 513 prompt tokens, 16 output tokens per request. The GPU had 64 pages of 16 positions. The cases test churn, wasted backups and prefixes already resident on the device. Bars are medians across three rounds.",
        size=10.5,
        leading=15.5,
        limit=522,
    )
    two(
        565,
        (
            "Admission is separate from lookup",
            "The default archive policy waits for a repeated signature or a useful existing hit. It weighs observed copy time against estimated prefill work. A short signature can influence whether data gets saved. Reuse requires an exact tenant and token match.",
        ),
        (
            "What fits",
            "A restored request still needs enough GPU pages for its entire lifetime. The host tier avoids recomputing previously seen input. It cannot extend a single request beyond the device pool. Copying everything can be faster when every document returns.",
        ),
        715,
    )
    finish(8, "evidence/tier-7b.json  /  torch_gpu/archive.py")


def drafting():
    section(
        9,
        "Optional acceleration",
        "Verify a whole phrase at once",
        "When text repeats, a suffix lookup can guess the next few tokens from the same request. The model verifies all proposed positions in parallel. It accepts only the matching run and its first target correction.",
    )
    label(L, 181, "Median decode tokens/s    /    7B, three repeats per task")
    legend(L + 4, 204, [("Normal decode", SLATE), ("Up to seven proposals", FIRE)])
    d = read("lookahead-7b.json")["rows"]
    pairs = [
        ("verbatim", "Copy a passage"),
        ("edit", "Rename a function"),
        ("inventory", "Complete records"),
        ("json", "Generate JSON"),
        ("code", "Write new code"),
        ("math", "Arithmetic"),
        ("general", "Explain a sunset"),
        ("summarize", "Summarize"),
    ]
    for i, (key, name) in enumerate(pairs):
        y = 238 + i * 39
        text(L, y + 5, name, 10.2, "bold")
        rates = [
            median(t["decode_tps"] for t in d if t["category"] == key and t["width"] == w)
            for w in (0, 7)
        ]
        for j, (r, col) in enumerate(zip(rates, [SLATE, FIRE])):
            bar(161, y + j * 10, r, 680, 277, col, 7)
            text(445, y + j * 10 + 3, f"{r:5.1f}", 8.7, "mono", col)
        text(R, y + 7, f"{rates[1] / rates[0]:.2f}×", 10.2, "bold", INK, "right")
    para(
        L,
        571,
        "All 24 paired trials produced the same generated IDs with and without the draft. Those repeats cover eight distinct prompts. The graph excludes prefill and the first predicted token. Each prompt generated at most 96 tokens.",
        size=10.7,
        leading=15.4,
        limit=619,
    )
    note(
        651,
        "Why this is off by default",
        "Ordinary explanations and summaries offered little text to reuse. The large copy speedup is specific to an unusually predictable passage. The engine skips lookup for stochastic sampling, competing work and temporarily after repeated misses.",
        718,
    )
    finish(9, "evidence/lookahead-7b.json  /  torch_gpu/lookahead.py")


def length_page():
    section(
        10,
        "Long context",
        "Finding one label in 32,000 tokens",
        "We inserted one named crate into a synthetic warehouse log. The surrounding entries contained other names and labels. The model had to return only the requested label, with no retrieval system or external tool.",
    )
    d = read("retrieval-7b-v2.json")
    data = d["results"]
    label(L, 184, "Median time to first token, seconds")
    for i, n in enumerate([512, 4096, 8192, 16384, 32000]):
        y = 219 + i * 36
        group = [s for s in data if s["length"] == n]
        secs = median(r["ttft_ms"] for r in group) / 1000
        text(L, y + 3, f"{n:,}", 10.2, "mono")
        bar(118, y, secs, 20, 302, FIRE, 12)
        text(475, y + 3, f"{secs:.2f}s", 10, "mono", INK, "right")
        text(R, y + 3, f"{sum(r['exact'] for r in group)}/3 exact", 9.2, "mono", TEAL, "right")
    subtitle(414, "The three longest requests")
    table(
        432,
        ["Insertion", "Expected", "Returned", "First token", "Peak GPU*"],
        [
            [
                f"{r['depth']:.0%}",
                r["expected"],
                r["output"],
                f"{r['ttft_ms'] / 1000:.2f}s",
                f"{r['peak_allocated_mib'] / 1024:.2f} GiB",
            ]
            for r in data
            if r["length"] == 32000
        ],
        [85, 98, 105, 119, 117],
        step=26,
        accents={2: TEAL},
    )
    para(
        L,
        558,
        "* Peak PyTorch allocation, excluding allocator reserve and driver memory. The KV tensor pool used %.1f MiB. Every request began with an empty sequence. The labels were placed near the start, midpoint and end of the filler."
        % d["gpu_kv_mib"],
        size=10.2,
        leading=14.9,
        limit=606,
    )
    note(
        647,
        "Scope of the result",
        "This verifies one synthetic retrieval task at five lengths. It says little about reasoning with many relevant passages. The initial attempt stopped to preserve Windows memory headroom. A read-only embedding map and bounded scratch retention enabled the full run.",
        714,
    )
    finish(10, "evidence/retrieval-7b-v2.json  /  bench/retrieval.py")


def http_page():
    section(
        11,
        "Independent checks",
        "Changing the baseline",
        "The direct trial measures token IDs returned inside a process. This second test starts real servers on loopback and streams text. It compares the same model family with different weight formats.",
    )
    subtitle(182, "Streaming 64 tokens from a repetitive inventory prompt")
    rows = []
    for n in (128, 512, 2048):
        for label_, tag in [("llama.cpp", "llama.cpp"), ("Torch", "torch-gpu")]:
            r = next(
                t
                for t in read("paired-7b-tiled.json")["summary"]
                if t["engine"] == tag and t["prompt"] == n
            )
            rows.append(
                [
                    label_,
                    f"{n:,}",
                    f"{r['ttft_ms']['median']:.1f}",
                    f"{r['decode_tps']['median']:.1f}",
                    f"{r['elapsed_ms']['median']:.1f}",
                ]
            )
    table(
        200,
        ["Engine", "Input", "First, ms", "Decode tok/s", "Total, ms"],
        rows,
        [116, 79, 105, 126, 98],
        step=26,
        accents={3: TEAL},
    )
    para(
        L,
        404,
        "All 48 paired text digests matched. Each cell has 16 trials after warmup. llama.cpp b13732 used the CUDA build with Q4_K_M GGUF and FP16 KV. The local AWQ engine used INT8 KV. Repetitive continuations favor agreement, and these results do not isolate implementation.",
        size=10.5,
        leading=15.7,
        limit=453,
    )
    subtitle(487, "What happened on the 0.5B model?")
    s = small[8, 128, "torch"]
    para(
        L,
        510,
        "Both engines used FP16 KV and output weights. Torch led two of five workload medians, including a near tie at 512 tokens. At eight simultaneous 128-token prompts it returned %.0f tokens/s versus %.0f on Windows vLLM. At a single 2,048-token prompt, Torch trailed by about 5%%."
        % (s["out_tps"], small[8, 128, "vllm"]["out_tps"]),
        size=10.6,
        leading=15.4,
        limit=570,
    )
    note(
        607,
        "Kernel speed is a separate question",
        "Against two historical vLLM 0.24.0 CUDA attention kernels, the local FP16 layer won 14 of 20 shapes, including no wins at 64 tokens. Centered INT8 won four. Those kernels were retired upstream. The current Windows engine comparison used FlashAttention 2 instead.",
        694,
    )
    finish(11, "evidence/paired-7b-tiled.json  /  docs/UPSTREAM_ATTENTION.md")


def methods():
    section(
        23,
        "Methods and sources",
        "How to check the result",
        "Start with the records behind the charts. From the repository root, the first two commands use only the Python standard library. The third also uses NumPy to repeat the statistical resampling.",
    )
    rect(L, 169, R - L, 81, INK)
    for i, cmd in enumerate(
        [
            "python -m bench.verify",
            "python -m bench.sweep",
            "python -m bench.verify --bootstrap",
        ]
    ):
        text(L + 17, 191 + 21 * i, cmd, 10.8, "mono", MINT if i == 2 else WHITE)
    subtitle(283, "Machine and software")
    para(
        L,
        305,
        "NVIDIA GeForce RTX 3070, 8 GiB. AMD Ryzen 7 5800X. Windows x64. Driver 621.01. Python 3.12. Logical processors 4, 5, 12 and 13 were excluded from the experiment workers. Ordinary desktop services stayed active.",
        size=10.5,
        leading=15.6,
        limit=350,
    )
    para(
        L,
        365,
        "Both direct engines used PyTorch 2.14.1 and CUDA 13.2. The vLLM 0.36.0 community port ran TorchInductor, Marlin and FlashAttention 2. An untimed, sliced conversion matched the original helper on all four packed shapes. Torch packed disjoint prompts. Other experiments used PyTorch 2.11.0 with CUDA 12.8.",
        size=10.5,
        leading=15.6,
        limit=430,
    )
    subtitle(465, "Evidence and related work")
    links = [
        (
            "Qwen2.5-7B-Instruct-AWQ",
            "Public checkpoint",
            "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ",
        ),
        (
            "Salesforce WikiText",
            "Evaluation text",
            "https://huggingface.co/datasets/Salesforce/wikitext",
        ),
        ("GSM8K", "Main test split", "https://huggingface.co/datasets/openai/gsm8k"),
        (
            "Qwen2.5-14B-Instruct-AWQ",
            "Staged checkpoint",
            "https://huggingface.co/Qwen/Qwen2.5-14B-Instruct-AWQ",
        ),
        (
            "SystemPanic v0.36.0",
            "Windows community release",
            "https://github.com/SystemPanic/vllm-windows/releases/tag/v0.36.0",
        ),
        (
            "llama.cpp b13732",
            "CUDA server comparator",
            "https://github.com/ggml-org/llama.cpp/releases/tag/b13732",
        ),
        ("PagedAttention and KV sharing", "arXiv 2309.06180", "https://arxiv.org/abs/2309.06180"),
        ("Local affine quantization", "arXiv 2612.03029", "https://arxiv.org/abs/2612.03029"),
        (
            "Prompt lookup decoding",
            "Draft proposal mechanism",
            "https://github.com/apoorvumang/prompt-lookup-decoding",
        ),
    ]
    for i, (a, b, url) in enumerate(links):
        y = 489 + i * 20
        line(L, y + 7, R, y + 7)
        text(L, y, a, 10.1, "bold", TEAL)
        text(R, y, b, 9.2, "mono", SLATE, "right")
        C.linkURL(url, (L, H - y - 5, R, H - y + 14), relative=0, thickness=0)
    para(
        L,
        677,
        "The implementation, tests and report were produced with AI assistance. The measurements come from one shared machine and have not been independently peer reviewed. For launch commands, versions, raw trials and failed pilots, see the repository guides below.",
        size=10.4,
        leading=15.3,
        limit=721,
    )
    finish(23, "docs/REPRODUCE.md  /  docs/FOUR_WAY.md  /  evidence/")


if __name__ == "__main__":
    import report_supplement as extra

    view = sys.modules[__name__]
    for page in [
        cover,
        throughput,
        latency,
        quality,
        correction,
        memory,
        scheduling,
        tier,
        drafting,
        length_page,
        http_page,
        lambda: extra.flash(view),
        lambda: extra.mixed(view),
        lambda: extra.task_answers(view),
        lambda: extra.bounded(view),
        lambda: extra.staged(view),
        lambda: extra.reservation(view),
        lambda: extra.demand(view),
        lambda: extra.prompt_tiles(view),
        lambda: extra.traffic(view),
        lambda: extra.placement(view),
        lambda: extra.factors(view),
        methods,
    ]:
        page()
    C.save()
    print(DEST)
