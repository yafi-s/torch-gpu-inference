"""Additional evidence sections for the vector report.

These functions receive the report's drawing helpers as an explicit namespace.
"""

from statistics import median


def flash(r):
    r.section(
        12,
        "Current CUDA operator",
        "When compression costs time",
        "We also tested the installed FlashAttention 2 operator from vLLM 0.36. Each trial evaluates one new token through a single attention layer, with synthetic queries and shuffled 16-token pages.",
    )
    records = [r.read("flash-rtx3070" + suffix + ".json")["rows"] for suffix in ("", "-reverse")]
    fields = [
        ("vllm_fa2_fp16", "FlashAttention 2"),
        ("local_fp16", "Torch FP16"),
        ("centered_int8", "Torch INT8"),
        ("centered_int4", "Torch INT4"),
    ]
    r.subtitle(186, "One long-context case, lower is faster")
    r.label(r.L, 211, "Eight requests, 8,192 tokens each, 28 query heads, head size 128")
    trial = next(
        v for v in records[0] if (v["batch"], v["tokens"], v["head_dim"]) == (8, 8192, 128)
    )
    for i, (tag, name) in enumerate(fields):
        y = 240 + 33 * i
        color = [r.SLATE, r.TEAL, r.FIRE, r.FIRE][i]
        r.text(r.L, y + 3, name, 10, "bold")
        r.bar(165, y, trial["median_us"][tag], 500, 242, color, 12)
        r.text(480, y + 3, f"{trial['median_us'][tag]:.1f} µs", 9.5, "mono", color, "right")
        r.text(r.R, y + 3, f"{trial['kv_bytes'][tag] / 2**20:.0f} MiB", 9.5, "mono", r.INK, "right")
    r.para(
        r.L,
        376,
        "Memory labels include the allocated key and value arrays and their scales. They exclude computation scratch, page tables and model weights. A smaller page payload can require more work to unpack and reconstruct.",
        size=10.4,
        leading=15,
        limit=417,
    )
    r.subtitle(455, "All 20 shapes, two seeds and reversed order")
    data = []
    for tag, name in fields[1:]:
        sets = []
        for rows in records:
            sets.append(
                {
                    (v["batch"], v["tokens"], v["head_dim"]): v["median_paired_fa2_over_local"][tag]
                    for v in rows
                }
            )
        wins = sum(min(sets[0][k], sets[1][k]) > 1 for k in sets[0])
        error = max(v["total_vs_original_fp32"][tag]["max_abs"] for rows in records for v in rows)
        data.append(
            [name, f"{wins}/20", *[f"{median(s.values()):.3f}×" for s in sets], f"{error:.6f}"]
        )
    r.table(
        472,
        ["Kernel", "Won both", "Run 1", "Run 2", "Max error"],
        data,
        [129, 93, 87, 87, 128],
        step=26,
        accents={1: r.TEAL},
    )
    r.para(
        r.L,
        601,
        "Ratios divide FlashAttention latency by local latency. Values above one favor the local kernel. Error is the largest absolute deviation from FP32 attention on the original uncompressed inputs.",
        size=10.5,
        leading=15.2,
        limit=648,
    )
    r.note(
        674,
        "Why the whole engine can still be faster",
        "The INT8 layer lost more often than it won. The full engine also changes weight traffic, vocabulary projection, batching and prefill. Its speed cannot be attributed to this kernel alone.",
        726,
    )
    r.finish(12, "docs/FLASH_COMPARE.md  /  bench/flash_compare_stats.py")


def mixed(r):
    r.section(
        13,
        "Layer precision",
        "Spend the bits where they help",
        "Lower one layer at a time from eight bits to four. Measure how far the next-token distribution moves on validation text. Keep eight bits in the most sensitive layers. Then score the allocation on 64 fresh test windows.",
    )
    doc = r.read("layer-eval-7b.json")
    sm = r.read("layer-eval-small.json")
    order = doc["rank"]["order"]
    r.label(r.L, 184, "7B, one tile per layer, from input to output")
    r.legend(r.L + 4, 207, [("INT8, more sensitive", r.TEAL), ("INT4, less sensitive", r.FIRE)])
    width = (r.R - r.L) / 28
    for idx in range(28):
        r.rect(r.L + idx * width, 226, width - 1.7, 30, r.FIRE if idx in order[:14] else r.TEAL)
        r.text(r.L + (idx + 0.5) * width - 1, 245, idx, 8.1, "mono", r.WHITE, "center")
    r.para(
        r.L,
        281,
        "Half the layers in each format consume 87.5 MiB per 4,096 token positions on 7B. An all-INT8 cache consumes 115.5 MiB. All rows below use the same FP16 output head.",
        size=10.5,
        leading=15.2,
        limit=311,
    )
    r.subtitle(341, "At equal memory cost, does the choice of layer matter?")

    def lookup(d):
        return {v["plan"]: v for v in d["variants"]}

    lg, small = lookup(doc), lookup(sm)
    rows = []
    for key, name in [
        ("ranked50", "Sensitivity rank"),
        ("even50", "Alternating"),
        ("random11", "Random 11"),
        ("random23", "Random 23"),
        ("random37", "Random 37"),
    ]:
        rows.append(
            [
                name,
                *[
                    measure
                    for x in [lg, small]
                    for measure in [
                        f"{x[key]['prefill']['ppl']:.3f}",
                        f"{x[key]['prefill']['argmax_equal']:.2%}",
                    ]
                ],
            ]
        )
    r.table(
        360,
        ["Half INT4", "7B PPL", "7B agree", "0.5B PPL", "0.5B agree"],
        rows,
        [135, 85, 97, 94, 113],
        step=26,
        accents={2: r.TEAL, 4: r.TEAL},
    )
    r.para(
        r.L,
        541,
        "Ranking beat alternating by 0.70% in perplexity on 7B, and by 4.00% on 0.5B. It preserved more top choices than the other four allocations. On 7B all three random allocations nevertheless achieved lower perplexity.",
        size=10.7,
        leading=15.6,
        limit=593,
    )
    r.note(
        627,
        "Choose the objective before the profile",
        "The ranking minimizes distribution change for each layer in isolation. That need not minimize joint loss after 14 changes. Keep INT8 when the memory budget permits. The absolute scores are specific to this sample and cannot be compared directly with page 4.",
        711,
    )
    r.finish(13, "docs/CACHE_BUDGET.md  /  evidence/layer-eval-{7b,small}.json")


def task_answers(r):
    r.section(
        14,
        "Task accuracy",
        "Did the final answer change?",
        "Two local 7B profiles answered all 1,319 GSM8K test questions. Each got the same zero-shot prompt, greedy decoding and at most 512 output tokens. There were no calculators, examples, drafts or answer retries.",
    )
    data = r.read("answers/summary.json")
    a, b = data["strict"], data["diagnostic"]
    r.subtitle(180, "A strict score and a format diagnostic")
    rows = []
    for key, title in [("strict", "Required final line"), ("diagnostic", "Last number")]:
        rec = data[key]
        rows.append(
            [
                title,
                *[
                    f"{rec[p]['correct']:,} / {rec[p]['correct'] / 1319:.2%}"
                    for p in ("control", "speed")
                ],
                f"{rec['speed_minus_control_pp']:+.2f} pp",
            ]
        )
    r.table(
        198,
        ["Rule", "Control", "Speed", "Difference"],
        rows,
        [155, 126, 126, 117],
        step=27,
        accents={2: r.TEAL},
    )
    r.para(
        r.L,
        300,
        "The primary rule requires a separate final line beginning with four hash marks. Both profiles missed the requested format 216 times. The diagnostic accepts the last number on the last line, which can misread an answer. Neither profile reached its token cap.",
        size=10.4,
        leading=15,
        limit=337,
    )
    r.subtitle(370, "Paired difference in percentage points")

    def px(x):
        return 185 + (x + 2.25) * 77

    for v in (-2, -1, 0, 1, 2):
        color = r.FIRE if v == -2 else r.SLATE if not v else r.RULE
        r.line(px(v), 400, px(v), 477, color, 1.1 if v in (0, -2) else 0.6)
        r.text(
            px(v),
            392,
            f"{v:+.0f}" if v else "0",
            8.5,
            "mono",
            color if v in (0, -2) else r.MUTED,
            "center",
        )
    for rec, name, y in [(a, "Required line", 422), (b, "Last number", 460)]:
        lo, hi = rec["ci95_pp"]
        r.text(r.L, y + 3, name, 10, "bold")
        r.line(px(lo), y, px(hi), y, r.TEAL, 2)
        for x in [lo, hi]:
            r.line(px(x), y - 4, px(x), y + 4, r.TEAL, 1.2)
        r.dot(px(rec["speed_minus_control_pp"]), y, r.TEAL, 4)
        r.text(px(lo) - 6, y + 3, f"{lo:+.2f}", 8.5, "mono", r.INK, "right")
        r.text(px(hi) + 6, y + 3, f"{hi:+.2f}", 8.5, "mono", r.INK)
    r.para(
        r.L,
        501,
        "Both 95% bootstrap intervals cross zero. The primary interval clears the prespecified lower limit of −2 points. This supports the tolerance on this sample. It leaves the direction of the difference uncertain.",
        size=10.5,
        leading=15.3,
        limit=541,
    )
    j = a["joint"]
    r.two(
        580,
        (
            "Which replies changed?",
            f"Both profiles were correct on {j['both_correct']} questions. Speed alone solved {j['speed_only']}, control alone solved {j['control_only']}, and both missed {j['both_wrong']}. Exactly {j['continuation_equal']} responses used the same generated tokens.",
        ),
        (
            "What this test can establish",
            "We compared two inference settings for one public model. The data may have appeared in training. The Windows vLLM port was not evaluated on this task, and other scoring rules can change accuracy.",
        ),
        704,
    )
    r.finish(14, "docs/ANSWERS_PROTOCOL.md  /  evidence/answers/summary.json")


def bounded(r):
    r.section(
        15,
        "Greedy selection",
        "How four rows can be enough",
        "Use an INT8 estimate for every output score. Keep any row whose upper limit can reach the best lower limit. Evaluate these possible winners again using the original FP16 weights, including all possible ties.",
    )
    data = r.read("bounded-7b.json")
    sel = data["selected"]
    r.label(r.L, 186, "Illustration of the filtering rule, three possible tokens")
    r.rect(r.L, 202, r.R - r.L, 116, r.WASH)
    cutoff = 344
    r.line(cutoff, 215, cutoff, 306, r.INK, 1)
    for i, (tag, a, b, c, col) in enumerate(
        [
            ("Candidate A", 344, 479, 408, r.TEAL),
            ("Candidate B", 290, 368, 331, r.TEAL),
            ("Discarded C", 203, 273, 248, r.SLATE),
        ]
    ):
        y = 228 + i * 31
        r.text(r.L + 14, y + 3, tag, 10.2, "bold", col)
        r.line(a, y, b, y, col, 2.1)
        for x in (a, b):
            r.line(x, y - 4, x, y + 4, col, 1.4)
        r.dot(c, y, col, 3.8)
        r.text(r.R - 13, y + 3, "Retry" if i < 2 else "Skip", 9.6, "mono", col, "right")
    r.para(
        r.L,
        340,
        "The vertical line is the highest guaranteed lower score. C cannot win. B could still beat A. The radius combines the measured reconstruction error in each row with a conservative allowance for rounding in both dot products.",
        size=10.4,
        leading=15,
        limit=380,
    )
    r.subtitle(409, "Captured GPU projection time in milliseconds")
    rows = []
    for e in data["timing"]:
        rows.append(
            [
                str(e["batch"]),
                f"{e['medians']['dense'] / 1000:.3f}",
                f"{e['medians']['bounded'] / 1000:.3f}",
                f"{e['paired_ratio']:.3f}×",
                f"{e['faster']}/64",
            ]
        )
    r.table(
        424,
        ["Batch", "Dense FP16", "Bounded", "Paired ratio", "Faster pairs"],
        rows,
        [77, 119, 111, 112, 105],
        step=24,
        accents={2: r.TEAL},
    )
    r.para(
        r.L,
        567,
        f"Across {data['n']:,} inputs and {data['rows_evaluated']:,} row scores, the screen needed a median of {sel['median']:.0f} original rows out of 152,064. The 99th percentile was {sel['p99']:.0f} and the maximum was {sel['max']}. A tie-heavy input could require every row.",
        size=10.3,
        leading=15,
        limit=606,
    )
    r.note(
        643,
        "What matched exactly",
        f"The INT8 estimate alone changed {data['checks']['unrefined_id_changes']} decisions. After retries every winning ID and score matched a full scan using the same reduction order. Other scores stay approximate. Use this path only for greedy selection. Different reduction orders can still disagree near a tie.",
        713,
    )
    r.finish(15, "docs/BOUNDED_HEAD.md  /  evidence/bounded-7b.json")


def staged(r):
    r.section(
        16,
        "Larger model",
        "A 14B model on the same card",
        "The 14B AWQ checkpoint uses three shards totaling nearly 10 GB. Keep 24 projection blocks on the card and load the other 24 through two alternating buffers. Every projection still runs on the GPU.",
    )
    d = r.read("staging-14b.json")
    stream = d["stream_layout"]
    r.label(r.L, 185, "Weight transfer per forward pass")
    r.rect(r.L, 204, r.R - r.L, 115, r.INK)
    for i, (s, k) in enumerate(
        [
            (f"{stream['file_bytes'] / 2**30:.2f} GiB", "File-backed blocks"),
            (f"{stream['pinned_staging_bytes'] / 2**20:.1f} MiB", "Pinned host buffers"),
            (f"{stream['device_staging_bytes'] / 2**20:.1f} MiB", "Device buffers"),
        ]
    ):
        x = r.L + 15 + 174 * i
        r.text(x, 249, s, 18, "bold", r.MINT if i == 0 else r.PAPER)
        r.text(x, 273, k, 9, "mono", "#DAE2E2")
        if i != 2:
            r.line(x + 120, 244, x + 151, 244, r.ORANGE, 1.3)
            for dy in [-4, 4]:
                r.line(x + 146, 244 + dy, x + 151, 244, r.ORANGE, 1.3)
    r.para(
        r.L,
        343,
        "A copy stream uploads the next block while the compute stream reads the current one. Events protect both host and device buffers. The vocabulary projection fetches selected FP16 rows from a read-only file view. Graph replay is disabled.",
        size=10.4,
        leading=15.2,
        limit=386,
    )
    r.subtitle(414, "128 input tokens and 16 output tokens per request")
    rows = []
    for b in (1, 4):
        trials = [t for t in d["trials"] if t["batch"] == b]
        rows.append(
            [
                str(b),
                f"{median(x for t in trials for x in t['ttft_ms']):.0f} ms",
                f"{median(t['total_tps'] for t in trials):.2f}",
                f"{trials[0]['projection_upload_bytes'] / 2**30:.2f} GiB",
                f"{max(t['allocated_mib'] for t in trials) / 1024:.2f} GiB",
            ]
        )
    r.table(
        433,
        ["Batch", "First token", "Total tok/s", "Uploads", "Peak tensors"],
        rows,
        [72, 110, 103, 116, 123],
        step=26,
        accents={2: r.TEAL},
    )
    r.para(
        r.L,
        535,
        "Each row uses three repeats, with zero prefix hits. Both batches transfer the same amount of projection data. The batch of four spreads that cost across four answers. The peak covers allocated PyTorch tensors during the timed runs.",
        size=10.3,
        leading=15.1,
        limit=577,
    )
    q = d["quality"]["prefill"]
    r.two(
        617,
        (
            "Does staging preserve the bytes?",
            "A 7B control with five blocks streamed matched the resident model’s repeated logit digests, chat outputs and all 160 generated IDs from the timed trials.",
        ),
        (
            "A separate 14B check",
            f"Against dense Transformers on the same AWQ checkpoint, {round(q['argmax_equal'] * q['n']):,} of 1,024 top choices matched. Perplexity increased {q['ppl_pct']:.2f}%. This was a small diagnostic sample.",
        ),
        715,
    )
    r.finish(16, "docs/LAYER_STREAMING.md  /  evidence/staging-14b.json")


def reservation(r):
    r.section(
        17,
        "Physical allocation",
        "When the queue fills too early",
        "Each of 16 requests can ask for 384 output tokens, even if its actual answer is a single number. Reserving every output page up front can prevent the GPU from working on those short requests together.",
    )
    doc = r.read("reservations/summary.json")
    fixed = [row for row in doc["rows"] if row["arithmetic"] == "stable"]
    names = ["Short answers", "Roomy pool", "Mixed replies", "Always hit cap"]
    r.subtitle(184, "Complete burst time, fixed arithmetic")
    r.legend(r.L + 4, 207, [("Full reservation", r.SLATE), ("Incremental growth", r.TEAL)])
    for i, (row, title) in enumerate(zip(fixed, names, strict=True)):
        y = 233 + i * 42
        r.text(r.L, y + 8, title, 10, "bold")
        for j, (key, color) in enumerate([("full", r.SLATE), ("elastic", r.TEAL)]):
            t = row[key]["elapsed_s"]
            r.bar(155, y + 12 * j, t, 4.1, 280, color, 8)
            r.text(485, y + 12 * j + 3, f"{t:.3f}s", 8.8, "mono", color, "right")
        r.text(
            r.R,
            y + 9,
            f"{row['median_ratio']:.2f}×",
            10,
            "mono",
            r.TEAL if row["median_ratio"] > 1 else r.FIRE,
            "right",
        )
    r.para(
        r.L,
        407,
        "Medians over three prompt sets per case. Divide full time by growth time within each pair to get the speed ratio. The tight arena had 48 pages, the roomy arena 256. Both used the same 7B weights and 16-token page layout.",
        size=10.4,
        leading=15.2,
        limit=446,
    )
    r.subtitle(477, "The cost can move to the middle of the answer")
    rows = []
    for title, t in zip(names, fixed, strict=True):
        rows.append(
            [
                title,
                *[
                    f"{t[p][f]:,.0f} ms"
                    for f in ("median_first_ms", "max_gap_ms")
                    for p in ("full", "elastic")
                ],
            ]
        )
    r.table(
        492,
        ["Workload", "First, full", "First, grow", "Max gap, full", "Max gap, grow"],
        rows,
        [128, 83, 94, 101, 118],
        step=23,
        accents={2: r.TEAL, 4: r.FIRE},
    )
    r.note(
        646,
        "Why full reservation remains available",
        "All 168 outputs matched. Growth let eight short answers start together. When every job used its full budget, younger jobs waited at page boundaries. The longest gap climbed from 49 ms to 1.82 seconds. The planner guarantees progress. It cannot guarantee a latency target.",
        722,
    )
    r.finish(17, "docs/RESERVATIONS.md  /  evidence/reservations/summary.json")


def demand(r):
    r.section(
        18,
        "Changing workload",
        "When a short answer turns long",
        "Use only the eight most recent reply lengths from the same tenant to decide how many pages to reserve. The true maximum still protects completion. A capped reply puts the estimator back in full-reservation mode.",
    )
    study = r.read("demand/summary.json")
    p = study["profiles"]
    r.subtitle(179, "How many requests received smaller initial allocations?")
    r.label(r.L, 203, "Estimate policy     /     24 replies per burst across three traces")
    keys = [("full", "Full"), ("elastic", "Incremental"), ("adaptive", "Estimated")]
    for j, group in enumerate(p["adaptive"]["curve"]):
        x = r.L + j * 88
        color = r.FIRE if group["phase"] == "detail" else r.TEAL
        r.text(x + 40, 229, f"{j + 1}   {group['phase'].upper()}", 9, "mono", color, "center")
        for k in range(24):
            r.rect(
                x + 1 + k % 6 * 13.4,
                240 + (k // 6) * 13,
                11.1,
                10,
                color if k < group["short"] else "#DEE4E2",
            )
        r.text(x + 40, 309, f"{group['short']}/24", 10.6, "bold", r.INK, "center")
    r.para(
        r.L,
        336,
        "The first two bursts asked for a number. Bursts three and four requested explanations. By burst four the estimator had switched entirely to full reservation. It took one more burst to return to short estimates.",
        size=10.6,
        leading=15.5,
        limit=377,
    )
    r.subtitle(409, "Across all 144 questions")
    rows = []
    for key, name in keys:
        d = p[key]
        rows.append(
            [
                name,
                f"{d['seconds']:.2f} s",
                f"{d['median_first_ms']:.0f} ms",
                f"{d['peak_gap_ms']:,.0f} ms",
                f"{d['waits']:,}",
            ]
        )
    r.table(
        427,
        ["Allocation", "Total time", "First token", "Worst gap", "Turns deferred"],
        rows,
        [118, 93, 92, 106, 115],
        step=26,
        accents={2: r.TEAL, 3: r.FIRE},
    )
    r.para(
        r.L,
        556,
        "The same 144 training-split GSM8K questions generated 9,493 tokens per policy. Every response matched across all three policies. Three orders rotated on a single 7B model using 48 pages and stable arithmetic. We tested serving behavior, without scoring the math.",
        size=10.3,
        leading=15.2,
        limit=606,
    )
    r.note(
        649,
        "Choose according to the wait that matters",
        "The estimate cut the longest gap by 68% relative to incremental growth. Full reservation was still far smoother. Total time for full and estimated reservations differed by about 0.05 seconds. There is no clear total-time gain here.",
        719,
    )
    r.finish(18, "docs/DEMAND.md  /  evidence/demand/summary.json")


def prompt_tiles(r):
    r.section(
        19,
        "Prompt attention",
        "A shorter wait for long prompts",
        "A 7B query head can read the original keys and values without making seven copies. A tiled CUDA kernel combines the partial attention results as it goes. It also avoids building a full mask for the incoming suffix.",
    )
    records = [r.read(f"long-prompt/case-{j:02d}.json") for j in range(15)]
    r.subtitle(182, "Time to first token in the paired retrieval test")
    r.legend(r.L + 4, 206, [("Repeated KV with SDPA", r.SLATE), ("Tiled CUDA", r.TEAL)])
    for j, n in enumerate([512, 4096, 8192, 16384, 32000]):
        pairs = [v["results"] for v in records if v["length"] == n]
        y = 233 + j * 38
        r.text(r.L, y + 8, f"{n:,}", 10.2, "mono")
        for i, (mode, color) in enumerate([("sdpa", r.SLATE), ("tiled", r.TEAL)]):
            ms = median(p[mode]["ttft_ms"] for p in pairs)
            r.bar(116, y + 11 * i, ms, 20000, 315, color, 8)
            r.text(490, y + 11 * i + 3, f"{ms / 1000:.2f} s", 9.3, "mono", color, "right")
        ratio = median(p["sdpa"]["ttft_ms"] / p["tiled"]["ttft_ms"] for p in pairs)
        r.text(r.R, y + 9, f"{ratio:.3f}×", 10, "mono", r.INK, "right")
    r.para(
        r.L,
        439,
        "All 15 pairs returned the same generated IDs and all 30 labels were correct. Both paths used the same file-backed head and no graph replay. This is a separate experiment from the 7B run on page 10. Ratios are medians within matched pairs.",
        size=10.4,
        leading=15,
        limit=480,
    )
    r.subtitle(509, "Three scales of the memory measurement")
    r.table(
        524,
        ["Scope", "Original", "Tiled"],
        [
            ["Attention only, 512 queries at 32,768 tokens", "499.75 MiB", "3.50 MiB"],
            ["Full model, peak tensors at 32,000 tokens", "5,069 MiB", "4,636 MiB"],
            ["KV pool, 2,001 pages with INT8 storage", "902.8 MiB", "902.8 MiB"],
        ],
        [305, 106, 113],
        step=23,
        accents={2: r.TEAL},
    )
    r.note(
        653,
        "What changed in the scores",
        "On the original 16,384-position text sample, top-token agreement with the dense reference was 99.22% versus 99.24% before tiling. Perplexity rose 0.50% versus the reference. The prompt arithmetic can change individual outputs.",
        719,
    )
    r.finish(19, "docs/PROMPT_ATTENTION.md  /  evidence/long-prompt")


def traffic(r):
    r.section(
        20,
        "Serving under load",
        "A request arrives every 150 ms",
        "One tenant sends 24 requests while the GPU is working. Each generates exactly 64 tokens. All engines have 2,560 usable positions and see exactly the same prefix hits. We count the wait from scheduled arrival.",
    )
    d = r.read("traffic/summary.json")["summary"]
    cells = {(v["engine"], v["scenario"]): v for v in d}
    methods = [("vllm", "vLLM Windows"), ("bounded", "Bounded"), ("torch", "Speed")]
    r.subtitle(181, "One recorded round, shared time scale")
    r.legend(
        r.L + 4, 204, [("Arrival to first token", "#96B9B6"), ("First token to completion", r.FIRE)]
    )
    for j, (arm, title) in enumerate(methods):
        trace = r.read(f"traffic/traffic-{arm}-1.json")["cases"]["arrivals"]["requests"]
        x = r.L + j * 177
        r.text(x, 229, title, 10.5, "bold")
        r.text(x + 163, 229, "0–8 s", 8, "mono", r.MUTED, "right")
        for i, q in enumerate(trace):
            y = 240 + i * 6.8
            begin, first, last = q["due"], q["stamps"][0], q["stamps"][-1]
            scale = 163 / 8000
            r.line(x, y + 2, x + 163, y + 2, r.RULE, 0.4)
            r.rect(x + begin * scale, y, (first - begin) * scale, 4.2, "#96B9B6")
            r.rect(x + first * scale, y, (last - first) * scale, 4.2, r.FIRE)
    r.subtitle(435, "All three rounds, 72 requests per engine")
    rows = []
    for key, title in methods:
        c = cells[key, "arrivals"]
        rows.append(
            [
                title,
                f"{c['tokens_per_s']:.1f}",
                f"{c['ttft_p95_ms'] / 1000:.2f} s",
                f"{c['max_gap_ms']:.0f} ms",
                f"{c['meets_target']}/72",
            ]
        )
    r.table(
        453,
        ["Engine", "Output tok/s", "First, p95", "Worst gap", "Met target"],
        rows,
        [130, 105, 92, 101, 96],
        step=24,
        accents={1: r.TEAL},
    )
    r.para(
        r.L,
        573,
        "Our illustrative target required a first token within one second and an average of at most 20 ms per subsequent token. Each engine reused 25% of incoming tokens. Only 49 of the 72 speed-profile responses matched all 64 vLLM IDs.",
        size=10.25,
        leading=15,
        limit=617,
    )
    r.note(
        651,
        "The other two traces",
        "Speed led vLLM by 18.8% on independent bursts and 9.5% on bursts sharing a 640-token prefix. Bounded trailed in all nine throughput comparisons, including the three arrival traces. The offline explorer links timing to each individual request.",
        718,
    )
    r.finish(20, "docs/TRAFFIC.md  /  bench/traffic_stats.py  /  evidence/traffic/")


def placement(r):
    r.section(
        21,
        "Model placement",
        "Which weights should stay on the card?",
        "The 14B model spends much of its time moving weights. Store eight FP16 scales and eight four-bit zero points in five 32-bit words. Then apply the vocabulary projection to 3,072 rows at a time using two alternating transfer slots.",
    )
    docs = [
        r.read(name)
        for name in (
            "staging-14b.json",
            "window-14b-32.json",
            "window-14b-36.json",
            "window-14b-40.json",
        )
    ]
    r.subtitle(187, "Fewer uploads, larger GPU payload")
    for i, d in enumerate(docs):
        y = 215 + 41 * i
        r.text(r.L, y + 4, f"{d['resident']} of 48", 11, "bold")
        t = d["trials"][0]
        movement = (t["projection_upload_bytes"] + t.get("vocabulary_upload_bytes", 0)) / 2**30
        r.bar(139, y - 5, d["weights_mib"] / 1024, 6, 243, r.TEAL, 10)
        r.bar(139, y + 10, movement, 60, 243, r.FIRE, 10)
        r.text(
            r.R, y - 2, f"{d['weights_mib'] / 1024:.2f} GiB on GPU", 9.4, "mono", r.TEAL, "right"
        )
        r.text(r.R, y + 13, f"{movement:.2f} GiB sent per group", 9.4, "mono", r.FIRE, "right")
    r.para(
        r.L,
        375,
        "The upper bars use a 6 GiB scale for resident model payload. The lower bars use a 60 GiB scale for body and output-weight uploads. Each timed group used 128 input tokens and 16 new tokens per request.",
        size=10.3,
        leading=15.4,
        limit=433,
    )
    r.subtitle(445, "Identical tokens across four placements")
    rows = []
    for d in docs:
        rows.append(
            [
                f"{d['resident']} / 48",
                d["head"].capitalize(),
                *[
                    f"{median(t['total_tps'] for t in d['trials'] if t['batch'] == b):.2f}"
                    for b in (1, 4)
                ],
                f"{max(t['allocated_mib'] for t in d['trials']) / 1024:.2f} GiB",
            ]
        )
    r.table(
        460,
        ["Resident", "Output path", "1, tok/s", "4, tok/s", "Peak tensors"],
        rows,
        [92, 114, 90, 90, 138],
        step=24,
        accents={3: r.TEAL},
    )
    r.para(
        r.L,
        602,
        "Each later run reproduced all 240 timed output IDs and repeated logit digests from page 16. Rates are medians of three trials. The metadata format, transfer policy and block placement changed together.",
        size=10.35,
        leading=14.7,
        limit=636,
    )
    r.note(
        669,
        "Fitting is optional",
        "The planner checks GPU space and Windows commit headroom before deciding how many blocks to retain. Other programs can still change the available memory at any moment.",
        721,
    )
    r.finish(21, "docs/PLACEMENT.md  /  bench/staging.py  /  torch_gpu/capacity.py")


def factors(r):
    r.section(
        22,
        "Controlled switches",
        "Where did the speed come from?",
        "Test all eight combinations of vocabulary scoring, KV storage and prompt arithmetic on the same 60 requests. Compare each switch four ways while holding the other two fixed. This experiment runs only the local 7B engine.",
    )
    results = r.read("factors/summary.json")
    r.subtitle(180, "Throughput change from one switch at a time")
    names = [("head", "Refine 64 rows"), ("kv", "INT8 cache"), ("prefill", "FP16 partials")]
    rows = []
    for key, name in names:
        entry = results["effects"][key]
        rows.append([name, *[f"{t['ratio'] - 1:+.1%}" for t in entry["shapes"]]])
    r.table(
        197,
        ["Switch", "1 × 128", "1 × 512", "1 × 2,048", "4 × 512", "8 × 128"],
        rows,
        [124, 76, 75, 91, 80, 78],
        step=24,
    )
    r.para(
        r.L,
        314,
        "Each cell uses 16 ratios of total output rates. A positive value means higher throughput. Each switch includes the resulting change in data movement. Small differences may reflect clock or scheduling variation.",
        size=10.3,
        leading=15,
        limit=354,
    )
    r.subtitle(384, "Eight configurations versus the original control")
    rows = []
    for key, d in results["cells"].items():
        change = r.read(f"factors/fidelity-{key}.json")["variants"][0]["prefill"]["ppl_pct"]
        rows.append(
            [
                "Refined" if key[0] == "1" else "FP16",
                "INT8" if key[1] == "1" else "FP16",
                "64-input FP16" if key[2] == "1" else "FP32",
                f"{d['ratio'] - 1:+.1%}",
                f"{d['first_equal']}/60",
                f"{d['identical']}/60",
                f"{change:+.3f}%",
            ]
        )
    r.table(
        398,
        ["Head", "KV", "Prompt sums", "Rate", "First ID", "All 96 IDs", "PPL vs ref."],
        rows,
        [78, 52, 101, 63, 64, 75, 91],
        step=22,
        accents={3: r.TEAL, 5: r.FIRE},
    )
    r.para(
        r.L,
        615,
        "Rates and output matches compare each row to the original control. The last column measures perplexity on the separate text sample from page 4 against the dense Transformers reference.",
        size=10.3,
        leading=14.9,
        limit=650,
    )
    r.note(
        675,
        "Scope of the comparison",
        "Each configuration had one process launch. The measured switches help isolate tradeoffs on this workload. Reusing the same prompts does not produce independent accuracy evidence.",
        721,
    )
    r.finish(22, "docs/FACTORS.md  /  bench/factors.py  /  evidence/factors/summary.json")
