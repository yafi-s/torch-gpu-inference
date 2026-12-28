# Prefix reuse and arrivals over time

The [four-way comparison](FOUR_WAY.md) measures cold, fixed-size batches. This follow-up asks how performance changes with the same physical token capacity, actual prefix reuse and requests arriving during a decode. Results apply to the measured three configurations on this machine. The inputs are controlled excerpts and synthetic arrival times, without network transport.

## Plan before the main measurements

Launch three implementations separately on the same RTX 3070, with identical Python, PyTorch and CUDA versions from the [compiled Windows comparison](MATCHED_STACK.md). Use the same pinned Qwen2.5-7B-Instruct-AWQ checkpoint and verified loading adapter. Keep 8 slots, a 512-token prompt budget per iteration, 2,560 maximum context and a shared cache of **160 usable pages of 16 positions**. The local implementation may also decode active requests within the same iteration. Equal position counts need different storage bytes.

The first vLLM setup pilot requested exactly 140 MiB. The port rejected it as only 2,544 usable positions. Its block manager reserves physical block zero as a placeholder. To match all 2,560 usable positions, allocate 161 FP16 blocks for the port, or 140.875 MiB. This is a pre-measurement change. Check the reported usable capacity and page size before accepting a run.

- The community Windows build of vLLM 0.36.0 uses automatic prefix caching, FCFS scheduling, TorchInductor, Marlin and FlashAttention 2.
- Torch bounded retains FP16 KV, FP32 prompt projection accumulation, the [bounded greedy head](BOUNDED_HEAD.md) and its original FP16 retry rows.
- Torch speed uses corrected INT8 KV, 64-input FP16 prompt partials and the INT4 vocabulary with 64 original FP16 row retries.

Both local arms use the new [tiled single-sequence attention](PROMPT_ATTENTION.md), prompt packing, FIFO scheduling, full reservations and the Rust prefix cache. No host prefix archive, adaptive reordering or draft proposals. No capacity bonus for compressing KV. Use a single tenant, greedy generation and 64 tokens per request, ignoring EOS. Prepared token IDs come from the same WikiText-2 validation corpus as the earlier serving work. Use fresh offsets seeded 720043 to 720045. Select disjoint source ranges within each trace, except for deliberate shared prefixes.

| Trace | Requests | Input length | Arrival times |
|---|---:|---|---|
| Independent | 16 | 768 unrelated tokens | All at zero |
| Shared | 16 | 640 common tokens followed by the same 128-token suffixes as the independent case | All at zero |
| Arrivals | 24 | 128, 512, 768, 256, 1,024, 384 repeated four times. Prompts of at least 512 tokens share 384 tokens with one of two documents. | Every 150 ms for 3.45 s |

A four-request warmup primes the scheduler. Clear each engine's prefix index before each trace. Each trace starts empty, so any hits have to be produced by that trace. Use the native API's reported hits and retain the per-request counters. The runtimes can choose different hit lengths or recompute work. Do not infer exact hardware reads from a hit count.

Use three independent rounds per engine. Rotate the engines through all launch positions, starting with vLLM, bounded and speed. Rotate the trace order within each process. Pilot index 0 checks setup, warmup and a six-request shared sample. Never mix pilots with measured launches. Only completed processes enter the comparison. Keep any partial measurements separately.

## Measurement boundary

At each scheduler step the driver submits every request whose scheduled arrival has passed. A GPU step already in progress can delay submission. Count this delay against the engine. Timestamp new IDs at return from the engine step for both implementations. When the queue is empty the driver waits for the next scheduled arrival. Include these gaps in total trace time. Exclude startup, input tokenization and detokenization. The direct timing boundary differs from the earlier study's local after-selection timestamps.

Report aggregate output tokens per second per trace, median and 95th percentile time to first token, longest emission gap, token-weighted prefix hits, first ID and full generated sequence agreement against the external baseline. Use the median of three whole-trace throughputs and within-round ratios. Pool request latencies by trace type across launches and use a linearly interpolated percentile. A separate illustrative service target counts requests with first-token time at most one second and average time between subsequent tokens at most 20 ms. The thresholds are local reporting choices. The longest pause may still be much higher than the per-request average. This is a small, single-device study, so report losses without claiming general queueing or production guarantees.

## Results on the RTX 3070

**Speed led vLLM in all nine paired traces. Bounded trailed in all nine.** With staggered arrivals, speed delivered 14.0% more output tokens per second and met the latency target on 33 of 72 requests, up from 15 for vLLM. Even the fastest configuration missed the target more often than it met it.

| Trace | Engine | Output tok/s | vs vLLM | First token p50 / p95 (ms) | Longest gap (ms) | Met target | Same first / full |
|---|---|---:|---:|---:|---:|---:|---:|
| Independent | vLLM | 124.00 | — | 3,552 / 7,211 | 165.9 | 9/48 | — |
| Independent | Bounded | 123.64 | −0.5% | 3,637 / 7,326 | 182.8 | 9/48 | 48 / 40 |
| Independent | Speed | **147.36** | +18.8% | 2,941 / 6,031 | 130.4 | 9/48 | 48 / 30 |
| Shared | vLLM | 420.17 | — | 997 / 1,678 | 168.1 | 24/48 | — |
| Shared | Bounded | 412.33 | −2.2% | 1,000 / 1,749 | 197.4 | 24/48 | 48 / 42 |
| Shared | Speed | **460.38** | +9.5% | 843 / 1,505 | 159.2 | 24/48 | 48 / 33 |
| Arrivals | vLLM | 219.60 | — | 1,265 / 2,306 | 628.5 | 15/72 | — |
| Arrivals | Bounded | 218.05 | −0.7% | 1,504 / 2,848 | 184.5 | 18/72 | 71 / 57 |
| Arrivals | Speed | **250.61** | +14.0% | 1,014 / 1,933 | 130.2 | 33/72 | 70 / 49 |

Rates and percentage changes are separate medians over three rounds. Each percentage pairs runs from the same round before taking the median. The last column counts requests matching vLLM on the first token and on all 64 tokens. Across 168 requests, bounded matched **139** complete outputs and speed matched **112**. Answer quality requires a separate evaluation. The 48 independent requests used 42 distinct prompts across rounds. Within each round all 16 were distinct.

**Every engine reported the same reuse for each request.** Each trace type contained 36,864 input tokens across the three rounds. The independent bursts reused zero, the shared bursts reused 28,800 (78.125%) and the arrivals reused 9,216 (25%). The shared bursts also changed prompt content. Comparing the two bursts cannot isolate the effect of enabling caching.

**First-token delay and streaming pauses tell different stories.** On arrivals, bounded had a worse p95 first-token delay than vLLM (2,848 vs 2,306 ms) but a shorter worst pause between tokens (184.5 vs 628.5 ms). The largest vLLM gap exceeded 627 ms in each round. The timestamps establish when the driver received tokens. They do not identify the cause of a pause.

The [launch logs](../evidence/traffic/launch.json) show 2,576 gross vLLM positions. The [driver](../bench/direct.py) subtracts the port's one reserved block to count 2,560 usable positions. The FP16 allocation was 140.875 MiB including that block. Local KV payloads were 140 MiB for bounded and 72.1875 MiB for speed. vLLM's 512-token step limit includes decoding. The local limit covers prompt work, with active decodes handled separately. The comparison measures these scheduling and precision choices together.

## Inspect and reproduce

[Summary and round ratios](../evidence/traffic/summary.json) · [Trace driver](../bench/traffic.py) · [Analysis](../bench/traffic_stats.py)

| Token IDs, input digests and timestamps | Round 1 | Round 2 | Round 3 |
|---|---|---|---|
| vLLM | [Run 1](../evidence/traffic/traffic-vllm-1.json) | [Run 2](../evidence/traffic/traffic-vllm-2.json) | [Run 3](../evidence/traffic/traffic-vllm-3.json) |
| Bounded | [Run 1](../evidence/traffic/traffic-bounded-1.json) | [Run 2](../evidence/traffic/traffic-bounded-2.json) | [Run 3](../evidence/traffic/traffic-bounded-3.json) |
| Speed | [Run 1](../evidence/traffic/traffic-torch-1.json) | [Run 2](../evidence/traffic/traffic-torch-2.json) | [Run 3](../evidence/traffic/traffic-torch-3.json) |

Run `python -m bench.traffic_stats` from the current checkout to recompute the published results offline. All nine measured launches completed on the first attempt. The 27 timed traces exclude the run-zero pilots and each process's warmup.

To collect new traces, use revision `8d5e582` and the [four-way Windows setup](FOUR_WAY.md#replication). Use the same `$vbPython`, re-sharded `$checkpoint` and validation token file in a fresh `$work` directory. The traffic driver sets the compilation, loader, packing and cache flags.

```powershell
$arms = @('vllm','bounded','torch')
foreach ($round in 1..3) {
    foreach ($position in 0..2) {
        $arm = $arms[($round - 1 + $position) % 3]
        & $vbPython -m bench.traffic --engine $arm --model $checkpoint --inputs "$work/validation-tokens.json" --run $round --out "$work/traffic-$arm-$round.json"
        if ($LASTEXITCODE) { throw "Stopped $arm in round $round" }
    }
}
```

For the new records, run `python -m bench.traffic_stats --root "$work" --out "$work/summary.json"` from the current checkout. The analysis at the measurement revision expected a field named `input`. The current analysis uses the recorded field `input_hash`. The correction leaves the collected timings and outputs unchanged.
