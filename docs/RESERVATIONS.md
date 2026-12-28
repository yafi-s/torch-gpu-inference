# Incremental KV reservations without forced preemption

A client often asks for up to 384 tokens, then stops after a number or a short sentence. Reserving room for 384 answer tokens immediately can leave most of an 8 GiB card's KV pool idle while requests queue. Growing every sequence whenever it needs space has the opposite risk. Each sequence can be holding part of the pool when all of them need another page to continue.

Use `--reservation elastic` with the Python CLI or `-Reservation elastic` with the Windows launcher. In the local console, open **Scheduler → Execution settings → KV reservation → Grow as needed** while the queue is empty. The conventional `full` policy is the default. Both policies use the same fixed-size GPU tensors, Rust page allocator, tenant-scoped prefix index and cancellation behavior.

## A completion order

The safety check is a specialization of the resource-allocation idea behind the banker's algorithm. Use admission order as a witness that every active sequence can finish. Each older request may run to its limit while all younger requests retain the pages they already hold. Finishing early or cancelling a request only removes constraints.

Let $P$ be the physical page count. Request $i$ holds a set of physical IDs $A_i$. It still needs $D_i$ private pages to reach the maximum amount it could consume, which excludes the final emitted token. Let $U_i$ be the number of distinct IDs in the union of $A_i$ and every younger holder's set. The invariant is

$$
U_i+D_i \le P \quad\text{for every live request }i.
$$

Count each shared prefix ID once. An idle cached leaf can be reclaimed, so only pages with live owners enter these unions. Iterate backwards, accumulating a set, to build every suffix union in one pass over the active tables. This check runs on the CPU at admission and page boundaries. The per-token path may use its already owned pages directly.

1. **Admit.** Size the first reservation for the prompt and at most one additional consumed token, rounding up to whole pages. The native probe says how many new busy pages the claim would add. Before taking any page, upper-bound each new suffix union by the smaller of the new total busy count and the previous suffix size plus the incoming logical table length. Refuse if a bound is too large. The new arrival can fit alone because validation already checked its maximum context. A conservative refusal can leave usable capacity idle.
2. **Grow.** A private addition takes one unit from every earlier request's spare capacity. Its own $D_i$ falls by one as $U_i$ rises by one. Younger suffixes stay unchanged. Sweep the decoders in admission order, retaining the minimum unused margin of all earlier holders. Only append a page when this margin permits. A younger decoder can wait at a page boundary. The oldest can always grow. Single-request lookahead reserves every slot that a parallel verification pass might write, including rejected guesses.
3. **Complete.** Release after the last GPU read. A page remains busy if another request holds it. Releasing never increases a remaining union. The same order minus the departing request remains valid. A new request cannot displace an existing reservation.

This guarantees progress for the admitted set under finite output limits and successful device steps. It places no time bound on an individual token or on a queued arrival. A stalled device, failed kernel, cancellation or process exit has its usual meaning. The policy never silently truncates an output to free a page. A younger sequence can have a long gap while an older one finishes. The controller cannot make a single request fit beyond the GPU context limit.

[Planner](../torch_gpu/reservation.py) · [Scheduler](../torch_gpu/engine.py) · [Native ownership](GPU_PAGES.md) · [Exhaustive small-arena tests](../tests_gpu/test_reservation.py) · [Causal simulation](../tests_gpu/test_elastic.py)

## Before measuring the GPU workload

Use the installed Qwen2.5-7B-Instruct-AWQ runtime, 16-token pages, corrected INT8 cache, mapped 64-row refinement, eight active slots, FIFO admission, shared prefixes, packing enabled, no host cache or drafts. Compare the two reservation policies in one process per arithmetic setting. Use stable arithmetic to check for changed generated IDs across different schedules and the default segmented arithmetic to measure the ordinary deployment path. The microbenchmark does not measure network or model load time.

| Scenario | Requests | Pages | Output cap | Stop behavior |
|---|---:|---:|---:|---|
| Short answers | 16 | 48 | 384 | Normal stop tokens |
| Same questions, roomy pool | 16 | 256 | 384 | Normal stop tokens |
| Mixed replies | 16 | 48 | 256 | Normal stop tokens |
| All requests consume the cap | 8 | 48 | 144 | Ignore EOS |

Run three independent prompt sets per case, alternating policy order. Prime both graph width buckets, then start each trial with an empty prefix index. Record the complete generated IDs, actual first-token latency, maximum inter-token gap, total wall time, per-step concurrency, peak physical occupancy before release, growth and deferral counters. Report every scenario, including any regressions under sustained pressure. Time from an already tokenized burst entering the scheduler to the final token. Always check that all requests finish and all leases are released. Treat differences under fast arithmetic separately from stable-mode results. The cited workload sizes have deliberately small page pools to expose resource contention.

The first attempt to schedule the study found too little free Windows commit space and never launched a test. Before timing any reservation workload, we selected read-only registration of the FP16 checkpoint vocabulary instead of copying it into a second pinned array. The GPU still reads the original 64 selected rows. Both policies use the same mapping. The driver retains page-locked memory charges. The change reduces private allocator demand but cannot guarantee an equivalent reduction in system-wide commitment.

The next run stopped during warmup with both arenas loaded. To reduce the peak, launch one fresh process per arithmetic setting **and pool size**. Both reservation policies still share the same runner. The updated warmup reuses one real 512-token prefix across the graph buckets. Each bucket writes outside that prefix. These changes were made before timing any complete request group.

## What changed in the real engine

The two arithmetic settings and four workloads cover 24 paired bursts, 336 requests per reservation mode. Warm the CUDA graphs before the timer. The main comparison below uses stable arithmetic, which returned identical generated tokens for **168 of 168 requests** under both reservation modes.

| Workload | Full, s | Elastic, s | Median paired speedup | First token, full → elastic | Peak active, full → elastic | Longest gap, full → elastic |
|---|---:|---:|---:|---:|---:|---:|
| Short | 0.717 | 0.282 | 2.547× | 356 → 137 ms | 1 → 8 | 10 → 91 ms |
| Roomy | 0.283 | 0.286 | 0.989× | 137 → 138 ms | 8 → 8 | 91 → 92 ms |
| Mixed | 2.072 | 1.156 | 1.798× | 889 → 168 ms | 2 → 8 | 30 → 90 ms |
| Full cap | 2.983 | 4.000 | 0.746× | 792 → 113 ms | 4 → 8 | 49 → 1,819 ms |

Elapsed seconds are medians over three bursts. The speedup column divides the full-reservation time by the elastic time for each matched burst before taking the median. First-token latency is the median of the three within-burst medians. Peak active count is taken immediately after admission. The longest gap is the largest time between successive tokens of one request anywhere in the three bursts. The input queue is deliberately full at submission. No observed gap is a formal bound.

Under default segmented arithmetic the corresponding ratios were **3.182×, 0.993×, 1.916× and 0.756×**. Generated IDs matched in 165 of 168 cases. The three mismatches came from mixed prompts. Changing which requests fit can change the packing and reduction order. Stable mode is the better choice for a strict scheduling comparison.

This result has two practical limits. When the entire burst already fits, smaller initial allocations do little. When replies use the full limit, a later decoder may make a strong first impression and then pause for a long time at a page boundary. Keep full reservations for sustained long generations. Try elastic mode for many short responses with oversized limits. The [tenant-local estimator](DEMAND.md) tests the harder case where lengths change over time.

The Windows guard stopped one default-arithmetic run during a mixed pair after the first short-answer pair had been saved. The saved pair was reused. The entire incomplete mixed pair was run again. The completed dataset has all 24 planned pairs. The first interrupted full-reservation mixed burst took 2.062 s and its replacement 2.061 s. Only the latter is paired.

[Summary](../evidence/reservations/summary.json) · [All trial files](../evidence/reservations) · [Aggregation and checks](../bench/reservation_stats.py) · [Generation](../bench/reservations.py)

### Reproduction

The study used revision `8d75c20`, the application environment and a fresh results directory. The commands assume the paths from [the setup guide](REPRODUCE.md).

```powershell
foreach ($arithmetic in 'stable','fp16_64') {
    foreach ($pages in 48,256) {
        & $py -m bench.reservations --model $large --math $arithmetic --vocab-source checkpoint --pages $pages --dest "$work/reservations"
        if ($LASTEXITCODE) { throw "Reservation run interrupted" }
    }
}
& $py -m bench.reservation_stats --root "$work/reservations"
```
