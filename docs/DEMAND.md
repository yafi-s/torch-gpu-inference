# Can recent answers predict the next KV reservation?

The [first pressure study](RESERVATIONS.md) found that incremental reservations can improve short bursts. When every request consumed its maximum budget, however, a younger answer waited more than a second between tokens. This experiment asks whether a small bounded history can reduce these stalls as the length of requests changes.

## Decision rule

Select `--reservation adaptive`, `-Reservation adaptive` in PowerShell or **Estimate by tenant** in the dashboard. This is a separate choice from the policy that picks the next request from the queue.

Each tenant starts with full reservations. Keep the last eight successful reply lengths for up to 256 tenants. Evict the least recently updated tenant when necessary. Before two completed replies, or when any reply in that history reached its output limit, reserve the entire requested capacity. An answer cut short at the limit has an unknown true length. For ordinary stops, estimate the next demand as 1.25 times the largest of the recent lengths, rounding up. Reserve the prompt plus that many consumed answer positions, limited by the true maximum. Fixed-output requests with EOS disabled always reserve their full budget and never train the estimator.

These numbers guide initial reservations only. Every admission and extension must pass the same worst-case [completion check](RESERVATIONS.md). A bad prediction cannot shorten an answer or authorize a write outside a lease. The estimator retains length history only. Failed and cancelled requests contribute nothing. Clearing the cache or changing reservation policies resets the estimator. By design, it can trail an abrupt shift to longer or shorter responses.

## Follow-up fixed before timing

Use the public [GSM8K main training split](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main). Exclude the first 32 pilot items. Sample 144 questions without replacement with Python seed 865301. Each prompt must have at most 256 tokens with either system instruction. The harness uses only the question column. This measures resource use on actual requests. It is a different task from [the accuracy experiment](ANSWERS_PROTOCOL.md).

Run three traces. Each is six successive bursts of eight distinct questions for one tenant. The first two bursts request only a number. The next two ask for a step-by-step explanation. The last two switch back to short answers. Use exactly the same 192-token output limit, normal EOS, greedy decoding, FIFO order, 48 physical pages of 16 positions, eight slots, 512-token prompt chunks, packed prompts, stable 7B arithmetic, corrected INT8 KV and the 64-row refined head. Use the read-only checkpoint vocabulary. Disable prefix sharing and host reuse to isolate the reservation decision.

Each trace starts with no reply-length history. Within a trace the six bursts share one engine and receive no future information. The three policies rotate launch order over the three traces. Store all completed traces, request hashes, lengths, initial page counts, complete token timing sequences, peak pressure and pause counts. Retain no question text, generated solutions or raw token IDs in the public report. Only whole traces enter the comparison. Report wall time, time to first token, largest gap, output identity and any observed regressions for all three policies. Draw no accuracy conclusions from this serving trace.

## Results

The three policies returned identical output-token digests on all **144 questions**. Each produced 9,493 output tokens. The [auditor](../bench/demand_stats.py) reconstructs which lengths were known at every admission from the timestamps and checks the resulting decision against every initial reservation.

| Policy | Total measured time | Median 48-request trace | Median first token | Longest gap | Deferred decode turns |
|---|---:|---:|---:|---:|---:|
| Full | 53.72 s | 17.69 s | 292.3 ms | 72.7 ms | 0 |
| Incremental | 62.39 s | 20.84 s | 176.5 ms | 5,125.3 ms | 15,581 |
| Tenant estimate | 53.77 s | 18.32 s | 254.5 ms | 1,638.0 ms | 2,135 |

The estimator recovered much of the time lost to incremental growth and reduced its worst observed gap by 68%. The full-reservation policy retained the shortest gap by a wide margin. Its first-token median was 37.8 ms higher than the estimate policy. Full and estimated reservations finished within 0.06 s of each other across the three traces. This experiment gives no clear total-time advantage to the estimator.

### How the estimator responded

| Eight-question burst | 1 short | 2 short | 3 detailed | 4 detailed | 5 short | 6 short |
|---|---:|---:|---:|---:|---:|---:|
| Smaller initial allocations, out of 24 | 17 | 24 | 13 | 0 | 0 | 24 |
| Median burst time, s | 0.392 | 0.395 | 7.983 | 7.862 | 0.453 | 0.367 |

A request could still be waiting when another in the same burst finished. The policy used those completions as they happened. The third burst changed to detailed replies before the estimator saw any long answers. By the fourth burst every request reserved its maximum. The estimate then stayed high for one short burst. This is the cost of a conservative eight-sample history. Choose full reservations for predictable streaming gaps and incremental reservations for short-answer pipelines where delays within a response matter less.

The first attempt stopped to preserve Windows commit headroom after eight complete traces. A second attempt stopped during the same ninth trace. The final worker repeated that entire trace under the same configuration. No partial trace entered the table. The reported sums exclude model initialization and any pauses between bursts.

[Trace metadata and timings](../evidence/demand) · [Summary](../evidence/demand/summary.json) · [Driver](../bench/demand.py) · [History implementation](../torch_gpu/reservation.py)

### Replication

Use the environment from [the reproduction guide](REPRODUCE.md) and the training file from the pinned [GSM8K data source](ANSWERS_PROTOCOL.md). The prepared token file stays local. The driver uses the same revision for all three policies.

```powershell
& $py -m bench.demand prepare --model $large --data "$gsm/main/train-00000-of-00001.parquet" --inputs "$work/prompts.json"
& $py -m bench.demand run --model $large --inputs "$work/prompts.json" --dest "$work/traces"
& $py -m bench.demand_stats --root "$work/traces"
```
