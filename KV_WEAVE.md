# kv-weave

[![ci](https://github.com/yafi-s/kv-weave/actions/workflows/ci.yml/badge.svg)](https://github.com/yafi-s/kv-weave/actions/workflows/ci.yml)

**Paged KV storage, radix prefix reuse, and real reference attention in dependency-free Rust.**

Requests that start with the same tokens recompute and store the same attention
keys and values. Kv-weave keeps them in reference-counted pages, finds the longest
cached prefix with a radix tree over page-sized token blocks, copies a shared
partial page on write, and evicts cold cached pages that no live request holds. A
CPU grouped-query attention kernel reads the pages directly, and a small trained
Llama model runs on top of it.

**Lookup stays in microseconds as the cache grows.** Checkout and release of a
cached 64-token prefix, median (min–max) of 21 repeats, against the linear scan
this repository used before. That scan was capped at 128 entries; the larger rows
lift the cap to show how it would have grown:

| Cached prefixes | Linear scan | Radix index |
| ---: | ---: | ---: |
| 128 | 2.1 µs (1.9–2.8) | 0.57 µs (0.53–0.98) |
| 1,000 | 14 µs (13–22) | 0.71 µs (0.61–1.6) |
| 10,000 | 426 µs (297–561) | 1.5 µs (0.90–1.6) |
| 100,000 | 11.7 ms (9.6–16.0) | 1.6 µs (1.4–2.0) |

**What sharing saves depends on the traffic.** Seeded synthetic traces, 2,000
requests, 8 in flight, 1,024 pages of one 4-head layer, median of 5 seeds:

| Traffic | Prompt tokens reused | Peak payload held by live requests | Peak metadata |
| --- | ---: | ---: | ---: |
| Shared system prompts | 71.6% | 692 KiB, down from 1,044 | 370 KiB, up from 79 |
| Multi-turn chat | 66.2% | 952 KiB, from 956 | 369 KiB, up from 76 |
| Few-shot templates | 68.2% | 540 KiB, down from 696 | 359 KiB, up from 68 |
| Nothing shared | 0% | 948 KiB, unchanged | 371 KiB, up from 76 |

"From" is the same cache with prefix caching off. Cached pages nobody holds stay
until their space is needed, so allocated payload grows to the full 4 MiB pool in
every row. With nothing to share, the index is pure overhead: 6 µs per request
instead of 1, plus the metadata. [All measurements, ranges and method](docs/BENCHMARKS.md).

These are single-layer cache traces, not model throughput. In the
[real-model experiment](docs/REAL_MODEL.md) the index change made no measurable
end-to-end difference.

Relevant to inference infrastructure at AI labs and model-serving platforms.
Independent research prototype, built with AI assistance; no employer affiliation
or production deployment is claimed.

## Run

Rust 1.85+, no external crates.

```sh
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo run --release --example prefix_index
cargo run --release --example experiment
```

`prefix_index` regenerates the tables above in about 20 seconds. `experiment` is
the original hand-shaped example, 32 requests sharing one 64-token prefix, where
payload falls 77.5% (1,310,720 to 294,912 bytes) with identical attention outputs.
It shows the mechanism, not a typical saving.

```mermaid
flowchart LR
    Request[Namespace and exact prompt tokens] --> Lookup[Radix walk, one page-sized token block per step]
    Lookup --> Table[Sequence page table]
    Table --> Pool[Reference-counted KV pages]
    Append[Append new KV] --> COW[Copy shared partial page if needed]
    COW --> Pool
    Pool --> Attention[Stable online softmax and grouped-query attention]
    Idle[Cached leaves no sequence holds] --> LRU[LRU eviction under pressure]
    LRU --> Pool
```

## Engineering mechanisms

| Concern | Mechanism |
| --- | --- |
| Repeated prompts | Radix tree of exact token blocks, one root per model, revision, and tenant namespace |
| Branching generation | Forked page tables with partial-page copy on write |
| Bounded KV payload | Fixed page budget, explicit exhaustion, leaf-first LRU eviction; each eviction frees one page and never touches a page a live sequence holds |
| Ownership correctness | References held by both sequences and cache entries; executable invariant audit |
| Numerical stability | Online softmax with a running maximum and f64 accumulation |
| Grouped-query attention | Multiple query heads map to each stored KV head |
| Correctness evidence | 120,000 random operations against a brute-force model, lookups against the old scan, a dense attention oracle, Miri |

[Ownership and numerical design](docs/DESIGN.md) · [Measurements](docs/BENCHMARKS.md)
· [Tests](tests/cache.rs) · [Oracle](tests/radix_oracle.rs) · [Review guide](docs/REVIEW.md)

## Integration contract

`checkout(namespace, prompt)` returns a sequence and the number of reused tokens.
It installs **only the reused prefix**. The caller computes and appends KV for the
remaining prompt tokens. `publish_prefix` caches the sequence's complete pages;
every page boundary on that path can then be matched. `cache_entries` bounds
cached pages. `fork` shares an existing sequence; `release` relinquishes a
sequence's ownership.

The caller must encode every KV-affecting choice in the namespace: model weights,
adapters, positional scheme, attention configuration, and preprocessing revision.
The tenant field prevents accidental cross-tenant prefix lookup but is not an
authentication or memory-isolation boundary, and tenants share one eviction order.
A publication whose KV values differ from a cached page with the same namespace
and tokens returns an error. `publish_or_adopt` instead keeps the first values and
moves the sequence onto them, for callers whose values differ only by rounding.

## Real-model CPU execution

`python/` runs a trained five-layer Llama model (stories260K) for prefill and
greedy decoding, with one `Cache` per layer, a tokenizer, a bounded microbatch
scheduler, admission, cancellation, and tenant isolation.
[Architecture, commands, trials, and limitations](docs/REAL_MODEL.md).

## Scope

The Rust crate is one layer of storage and CPU attention. It accepts computed f32
keys, values, and queries. Weights, projections, tokenizer, and scheduler exist
only in the Python path, for one 260K-parameter model. There are no GPU kernels,
distributed transport, or generation endpoint. Mutation uses exclusive Rust
access, and the C ABI takes one process-wide lock. Allocator failure can still
terminate the process.

Reuse is in whole pages: a match shorter than a page is recomputed. Prefix reuse
avoids recomputing stored tensors; it does not make attention stop reading them.

The [PagedAttention paper](https://arxiv.org/abs/2309.06180) motivates paged KV
management. This is an independent, much smaller reference implementation and
does not reproduce vLLM's kernels or performance results.

MIT licensed.
