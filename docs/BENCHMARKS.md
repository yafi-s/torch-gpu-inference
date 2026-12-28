# Benchmarks

1. [Radix index versus linear scan](#radix-index-versus-linear-scan): lookup
   latency, hit rate, payload, metadata.
2. [Shared-prefix experiment](#shared-prefix-experiment): the original example.
3. [Real model](REAL_MODEL.md): a trained model on the CPU.

## Radix index versus linear scan

```sh
cargo run --release --example prefix_index -- docs/benchmarks/prefix-index/run-1.jsonl
python3 docs/benchmarks/prefix-index/summarize.py
```

Raw output: [three runs](benchmarks/prefix-index). Recorded on 2026-12-23 UTC on a
4-vCPU Intel Xeon 2.10 GHz virtual machine, Linux 6.18, Rust 1.97.0, one benchmark
process at a time but on a shared host. Host noise is visible, most of all in the
slowest scan rows: read those as an order of magnitude, not a ratio.

The baseline is the scan at commit 6d86047, kept in `tests/support/scan_cache.rs`
with its 128-entry and 4,096-page limits lifted. It gets its best case: it is
published at every page boundary, because it can only match whole entries.

### Latency

Pages hold 16 tokens. "Disjoint" prompts differ from the first token; "shared"
prompts have three pages in common and then differ. A hit reuses 64 of 80 tokens; a
miss differs at the first token. Both are checkout plus release. "Admit page" is 16
appends and a publication into a full index, evicting one page or more. Each figure
is nanoseconds per operation, median (min–max) of 7 repeats in each of 3 runs. A
repeat averages 10 to 20,000 operations; the scan at 100,000 prefixes has 10.

| Prompts | Cached prefixes | Operation | Linear scan | Radix | Scan ÷ radix |
| --- | ---: | --- | ---: | ---: | ---: |
| disjoint | 8 | hit | 824 (448–902) | 494 (444–844) | 1.7 |
| disjoint | 8 | miss | 276 (174–304) | 200 (180–292) | 1.4 |
| disjoint | 8 | admit page | 1,944 (1,075–2,211) | 1,028 (978–1,169) | 1.9 |
| disjoint | 128 | hit | 1,716 (1,576–1,853) | 557 (529–599) | 3.1 |
| disjoint | 128 | miss | 1,258 (1,193–1,371) | 197 (185–226) | 6.4 |
| disjoint | 128 | admit page | 1,446 (1,324–1,590) | 1,119 (1,027–1,180) | 1.3 |
| disjoint | 1,000 | hit | 10,737 (9,957–13,192) | 677 (627–842) | 15.9 |
| disjoint | 1,000 | miss | 10,081 (9,437–18,921) | 213 (193–319) | 47.4 |
| disjoint | 1,000 | admit page | 3,399 (2,824–5,935) | 1,186 (1,031–2,029) | 2.9 |
| disjoint | 10,000 | hit | 214,163 (196,274–311,222) | 1,559 (926–1,665) | 137.4 |
| disjoint | 10,000 | miss | 288,720 (195,180–330,571) | 306 (200–348) | 943.5 |
| disjoint | 10,000 | admit page | 36,606 (18,315–58,018) | 2,377 (1,224–3,386) | 15.4 |
| disjoint | 100,000 | hit | 5,803,263 (1,990,324–9,617,995) | 2,647 (2,197–3,238) | 2,192.3 |
| disjoint | 100,000 | miss | 2,051,772 (1,865,428–8,483,732) | 205 (191–318) | 10,003.8 |
| disjoint | 100,000 | admit page | 467,520 (415,132–683,097) | 1,675 (1,518–4,118) | 279.2 |
| shared | 8 | hit | 510 (482–613) | 503 (461–616) | 1.0 |
| shared | 8 | miss | 179 (168–240) | 196 (180–283) | 0.9 |
| shared | 8 | admit page | 1,139 (1,072–1,438) | 1,156 (963–1,616) | 1.0 |
| shared | 128 | hit | 2,078 (1,940–2,787) | 572 (527–976) | 3.6 |
| shared | 128 | miss | 1,312 (1,173–2,183) | 212 (186–366) | 6.2 |
| shared | 128 | admit page | 1,453 (1,355–2,909) | 1,134 (1,022–2,166) | 1.3 |
| shared | 1,000 | hit | 14,389 (12,899–21,614) | 713 (613–1,641) | 20.2 |
| shared | 1,000 | miss | 10,428 (9,393–15,321) | 284 (187–433) | 36.7 |
| shared | 1,000 | admit page | 3,259 (2,873–5,844) | 2,063 (1,285–2,919) | 1.6 |
| shared | 10,000 | hit | 426,115 (296,671–560,726) | 1,454 (898–1,614) | 293.0 |
| shared | 10,000 | miss | 312,958 (211,217–383,097) | 326 (191–360) | 959.1 |
| shared | 10,000 | admit page | 35,105 (17,130–46,086) | 2,636 (1,747–3,238) | 13.3 |
| shared | 100,000 | hit | 11,738,044 (9,614,656–15,989,810) | 1,614 (1,426–1,975) | 7,272.6 |
| shared | 100,000 | miss | 7,685,976 (2,136,443–10,756,950) | 225 (202–624) | 34,144.7 |
| shared | 100,000 | admit page | 543,788 (458,960–688,112) | 1,934 (1,528–3,900) | 281.2 |

At 8 cached prefixes there is nothing to gain, and shared misses are slightly
slower. The scan had become expensive by its own limit of 128.

### Metadata

Live heap bytes minus tensor payload, from a counting allocator, per cached prefix.
Includes page descriptors; excludes the allocator's own overhead.

| Prompts | Cached prefixes | Linear scan | Radix |
| --- | ---: | ---: | ---: |
| disjoint | 8 | 927 | 856 |
| disjoint | 128 | 559 | 371 |
| disjoint | 1,000 | 545 | 347 |
| disjoint | 10,000 | 483 | 405 |
| disjoint | 100,000 | 435 | 368 |
| shared | 8 | 981 | 825 |
| shared | 128 | 664 | 350 |
| shared | 1,000 | 653 | 324 |
| shared | 10,000 | 591 | 374 |
| shared | 100,000 | 543 | 331 |

A radix node stores its own 16 tokens. A scan entry stores its complete prefix.

### Request traces

Each trace has 2,000 requests, 8 in flight, released in order. Pages hold 16 tokens
of a 4-head, dimension-8 layer (4,096 bytes); the pool is 1,024 pages. Prompts are
random token IDs with this structure, published at every prompt page boundary as in
the serving engine:

- **system-prompt**: 4 system prompts of 100–400 tokens, half of the traffic on
  one of them, then 10–200 private tokens.
- **multi-turn**: 32 interleaved chats of 1–8 turns; each turn resends the history,
  including earlier answers.
- **few-shot-tree**: one instruction, 6 tasks, 3 of 5 examples in random order, then
  a private query. Branch points ignore page boundaries.
- **no-sharing**: 100–500 random tokens.

"off" disables prefix caching. "scan-128" is the old limit. "scan-uncapped" and
"radix" may cache all 1,024 pages. Figures are medians over 5 seeds and 3 runs, with
(min–max). Payload and metadata are peaks; "live" payload is pages held by
in-flight requests, "allocated" adds idle cached pages.

| Workload | Index | Prompt tokens reused % | Reused tokens | Live payload KiB | Allocated payload KiB | Metadata KiB | Index µs/request | Total µs/request |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| system-prompt | scan-128 | 70.5 (52.8–71.4) | 558,272 | 692 | 932 | 363 | 21.6 (15.8–27.1) | 36.4 (29.3–50.5) |
| system-prompt | scan-uncapped | 71.6 (54.6–72.9) | 567,152 | 692 | 4,096 | 1,930 | 34.1 (25.6–45.1) | 68.1 (56.1–94.3) |
| system-prompt | radix | 71.6 (54.6–72.9) | 567,152 | 692 | 4,096 | 370 | 4.4 (3.8–5.5) | 20.7 (17.6–27.4) |
| system-prompt | off | 0.0 (0.0–0.0) | 0 | 1,044 | 1,044 | 79 | 1.1 (0.8–1.6) | 35.1 (23.0–53.2) |
| multi-turn | scan-128 | 20.7 (19.1–22.6) | 100,240 | 952 | 1,044 | 309 | 20.3 (19.0–28.7) | 38.7 (35.5–58.0) |
| multi-turn | scan-uncapped | 66.1 (65.8–67.0) | 317,088 | 952 | 4,096 | 1,174 | 15.1 (13.8–20.4) | 35.7 (32.1–52.0) |
| multi-turn | radix | 66.2 (66.0–67.0) | 317,248 | 952 | 4,096 | 369 | 3.2 (3.0–4.3) | 14.9 (13.4–21.9) |
| multi-turn | off | 0.0 (0.0–0.0) | 0 | 956 | 956 | 76 | 0.8 (0.7–1.2) | 22.0 (20.2–36.2) |
| few-shot-tree | scan-128 | 40.0 (36.9–42.0) | 225,024 | 564 | 784 | 259 | 21.8 (17.7–32.6) | 37.8 (30.9–59.0) |
| few-shot-tree | scan-uncapped | 65.3 (63.4–66.6) | 370,224 | 580 | 4,096 | 1,326 | 25.9 (22.4–35.4) | 51.9 (44.9–77.6) |
| few-shot-tree | radix | 68.2 (66.6–69.4) | 386,960 | 540 | 4,096 | 359 | 3.3 (2.9–5.1) | 13.7 (12.7–22.5) |
| few-shot-tree | off | 0.0 (0.0–0.0) | 0 | 696 | 696 | 68 | 0.8 (0.7–1.2) | 24.9 (20.8–42.0) |
| no-sharing | scan-128 | 0.0 (0.0–0.0) | 0 | 948 | 948 | 281 | 30.0 (28.1–42.7) | 55.8 (51.7–85.1) |
| no-sharing | scan-uncapped | 0.0 (0.0–0.0) | 0 | 948 | 4,096 | 1,529 | 28.7 (27.3–38.8) | 106.7 (100.6–164.1) |
| no-sharing | radix | 0.0 (0.0–0.0) | 0 | 948 | 4,096 | 371 | 6.0 (5.5–8.4) | 39.2 (34.8–57.8) |
| no-sharing | off | 0.0 (0.0–0.0) | 0 | 948 | 948 | 76 | 0.9 (0.8–1.3) | 25.8 (23.5–42.1) |

- Most of the hit-rate gain over the shipped scan comes from lifting the 128-entry
  limit, not from the tree. The scan with the same capacity matches the radix index
  within 0.1 points on two workloads and 3 points on the third. What the tree adds
  is that this capacity costs about 5 to 8 times less index time and 3 to 5 times
  less metadata.
- Sharing saves live memory only when requests in flight at the same time overlap.
  Multi-turn chat reuses 66% of its prompt tokens and saves almost no live memory.
- Keeping idle pages fills the pool: allocated payload is 4 MiB in every trace,
  about four times what "off" needs.
- On no-sharing traffic the index costs about 5 µs per request in index calls and
  13 µs in total. The rest is the larger working set and eviction inside appends.
- "Total" uses synthetic tensors that are nearly free to produce. It shows the
  index's cost, not the value of skipping real model work.

## Shared-prefix experiment

A hand-shaped workload: every request shares the same 64 of 72 tokens and all 32
are in flight together. Raw output: [local.jsonl](benchmarks/local.jsonl).

Recorded on 2026-09-04 America/Chicago (2026-09-05 UTC), Apple M2, macOS 26.5.2,
Rust 1.98.1, release profile. One uncontrolled desktop run; no CPU pinning,
statistical repetitions, or cross-machine comparisons. Timings are illustrative.

```sh
cargo run --release --example experiment
```

Both modes create 32 sequences, each with 64 shared-prefix tokens and 8 tail
tokens. Each page has 16 token slots, 2 KV heads, dimension 32, and f32 K/V tensors.
The cache has 192 pages and 8 prefix entries. The shared case first creates,
publishes, and releases a seed prefix; that work is included in preparation time
and appended-token count. Inputs are deterministic synthetic tensors, not model
projections. Each sequence performs one single-layer CPU attention call.

| Mode | Appended tokens | Live pages | KV payload bytes | Prepare µs | Attention µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold | 2,304 | 160 | 1,310,720 | 618 | 192 |
| Prefix sharing | 320 | 36 | 294,912 | 100 | 178 |

The shared mode reuses 2,048 tokens. Full attention output vectors are asserted
exactly equal across modes; both checksums are -10.545705479569733. Pages fall from
160 to 36: four shared prefix pages plus one partial tail page per request.
Payload savings are **77.5%**. Both modes release all sequences and cached entries
and assert complete reclamation after the measurement.

Preparation includes synthetic tensor generation, validation, metadata, and page
insertion. Attention time includes output allocation. Payload counts reserve full
live-page capacity, including unused tail slots, but exclude metadata, the free
page descriptors, allocator overhead, and process RSS. Prefix reuse does not
remove attention reads or arithmetic. The small attention timing difference is
not evidence of a reliable speedup. There is no real model, GPU, multilayer
prefill, tokenizer, request queue, or end-to-end serving throughput in this test.
The radix index leaves every count in this table unchanged; timings are the
original recording.
