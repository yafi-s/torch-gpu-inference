# GPU KV page ownership

[PagePool](../src/gpu_pages.rs) uses the same [radix index](../src/radix.rs)
as the CPU cache. It assigns physical page IDs on the host. Each ID selects the
same block of token positions in every layer of one device arena. The driver
owns the tensors, GPU operations and synchronization. The allocator only stores
metadata and cannot verify the tensor values.

Use a separate pool for each model, revision, adapter, position scheme and KV
configuration. Within a pool, tenant names are exact UTF-8 strings of 1–256
bytes. Token IDs are unsigned 32-bit integers. Different tenants have separate
lookup roots and compete for space under one eviction policy. The application
must authenticate tenants. Old device data can remain in recycled blocks, so
the driver must only read initialized positions and enforce sequence lengths.

## Admission and publication

1. Call `probe(tenant, tokens, total)` for a read-only prediction. The nonempty
   prompt and the continuation reserved at admission together occupy `total`
   positions. Matching stops before the final prompt token so prefill can
   produce logits.
2. Call `reserve` with the same arguments. A refusal returns `None` without
   changing recency, counts or ownership. A successful lease supplies the
   initial physical page table and a reusable token count. Reserving the maximum
   continuation here guarantees enough space to finish without further allocation.
3. Prefill only the suffix starting at `lease.reused`. Publish after successful
   writes to every layer. Only complete prompt pages become visible. A
   partial prompt block stays private even when later filled by decode.
4. Release after the last read or write. A cancellation or failed prefill can
   release directly, without publication. Establish GPU execution order before
   the next access, for example by using one ordered stream or explicit events
   across streams. A Python method returning does not establish GPU completion.
5. `clear()` requires no active leases and removes all cached prefixes. Counters
   survive the clear. `close()` invalidates all leases and drops native metadata.
   The driver must finish device work before tearing down its arena.

Two requests can reserve the same cold prefix before either publishes. If one
already published the contested page, the other keeps its private suffix and
skips publication below the conflict. This can miss a caching opportunity for
a longer suffix. It preserves active tables and prevents a live cached child
from depending on a parent its owner never pinned. If the first copy has
already been evicted, the second can publish normally.

## Incremental allocation

If admission covers only part of the continuation, call Python
`pool.extend(lease, additional_pages)` before writing beyond the current
table. The count is in whole pages. Success returns `True` and appends private
IDs to the same `lease.pages` list. Existing IDs and `lease.reused` stay fixed.
Only the pool may modify this list. The driver must copy new entries into any
device table before using them. Rust callers append the IDs returned by
`pool.extend(id, additional_pages)` to their own table.

Growth is allowed before or after publication. Only complete pages of the
original prompt are ever eligible for publication. A zero count succeeds for
a live lease. Growth needs `additional_pages <= free + idle` and takes free
slots first, then idle leaves in LRU order. Refusal returns `False` in Python
or `Ok(None)` in Rust and preserves the table, owners, recency and counters.
A scheduler using incremental allocation must ensure at least one request can
finish or reclaim space. Retrying a refused extension alone cannot free pages.

## Physical accounting

For a request needing `ceil(total / page_size)` pages, `extra` subtracts only
matched pages that are already busy. Matched idle pages must become busy again.
The request fits when `extra <= free + idle`. Reserving first pins the matched
path, then uses free slots and the least recently used remaining idle leaves.
Every holder of a cached child pins its ancestors. Consequently every remaining
idle subtree can be reclaimed one leaf at a time.

| Snapshot state | Live owners | In radix index |
| --- | --- | --- |
| free | 0 | no |
| cached | 0 | yes |
| private | 1 | no |
| active | 1 | yes |
| shared | 2 or more | yes |

`busy + idle + free == pages`. Both `active` and `cached` have distinct meanings
in the aggregate stats. `active` counts leases and `cached` counts all indexed
pages, including those in use. `hits` counts successful reservations with a
nonempty hit. `reused` sums their matched token counts. `evictions` counts
pressure-driven page reclamations.

The pool supports 1–131,072 pages of 1–1,024 tokens. Each lease reserves at
least one private block at admission. Rust stores the tip of each reused path
and the newly allocated physical IDs. It keeps only unpublished full blocks
of new prompt tokens until publication or release. The index holds one token
block per cached page. Python holds a logical page table per active lease,
which can repeat shared page IDs across requests. Budget logical batch size
separately. Container allocation failure is outside the admission guarantee.

## CPU validation

Run from the repository root with Rust and Python available.

```sh
cargo test --locked
cargo build --release --locked
python -m unittest discover -s tests_gpu -p 'test_pages*.py' -v
```

The [Rust tests](../tests/gpu_pages.rs) cover atomic refusal, duplicate
publication, growth, tenant churn and pinned paths. The [Python oracle](../tests_gpu/test_pages_oracle.py)
tracks full token prefixes and recomputes physical ownership and LRU victims
by scanning every entry. Six deterministic traces compare 24,000 operations
through the [ctypes binding](../torch_gpu/pages.py), including page states,
counts, capacity, extensions and lookup results. These tests exercise host metadata.
Device kernels, stream ordering and numerical equivalence need separate tests.
