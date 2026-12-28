# Ownership and attention design

## Page ownership

A page stores `page_tokens × 2 × kv_heads × head_dim` f32 elements. Within each
token, keys precede values. Sequences carry ordered page IDs, exact token IDs,
and a namespace. The radix index holds one page per node. Each sequence contributes
one reference to every page it holds, and the index contributes one to every page
it caches. A page is reusable exactly when that count reaches zero.

A fork copies sequence metadata and adds references, leaving tensor payload shared.
Appending into an unshared partial page writes in place. Appending into a shared
partial page first allocates another page, copies the initialized region, changes
only the writer's page-table entry, and drops its old reference. Appending beyond
a full page allocates a fresh page. Published prefixes end on full-page boundaries,
so later appends cannot modify their visible tensors.

On page exhaustion, allocation evicts one cached page: the least recently used
leaf that only the index holds. That always frees exactly one physical page. If
there is no such leaf, every page is held by a live sequence and the result is
`OutOfPages`, with sequences and index unchanged. Ordinary allocation failure
inside Rust containers is outside that guarantee.

Sequence IDs increase monotonically and are never recycled. Releasing an ID makes
subsequent use an error. Ownership counters are audited by reconstructing expected
references from all live page tables and radix nodes, and comparing the free
list and payload lengths against those expectations.

## Prefix identity

Each `(model, revision, tenant)` namespace has its own root. Below it, a node is
one page and its edge is that page's exact token block, so the path to a node
spells one page-aligned prefix. Lookup hashes and compares one block per level;
hash collisions are resolved by equality. A prompt that leaves a cached path
half way reuses everything above the divergence.

Publication compares KV values with every cached page it meets, not only at the
end, because a tree cannot hold two values for one prefix. A mismatch publishes
nothing and returns `ConflictingPrefix`. Where values are equal, the sequence drops
its copy and holds the cached page. `publish_or_adopt` does the same on a mismatch.
The serving engine needs that: rows computed in different batches differ by a few
ulps in some layers only, and per-layer caches must keep identical trees. A caller
that adopts gives up detection of genuinely wrong KV. Namespaces must be nonempty and have
at most 256 bytes per field. The application must use revisions that capture all
state affecting KV tensors. Namespace strings alone do not enforce access control.

## Eviction invariant

The index evicts only idle leaves: no cached descendants, no sequence holding the
page. This is safe and complete because every sequence that holds a cached page
also holds the cached page above it. Idle pages are therefore closed under
descendants, and evicting leaves one at a time can reclaim all of them.

Checkout and publication hold whole paths, which gives the property directly. Forks
are the exception. If two forks share an unpublished tail and one of them moves to
a cached equal copy of the head, caching the tail would leave the other fork
holding the tail but not the cached head. Publication stops at that page instead;
the returned length says so. The randomized model found this case, and
`check_invariants` audits the property for every sequence.

Touching a prefix stamps its whole path, so a parent is never colder than its
children. Idle leaves sit in an ordered set, which makes victim selection
O(log n). The set and the idle count change when a page's reference count crosses
between one and two, and when a leaf gains or loses its last child.

The alternative is to evict any LRU node and drop its subtree. That is simpler but
discards warm descendants. The cost of leaf-first is that a cached chain gives up
its tail before its head, and that a full index of live pages refuses new entries.

## Attention

For query head `h`, the KV head is `h / (query_heads / kv_heads)`. Query head count
must be a positive multiple of KV head count. For every stored token, compute
`z = dot(q, k) / sqrt(head_dim)`. Given running maximum `m`, denominator `d`, and
unnormalized output vector `a`, update with `m2 = max(m, z)`:

```
d2 = exp(m - m2) * d + exp(z - m2)
a2 = exp(m - m2) * a + exp(z - m2) * v
```

The initial state uses the first token to avoid undefined empty sums; empty
sequences are rejected. Final output is `a / d`. Dot products and accumulators use
f64; stored tensors and returned outputs use f32. Shape and finite-value checks
reject invalid input. This attends over the stored causal history for one query
position. The caller supplies any positional transformation before insertion.

Time is O(tokens × query_heads × head_dim), with O(query_heads × head_dim) output
and accumulation work space. No dense score matrix is materialized. Reference
counting saves storage and prefix insertion work, not attention arithmetic.

## Bounds

Configuration limits pages to 131,072, tokens per page to 1,024, KV heads to 128,
head dimension to 512, active sequences to 128, and cached pages to 131,072.
Additional combined limits cap physical payload at 64 Mi f32 elements and the
worst-case token-metadata estimate at 16 Mi entries. Query heads are capped at 128.
These are admission bounds for this reference library, not a process RSS limit.
Config validation uses checked multiplication for the payload product.

Prefix lookup is O(prompt length), independent of the number of cached
prefixes. Publishing costs one block lookup per new page plus a recency update up
the path. Fork is O(sequence metadata), and copy on write copies at most one
page. Mutation needs `&mut Cache`; read-only attention needs `&Cache`. There is no internal scheduling or synchronization.
