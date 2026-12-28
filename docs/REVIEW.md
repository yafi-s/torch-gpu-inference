# Review and extension guide

Start at `Cache::append`: trace the shared-partial-page case and explain why the
old page cannot be modified before allocation succeeds. Then read `publish_blocks`
and `src/radix.rs`: why can only a leaf be evicted, why does every eviction free a
page, and what would a fork break if publication did not check for it?

`tests/radix_oracle.rs` replays random checkouts, appends, forks, publications,
adoptions, releases, and clears against a model with no index and no reference
counts; it recomputes liveness and eviction victims by brute force after every
step. It also compares lookups with the scan the index replaced. The C ABI tests in
`src/ffi.rs` are written so that Miri fails if a rejected buffer is ever read.

The tests compare attention against an independent two-pass dense softmax oracle
across page boundaries and grouped-query head ratios. A deterministic 10,000-step
model alternates checkout, append, fork, publish, release, and eviction, validates
ownership invariants, and compares live attention outputs. Focused cases cover
exhaustion during copy on write, namespace separation, conflicting tensors,
invalid shapes, extreme finite logits, and complete reclamation.

Useful experiments before claiming broader applicability:

1. Sweep prefix lengths, divergence points, page sizes, and cache pressure. Plot
   memory waste from partial pages alongside copy counts and eviction rates.
2. Add multi-layer admission that reserves every layer before changing any active
   sequence. Define rollback behavior under partial allocation failure.
3. Add per-tenant quotas. All namespaces share one eviction order, so one tenant
   can push out another's idle prefixes.
4. Integrate a real model projection path and compare full logits against a trusted
   dense implementation before measuring token latency or throughput.
5. Build and verify a GPU kernel with identical page-table semantics. Treat kernel
   correctness, host/device ownership, and transfer accounting as separate tasks.

Be prepared to explain why tenant IDs do not implement authentication, why cached
prefixes need their own references, why online softmax must rescale both numerator
and denominator, and why payload savings are not an end-to-end speedup claim.
