# Validation record

Implementation commit: `b862cae3824f09a974956acee4085d3b06b9a2db`.

[GitHub CI run](https://github.com/yafi-s/kv-weave/actions/runs/33942589589)
completed successfully on 2026-09-05 UTC. The matrix covered Ubuntu and macOS with
Rust 1.85.0 and stable. Every job checked formatting, ran the locked test suite,
ran Clippy with warnings denied, and executed the release-mode experiment.

Local checks also passed on Apple M2 with Rust 1.98.1. Eight integration tests
cover dense attention equivalence across page boundaries and grouped-query head
ratios, partial-page copy on write, namespace separation, longest-prefix reuse,
LRU pressure, failed admission, conflicting tensors, invalid inputs, and extreme
finite logits. One test executes 10,000 deterministic lifecycle operations with
ownership and dense-output checks for every live sequence.

The shared-prefix experiment asserts equality of complete attention output
vectors between cold and shared storage, then verifies complete page reclamation.
Its memory and timing results describe a synthetic single-layer CPU workload;
they do not establish performance of a complete language-model serving system.

## Radix index

Checked locally on 2026-12-23 UTC, Linux x86-64, Rust 1.97.0 and 1.85.0. This
revision has not run in GitHub CI yet.

- `tests/radix_oracle.rs`: 60 seeds of 2,000 operations against the brute-force
  model, covering 2,068 checkouts with reuse, 99 conflicts, 3,108 shortened
  publications, 7,224 exhaustions, and 7,259 evictions. 4,000 further checkouts
  match the old scan token for token.
- Ten hand-made faults, one at a time, each made that suite fail: evicting interior
  nodes, evicting live pages, newest-first eviction, ignoring the tenant, no recency
  update, comparing only the last page, no fork check, no copy on write, leaking
  empty namespaces, and stale page links after a clear.
- Miri (nightly 2026-12-22) reports no undefined behaviour in the C ABI tests, a
  shortened oracle run, and all of `tests/cache.rs` except the 10,000-step state
  machine, which is too slow there. Miri does not cover the Python side.
- Twelve serving tests and the demo pass with torch 2.5.1 on Python 3.12.
