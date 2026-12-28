# From a prompt to a physical page

```mermaid
flowchart LR
    A[Local HTTP request] --> B[Bounded command queue]
    B --> C[One driver thread]
    C --> D[Admission policy]
    D <--> E[Rust prefix index]
    E --> F[Lease of physical page IDs]
    F --> G[Prompt projection]
    G --> H[Paged attention]
    H --> I[Draft verification or sampling]
    I --> J[Stream token deltas]
    I -->|next position| H
    H <--> K[GPU pages]
    K <--> L[Optional host archive]
```

## One owner, two boundaries

The HTTP server accepts a bounded command and hands it to a single GPU thread. The driver admits, schedules and retires requests. A client can disconnect while waiting for submission, during a prefill or between tokens. A completed command may already be inside a kernel. Cancellation takes effect when the driver next returns to the queue. The graph does not run an entire generation as one uncancellable operation.

The Rust [page manager](GPU_PAGES.md) owns metadata and references, never device pointers. A **lease** names physical pages shared by all Transformer layers. A page that is still pinned cannot be recycled. The GPU side owns packed tensors. Only successfully computed, complete prompt pages become visible to another request, after synchronization. Generated and speculative suffixes never enter the shared index. The last prompt token always runs to produce logits.

A model instance owns one cache, with one set of weights, one precision setting and one rotary layout. The tenant string selects a prefix root. All requests still share a device and eviction policy. Use separate instances if stronger isolation is required. The service listens only on loopback.

## Paying for the pages that actually become busy

For a prompt of length P and a limit of L generated tokens, the maximum number of inputs stored is P + L − 1. The final generated token is returned without feeding it back into the model. A full-page cache hit saves computation, but only an already pinned hit saves additional busy space. An idle hit becomes busy as soon as it is used.

With 16-token pages, four 96-token prompts and an output limit of eight need 28 logical pages. If all share 64 tokens, the first reserves seven pages and the others reserve three new pages each. The resulting 16 physical pages fit in a pool that could otherwise admit only two. The [regression test](../tests_gpu/test_scheduler.py) exercises that exact case.

The controller examines up to 32 candidates. It estimates the time needed to prefill each remaining suffix from observed costs. It charges for additional occupied pages, increasing the charge as the pool fills, and for active requests already associated with that tenant. It credits the time already spent waiting. This is a heuristic with a measured cost model. No optimality is assumed.

Once the oldest request has waited at the front for 750 ms or been bypassed six times, it takes the next admission. If there is not enough space, active work drains. This prevents an indefinite stream of smaller requests from passing that head while active work terminates. It cannot guarantee an absolute latency bound. FIFO and longest-prefix-first policies are available for comparison.

The optional packed path runs several disjoint suffixes in one projection pass. If admitting a second request now would duplicate a complete prefix still being computed, the scheduler gives the first request a chance to publish it. Every packed input row uses its own page table and causal length. The last hidden row of each suffix advances to the output head.

## What the 7B GPU stores

The model reads the public AWQ tensors and repacks them without requantizing the body. At each layer the query, key and value projections share a weight traversal. The two feed-forward inputs are also merged. Rotary embedding and bias, RMS normalization, and the activation use CUDA kernels compiled with NVRTC. Decode graphs use persistent input buffers, rebuilt page tables, and masked spare lanes.

- [Linear layers](INT4.md) use warp-level matrix multiply-accumulate instructions on the packed layout. The larger [prompt tiles](PREFILL_LINEAR.md) stage input activations through double-buffered shared memory.
- [Attention](GPU_ATTENTION.md) reads the page table directly during decoding. A warp can process all seven query heads attached to one KV head. Partial softmax numerators and denominators are merged using the maximum score from each split.
- The 7B input embedding is a read-only, file-backed matrix. The model selects the needed rows on the CPU and sends only those rows to the GPU. The checkpoint must remain available throughout use.
- The optional mapped vocabulary head scores all 152,064 rows with a 4-bit projection, then recomputes the leading 64 logits with the original FP16 rows stored in pinned host RAM. One query requests 448 KiB of source weights for this step. The complete original matrix takes 1,039.5 MiB of host memory. The full vector of logits remains approximate, including the tail used by sampling. Use `--head fp16` for the uncompressed output weights.

Peak allocator counters omit some driver and runtime memory, system RAM and other programs. The dashboard labels the memory reading for the whole device separately from the KV tensor pool. A 4-bit weight format does not imply four bits for every byte of a running engine.

## Why key quantization failed, then improved

Qwen's projection bias can be far larger than the key signal that varies with content. In the first design, a per-token maximum set the quantization scale for the whole head. Several useful channels consequently rounded to zero. Isolating key and value quantization on validation-only inputs exposed an extreme asymmetry. See [the 7B ablation record](../evidence/ablation-7b-v1.json).

For position *t*, let *K(t)* be the projected and rotated key, *b* the learned key bias and *R(t)* the rotary transform. The engine stores a quantized representation of **K(t) − R(t)b**. The kernels restore **R(t)b** in the score path and on dense gather. The transform uses the logical token position even when the physical page order is scrambled. Values retain independent per-token, per-head scales. The rotary table and bias weights already belong to the model. No extra per-position bias cache is allocated.

This is related to [Local Affine Quantization for KV Caches](https://arxiv.org/abs/2612.03029), the [study of Qwen-derived quantized reasoning models](https://arxiv.org/abs/2504.04823), and [KIVI's analysis of key and value error](https://arxiv.org/abs/2402.02750). The first two investigate offset removal. The implementation here fuses subtraction and reconstruction in the GPU page format. It does not claim priority for the underlying idea.

Raw single-layer timings in the original [attention sweep](../evidence/attention-rtx3070.json) exclude rotary correction. The [historical vLLM comparison](UPSTREAM_ATTENTION.md) includes it and reports the extra cost. These experiments have different scopes.

## When the context leaves VRAM

`--host-mib 128` reserves a bounded slab of pinned host memory. It uses a second Rust prefix index for its own set of page IDs. A direct CUDA transfer copies each stored layer's exact packed data and scales. A successful copy is synchronized before the destination becomes available. A restored suffix writes only to the new private GPU pages. It cannot overwrite a prefix another request holds.

The adaptive policy first tests whether the prefix has been seen twice or was already reused, and whether the estimated prefill time saved exceeds the measured transfer cost. The short signature is only an admission hint. Every reuse must match the complete token path and tenant in Rust. The `always` option stages every eligible prefix of at least 64 tokens. Both policies may hold duplicate data across RAM and VRAM. This tier reduces repeated computation after eviction. It does not let a single active sequence exceed the GPU pool.

## Reproducibility and failure handling

The fastest arithmetic can change a decision when prompt length, batching or cache hits change. A different first choice can produce a completely different continuation. The 7B-only `--prefill-math stable` mode fixes the attention split count, uses the same FP32 accumulation order for all prompt suffixes including a single token, and interprets prefill as a sequence of paged causal rows. It supports up to 16 simultaneous rows and 1,024-token chunks. It is an empirical reproducibility option for this hardware. It is not a cross-device bitwise guarantee.

The speed profile accumulates 64-input FP16 segments into FP32 totals. A kernel checks every mixed output for nonfinite values. If a segment overflows, the driver recomputes the entire unpublished prompt chunk in strict mode before it can enter the index. A failed device step invalidates that engine and releases its leases. HTTP health reports unavailability and the final ownership counts remain inspectable.

## Optional greedy lookahead

The [local draft](../torch_gpu/lookahead.py) finds repeated token suffixes inside one request. It proposes up to the configured width and verifies the candidates plus a bonus position in parallel. Each proposal reads only its own causal prefix. The commit point advances through matching tokens and the first differing target prediction. Future guesses remain outside the committed length and are overwritten before later reads.

This is a form of [prompt lookup decoding](https://github.com/apoorvumang/prompt-lookup-decoding). There is no second model. It runs for greedy single-request decoding with no other work waiting. Three consecutive zero-hit attempts trigger a short cooldown. The benefit varies sharply by text. The first trial uses eight prompts and three repeats each. A prompt requiring a verbatim copy cannot predict general chat speed.

## Implementation scope

The project extends [KV-Weave](../KV_WEAVE.md), an independent implementation inspired by [PagedAttention](https://arxiv.org/abs/2309.06180). The public model uses [AWQ](https://arxiv.org/abs/2306.00978). KV-Weave's original CPU benchmark, the one-layer CUDA microbenchmarks, direct engine trials and localhost HTTP trials measure different things. Keep their denominators separate.

## Output rows under host memory pressure

The ordinary `refine` head reads 64 original FP16 rows from pinned RAM. The [bounded head](BOUNDED_HEAD.md) instead reads every row that could still win greedy selection. Both can use one of two backing stores.

| Vocabulary source | Behavior |
|---|---|
| `--vocab-source pinned` | Copy the original FP16 matrix into 16 MiB pinned host slabs. The default, used for the four-way comparison. |
| `--vocab-source checkpoint` | Register a read-only view of the on-disk FP16 tensor directly. The kernels use the same addresses relative to each logical slab. The process avoids a second host array. |

Checkpoint mapping uses the [CUDA Driver memory registration API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MEM.html). The binding checks host mapping, registration and read-only registration support in the current CUDA context. The input file stays read-only. A driver error is surfaced if mapping is unavailable. Use pinned staging on such drivers. The registered memory stays live through kernel synchronization. Closing the model unregisters it, and closed runners reject graph replay. A caller constructing stand-alone CUDA graphs must preserve the mapped head for the lifetime of those graphs.

Both strategies retain about 1,039.5 MiB of page-locked source memory for 7B. The operating system may charge a file mapping to the global commit budget even when private process memory is smaller. In the local registration probe every one of 1,089,994,752 source bytes matched. A test with actual graph replay checks rows crossing the 16 MiB boundary, re-registration and file integrity. [Mapped-row tests](../tests_gpu/test_mapped_vocab.py).

When neither pinned strategy fits, `--head gather` fetches individual rows on the CPU and uploads the selected values. For a resident body, a decode graph captures the transformer and shortlist selection. The lookup, transfer and final rescoring run after replay on active rows only. This option trades speed for a smaller persistent host allocation. For larger weights the independent [streaming controls](LAYER_STREAMING.md) operate on the model body.

## Other execution options

- [Incremental reservations](RESERVATIONS.md) grow private output pages at decode boundaries while keeping an order in which all current requests fit. The default reserves the maximum growth of each request at admission.
- [Tiled prompt attention](PROMPT_ATTENTION.md) reads the original grouped keys and values after gathering a single-sequence suffix. It avoids materializing seven identical copies. Packed requests and fixed-order prefill continue to use the existing paged CUDA implementation.
