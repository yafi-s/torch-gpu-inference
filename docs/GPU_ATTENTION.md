# GPU paged attention

`torch_gpu.attention.PagedKV` stores post-RoPE keys and values in fixed physical
pages. The caller owns logical order, page references, copy-on-write and eviction.
All tensor inputs must be contiguous on the pool's CUDA device. Each call uses
the current PyTorch stream. The kernels implement inference without autograd.

## Use

```python
import torch
from torch_gpu.attention import PagedKV

cache = PagedKV(layers=1, pages=16, page_size=16, kv_heads=2, head_dim=64)
k, v = torch.randn(2, 17, 2, 64, dtype=torch.float16, device="cuda")
q = torch.randn(1, 14, 64, dtype=torch.float16, device="cuda")
table = torch.tensor([[5, 2, -1]], dtype=torch.int32, device="cuda")
slots = torch.tensor([*range(80, 96), 32], dtype=torch.int32, device="cuda")
lengths = torch.tensor([17], dtype=torch.int32, device="cuda")
cache.store(0, k, v, slots)
y = cache.decode(0, q, table, lengths)
prefix_k, prefix_v = cache.gather(0, table[0], 17)
```

Store accepts independent physical token addresses per input row. Use unique
writable slots and `-1` to skip padded rows. Decode includes the current token,
so store its K/V first. Table width determines maximum context for the captured
shape. Inactive rows use length zero and yield exactly zero. Entries after each
live prefix can be `-1`. Gather returns a contiguous FP16 sequence for a prefill
consumer. All live slots must already have been initialized at the requested
layer. Inputs must be finite. Never pass duplicate live write addresses.

Shape, dtype, layer and device checks happen on the host. GPU values stay on
the device. Out-of-range writes are ignored and invalid pages are skipped in
decode or zero-filled in gather. Lengths are clamped to table capacity during
decode. These bounds checks protect indexing, but cannot validate ownership
of in-range slots. Warm up the requested shapes on a side stream before CUDA
graph capture. Keep captured tensors alive and update their contents in place.

## Layout and arithmetic

Each 16-token tile groups all channels of one KV head. One lane reads four
channels from one token in a 2-, 4- or 8-byte packet. Within a channel block,
the lane reads channels `d, d+1, d+8, d+9` as a unit. The storage width is
4, 8 or 16 bits per channel respectively. Quantization uses separate FP32
scales for K and V for every token, layer and KV head. The symmetric signed
range is -7 to 7 or -127 to 127 with round-to-nearest ties-to-even. All-zero
rows have zero scale. Gather reconstructs FP16 tensors. INT8 decode rounds
the reconstructed components to FP16 before each Tensor Core operation.

INT4 decode keeps the signed integer codes exactly representable in FP16.
The K scale multiplies the resulting FP32 dot product. The V scale multiplies
the softmax numerator immediately before the second Tensor Core product.
The denominator uses unscaled weights. This avoids per-channel scaling and
changes rounding relative to gather. Very small scaled probabilities can
underflow in FP16. A final clamp to the finite FP16 range handles a possible
rounding overshoot at the largest representable value.

One warp covers up to eight query heads of a KV head. The first Tensor Core
product computes 16 token scores by eight heads. FP32 running maxima, sums
and rescaled accumulators implement online softmax. The second product uses
FP16 unnormalized weights and FP16 values with FP32 accumulation. Register
transposes keep the value product and final output coalesced. The warp layout
follows [NVIDIA's PTX MMA and movmatrix specification](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html).

At most 128 partitions process disjoint ranges of long contexts, with launch
geometry determined by batch size, KV groups, SM count and table width. The
actual token ranges depend on device lengths. A second kernel normalizes
per-partition sums in one common softmax frame. The direct path needs no
scratch. Split scratch costs `4 * batch * query_heads * parts * (head_dim+2)`
bytes. Neither path materializes a history-sized score matrix.

Persistent bytes per page equal
`2 * layers * page_size * kv_heads * (head_dim * bits/8 + scale_bytes)`.
The scale cost is 0 bytes for FP16 and 4 for each quantized format. The
`nbytes` property counts actual cache tensors. It omits allocator padding,
page tables, transient outputs, split scratch and CUDA graph memory.

## Reproduce

Run these commands from the repository root with the CUDA-enabled dependencies.

```sh
python -m pytest -q tests_gpu/test_attention.py
python -m bench.attention --baseline folded --batch-graph --batches 1 8 --lengths 64 512 2048 8192 --dims 64 128 --formats fp16 int8 int4 --repeats 7 --iterations 20
```

The test suite passed all 56 cases on the RTX 3070. It constructs the logical
history on CPU independently of the cache, quantizes it with PyTorch, and
compares the kernel to FP32 dot products and softmax. It also checks exact
store/gather round trips, shared and reordered pages, poisoned tails, odd
head counts, 8,195-token contexts, high scores, zero lengths, offset views,
device-side metadata guards, graph replay and full-scale INT4 values.

## Single-layer results on the RTX 3070

[Raw timings and errors](../evidence/attention-rtx3070.json) were collected on
Windows 11, PyTorch 2.11.0+cu128 and CUDA 12.8. Each case uses the same seeded
random FP16 Q/K/V source for both paths, a uniform live length and shuffled
16-token physical pages. Query and KV head counts are 14 and 2 for D=64,
28 and 4 for D=128. The dense PyTorch SDPA baseline views the seven queries
per KV head as independent query positions, each attending the entire prefix.
It neither expands KV nor applies a triangular mask. Dense storage is already
contiguous. Both implementations warm up five times and run a CUDA graph of
20 repeated calls. Seven CUDA-event samples alternate which path goes first.

The figures below are medians in microseconds per invocation. Each baseline
is timed again alongside its particular cache format. Speedup divides the
paired SDPA median by the paged median. This isolates one attention layer
under repeated reads. Excluded work includes store, gather, dense layout
conversion, compilation, capture, scheduling, projections and the rest of
the model. Short histories can remain in GPU cache across repeated reads.
The numbers do not predict a serving throughput multiplier.

| Batch | Tokens | D | Cache | Dense SDPA us | Paged us | Speedup |
| ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| 1 | 64 | 128 | FP16 | 9.22 | 10.85 | 0.85x |
| 8 | 64 | 128 | FP16 | 9.67 | 11.42 | 0.85x |
| 8 | 64 | 128 | INT8 | 9.32 | 6.49 | 1.44x |
| 8 | 64 | 128 | INT4 | 9.32 | 6.04 | 1.54x |
| 8 | 8192 | 64 | FP16 | 404.63 | 84.53 | 4.79x |
| 8 | 8192 | 64 | INT8 | 387.83 | 51.87 | 7.48x |
| 8 | 8192 | 64 | INT4 | 404.81 | 41.46 | 9.76x |
| 8 | 8192 | 128 | FP16 | 459.83 | 306.38 | 1.50x |
| 8 | 8192 | 128 | INT8 | 450.76 | 160.86 | 2.80x |
| 8 | 8192 | 128 | INT4 | 453.02 | 101.56 | 4.46x |

The two 64-token D=128 cases above were the only final FP16 regressions.
The table below summarizes all 16 workload shapes per format, weighting
each shape equally. Error columns report the worst observed absolute element
difference across all shapes. The rounded reference uses the same cached
K/V reconstructed through gather. The original reference uses unquantized
FP16 K/V. INT4 had substantially larger error against the original inputs.
Language quality and token agreement require separate model evaluations.

| Cache | Faster cases | Median speedup | Max vs rounded SDPA | Max vs original SDPA |
| :--- | ---: | ---: | ---: | ---: |
| FP16 | 14/16 | 2.69x | 0.000488 | 0.000488 |
| INT8 | 16/16 | 3.53x | 0.000488 | 0.010765 |
| INT4 | 16/16 | 3.84x | 0.000977 | 0.227539 |

At batch 8 and 8,192 tokens, multiplying the one-layer cache payload by 24
layers for D=64 projects 768, 408 and 216 MiB for FP16, INT8 and INT4.
Multiplying by 28 layers for D=128 projects 3,584, 1,848 and 952 MiB. These
are arithmetic projections of dedicated physical pages with no sharing.
Actual peak allocated PyTorch memory during the single-layer sweep was
640.5 MiB including benchmark inputs, references, caches and graphs. The
recorded run used a process allocator cap of 1,850 MiB.

### Prior runs and negative results

- The [first baseline](../evidence/attention-rtx3070-initial.json) used
  `enable_gqa=True` on each single-query row, with one invocation per graph
  replay. To select those settings now add `--baseline gqa --no-batch-graph`.
  It reached 3,599.7 MiB peak allocated and ran much slower on this machine.
  The folded baseline and batched graph timing above supersede those ratios.
- [Before the INT4 change](../evidence/attention-rtx3070-before-int4.json),
  INT4 reconstructed every channel before both matrix products and lost
  five of 16 comparisons against the folded baseline. At batch 8, 8,192
  tokens and D=128, it took 440.51 us. Factoring out the scales reduced it
  to 101.56 us. The maximum absolute difference from rounded SDPA changed
  from 0.000488 to 0.000977 across the complete sweep.
