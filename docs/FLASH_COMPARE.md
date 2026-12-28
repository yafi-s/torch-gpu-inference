# Paged decode against vLLM 0.36.0 FlashAttention 2

On one RTX 3070, local FP16 decode had lower paired latency than the
installed vLLM FlashAttention 2 (FA2) operator on **17 of 20 shapes in
both runs**. The median FA2-to-local latency ratio was **1.220×** in the
first run and **1.214×** in a second process with a new seed and reversed
shape order. Fourteen shapes exceeded 1.05× in both runs. The two
64-token cases with head dimension 128 favored FA2 both times.

This is a synthetic, single-layer kernel measurement. The
[matched engine comparison](MATCHED_STACK.md) covers scheduling, prompt
processing and generation with actual weights. Its speed profile uses
centered INT8 on 7B. **The FP16 kernel result cannot explain an engine
speedup by itself.** The [older vLLM kernel test](UPSTREAM_ATTENTION.md)
targets a separate, retired implementation.

## Results

[Primary samples](../evidence/flash-rtx3070.json) ·
[Reverse-order samples](../evidence/flash-rtx3070-reverse.json) ·
[Three-case pilot excluded from totals](../evidence/flash-rtx3070-smoke.json) ·
[Benchmark](../bench/flash_compare.py) ·
[CPU audit](../bench/flash_compare_stats.py)

Divide FA2 latency by local latency within each timing round, then take
the median of those 16 ratios per shape. A ratio above one favors local
decode. Each shape contributes equally to the median below. The last
column shows sensitivity to a 1.05× threshold, which is descriptive
and has no statistical significance guarantee.

| Local KV | Primary median | Repeat median | Wins in primary | Wins in repeat | Same wins in both | Above 1.05× in both |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | 1.220× | 1.214× | 18/20 | 17/20 | 17/20 | 14/20 |
| Centered INT8 | 0.950× | 0.920× | 8/20 | 8/20 | 8/20 | 7/20 |
| Centered INT4 | 0.814× | 0.807× | 5/20 | 5/20 | 5/20 | 4/20 |

**Head dimension mattered.** At D=64 the FP16 median ratios were 1.617×
and 1.609×. At D=128 they were 1.062× and 1.063×. For one row at D=128
and 2,049 tokens the result flipped within 1% of parity. At 64 tokens and
one row, FA2 took 6.02 µs against local FP16's 10.50 µs at D=128.

The four time columns are primary-run medians in **µs per layer call**.
The last two columns show the paired FP16 ratios in the two runs.
The median of paired ratios can differ from the ratio of the time columns.

| D | Batch | Live tokens | FA2 FP16 | Local FP16 | Centered INT8 | Centered INT4 | FP16 ratio | Repeat ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 1 | 129 | 9.66 | 6.91 | 10.56 | 12.57 | 1.398 | 1.395 |
| 64 | 1 | 513 | 14.59 | 8.54 | 13.25 | 16.03 | 1.717 | 1.706 |
| 64 | 1 | 2049 | 15.71 | 9.04 | 13.70 | 16.48 | 1.743 | 1.742 |
| 64 | 4 | 513 | 15.34 | 7.88 | 11.98 | 14.46 | 1.943 | 1.939 |
| 64 | 8 | 129 | 11.74 | 6.34 | 9.50 | 11.28 | 1.854 | 1.846 |
| 64 | 1 | 64 | 5.95 | 5.82 | 9.98 | 12.35 | 1.022 | 1.022 |
| 64 | 8 | 64 | 9.18 | 5.89 | 10.04 | 12.38 | 1.560 | 1.554 |
| 64 | 8 | 2048 | 38.65 | 25.69 | 29.97 | 22.85 | 1.504 | 1.518 |
| 64 | 1 | 8192 | 25.22 | 15.08 | 22.18 | 16.44 | 1.673 | 1.664 |
| 64 | 8 | 8192 | 98.43 | 81.20 | 99.34 | 124.62 | 1.212 | 1.205 |
| 128 | 1 | 129 | 11.97 | 9.76 | 17.63 | 18.66 | 1.228 | 1.224 |
| 128 | 1 | 513 | 12.64 | 12.54 | 22.99 | 24.41 | 1.010 | 1.010 |
| 128 | 1 | 2049 | 23.81 | 23.76 | 24.25 | 24.98 | 1.001 | 0.993 |
| 128 | 4 | 513 | 25.05 | 23.94 | 24.35 | 25.40 | 1.045 | 1.035 |
| 128 | 8 | 129 | 20.93 | 10.59 | 18.45 | 19.52 | 1.976 | 1.982 |
| 128 | 1 | 64 | 6.02 | 10.50 | 20.90 | 22.21 | 0.572 | 0.572 |
| 128 | 8 | 64 | 9.73 | 10.77 | 21.14 | 22.51 | 0.908 | 0.908 |
| 128 | 8 | 2048 | 97.07 | 84.52 | 113.82 | 121.39 | 1.149 | 1.138 |
| 128 | 1 | 8192 | 57.29 | 48.37 | 67.89 | 69.11 | 1.181 | 1.131 |
| 128 | 8 | 8192 | 327.74 | 303.87 | 435.94 | 460.62 | 1.078 | 1.091 |

The first five rows per dimension use the [direct protocol](DIRECT_PROTOCOL.md)
prompt sizes plus one generated token, a proxy for the first decode call.
Local FP16 won nine of those ten shapes in both runs. The other five
rows per dimension cover short and long histories. The 8,192-token rows
exercise one layer beyond the context budgets of the engine tests.
Each capture uses the actual live maximum and the minimum number of pages
for its shape. A serving engine can reserve a wider table or pad a captured
batch, which can change kernel dispatch and timing.

## Accuracy and memory

Both implementations use FP16 queries and outputs. Each path must agree
with FP32 matrix products and softmax on its stored KV, with absolute and
relative tolerances of 0.002 each. The FP16 paths use the original
logical KV. For centered paths the harness gathers each reconstructed
row separately, resetting logical positions for the rotary correction.
The second error column captures the additional effect of compression.
Gather shares code with decode, so the stored-KV comparison alone cannot
validate the entire quantizer. See the [separate rotary tests](../tests_gpu/test_rotary_cache.py).

| Path | Worst absolute error vs stored KV | Worst absolute error vs original KV | Page payload at 8 × 8,192, D=128 |
| :--- | ---: | ---: | ---: |
| FA2 FP16 | 0.000528 | 0.000528 | 128 MiB |
| Local FP16 | 0.000449 | 0.000449 | 128 MiB |
| Centered INT8 | 0.000425 | 0.012048 | 66 MiB |
| Centered INT4 | 0.000791 | 0.190584 | 34 MiB |

Errors are maxima over both full runs. They describe tensors on synthetic
inputs. They do not measure token agreement or language quality.
At the largest shape INT4 reduced page storage most and took the longest
to decode. The page figures include quantization scales. The two centered
paths share the 4 MiB rotation table and 1 KiB projection bias in this
case. Page tables, query offsets, lengths and transient split buffers are
separate. The JSON reports these quantities and the change in live PyTorch
allocations after graph preparation. That delta omits temporary workspace
freed by capture and the FA2 output allocated in advance. It cannot measure
a kernel's peak scratch space.

## What ran

- Python 3.12.10 on Windows 11, GeForce RTX 3070 (SM86), driver 621.01.
  Both paths ran in the same process for each sweep with PyTorch
  2.14.1+cu132 and the [SystemPanic vLLM 0.36.0 Windows x64 build](https://github.com/SystemPanic/vllm-windows/releases/tag/v0.36.0).
  The wheel SHA-256 was
  `fe28943f7a2edb73e8924641276a7daa46e996d4e30d2d6bd8f12be97638e997`.
  The installed wrapper, compiled extension, backend and layout utility
  hashes matched the wheel's RECORD. Their hashes and local source hashes
  normalized to LF are in both files.
- The CUDA [backend import](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/attention/backends/fa_utils.py)
  resolves to `vllm.vllm_flash_attn.flash_attn_varlen_func`.
  The harness calls that installed wrapper with `fa_version=2`,
  `num_splits=0` (automatic), a causal single-token query per row, no
  sliding window, an explicit output, cumulative query offsets, live
  lengths and a page table. A separate untimed dispatch trace required one
  `_vllm_fa2_C::varlen_fwd` call on each shape. The wrapper and package
  were left intact. No engine initialization or model loading is needed.
- The [decoder](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/attention/backends/flash_attn.py)
  uses K and V as split views into a single pool. With the default LBNHC
  order, physical storage for one layer is
  `[page, token, kv_head, 2 * head_dim]`. The benchmark uses that order,
  including strides and V offset. The local paths retain their native
  layouts. All paths use the same shuffled 16-token physical pages and
  uniform lengths. Each row includes its current token.
- The [input generator](../bench/upstream_attention.py) uses Qwen2.5
  head shapes of 14 query heads and 2 KV heads at D=64, and 28 and 4 at
  D=128. All paths see the same seeded Gaussian FP16 Q, K and V before
  encoding. K includes a shared Gaussian bias with standard deviation
  0.5 before split-half RoPE with base 1,000,000. Both compressed paths
  restore the rotated key bias inside timed decode.
- The harness checks eager output before capture. It warms five calls,
  captures 32 calls in a CUDA graph, replays, fills the output with NaNs,
  replays again and verifies that every element was rewritten correctly.
  Sixteen rounds use paired CUDA events on one stream. Each method occupies
  each timing position four times, rotating and reversing order. A final
  correctness check follows timing. The workload repeatedly reads static
  inputs, so short histories can stay in GPU cache. Compilation, cache
  writes, layout conversion, gathering, capture, projections, sampling
  and scheduling are excluded.
- PyTorch peaked at 595 MiB allocated and 814 MiB reserved across the two
  sweeps, with a 1,344 MiB allocator cap. NVML samples before and after
  each case reported at most 61 °C and at least 7,144 MiB free. These
  samples cannot capture every transient peak.

## Reproduce

Audit the two full evidence files using Python's standard library.

```sh
python -m bench.flash_compare_stats
```

For fresh GPU runs use the separate Windows port environment described
in [the matched setup](MATCHED_STACK.md). Run from the repository root,
with `$vbPython` pointing to that environment's interpreter. Keep the GPU
free of other compute workloads and choose unused output paths.

```powershell
$site = Join-Path (Split-Path (Split-Path $vbPython)) 'Lib/site-packages'
$env:CUDA_PATH = Join-Path $site 'nvidia/cu13'
$env:VLLM_CUDART_SO_PATH = Join-Path $site 'torch/lib/cudart64_13.dll'
$env:HF_HUB_OFFLINE = '1'
$env:VLLM_NO_USAGE_STATS = '1'
$env:DO_NOT_TRACK = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& $vbPython -m bench.flash_compare --smoke --out smoke.json
& $vbPython -m bench.flash_compare --out primary.json
& $vbPython -m bench.flash_compare --reverse --seed 948 --out repeat.json
& $vbPython -m bench.flash_compare_stats --primary primary.json --repeat repeat.json
```
