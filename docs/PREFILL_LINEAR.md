# Tiled W4A16 prompt projections on RTX 3070

At 512 tokens, the four first-layer projections took **5.51 ms with FP32
accumulation**, down from **7.20 ms** on the previous dispatch. The fastest
opt-in mode took **3.53 ms** using FP16 partial sums. Multiplying those times
by 28 estimates 154.16 ms, 201.56 ms and 98.86 ms respectively for projection
work alone. Full-model prompt processing includes additional operations.

All three FP16 partial-sum modes remained finite on
the first-layer inputs tested here. They returned NaN in a synthetic
cancellation case that the default FP32 kernel handled correctly.

## Measured projection time scaled to 28 layers

Median milliseconds from the four-projection graph multiplied by 28.
All inputs came from a reconstructed first layer of Qwen2.5-7B-Instruct-AWQ.
Each length used seven samples, two graph calls per sample. Lengths between
powers of two used the reverse path order. The 512-token repeat used
the reverse order with 11 samples and three calls per sample.

| Tokens | Previous dispatch | FP32 | FP16 partial 128 | FP16 partial 64 | FP16 partial 32 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 24.96 | 23.30 | 15.65 | 16.04 | 16.87 |
| 65 | 34.31 | 33.78 | 24.49 | 24.99 | 26.29 |
| 127 | 44.80 | 46.09 | 28.47 | 29.46 | 28.36 |
| 128 | 46.36 | 42.51 | 26.23 | 26.85 | 30.79 |
| 256 | 91.39 | 84.25 | 49.01 | 53.75 | 57.92 |
| 257 | 144.01 | 96.95 | 60.80 | 62.86 | 64.80 |
| 509 | 196.33 | 156.46 | 102.04 | 103.66 | 113.14 |
| 512 | 201.56 | 154.16 | 98.86 | 103.66 | 113.11 |
| 512 repeat | 199.66 | 157.25 | 102.10 | 103.74 | 114.00 |
| 1024 | 368.05 | 313.14 | 210.45 | 208.92 | 231.43 |

At 127 tokens FP32 regressed from 44.80 to 46.09 ms. The 65-token measurement
also shows the cost of a partially occupied last tile. At 1,024 tokens the
64-input partial was slightly faster than the 128-input version. Small timing
differences can vary with GPU clocks and concurrent desktop activity.

[Raw timings, all accuracy fields, compiler resource counts and stress test](../evidence/prefill-linear-rtx3070.json)
cover the retained kernels. The measurements used Windows 11, driver
32.0.16.2101, an RTX 3070, Python 3.12.10, PyTorch 2.11.0+cu128 and CUDA 12.8.
The largest PyTorch allocator reservation recorded in these benchmark runs
was 1,038 MiB. The test holds one layer plus temporary reference tensors.

## Numerical behavior

Relative L2 error against FP32 PyTorch products for the first 512-token run.

| Path | QKV | Output | Gate/up | Down |
| --- | ---: | ---: | ---: | ---: |
| `baseline` | 0.000271 | 0.000273 | 0.000230 | 0.000210 |
| `fp32` | 0.000210 | 0.000209 | 0.000230 | 0.000209 |
| `fp16_128` | 0.000285 | 0.000487 | 0.000328 | 0.000515 |
| `fp16_64` | 0.000253 | 0.000379 | 0.000323 | 0.000400 |
| `fp16_32` | 0.000233 | 0.000306 | 0.000320 | 0.000334 |

The [tests](../tests_gpu/test_prefill_linear.py) cover all 16 compiled tiles,
all four projection shapes, FP32 reference products, CUDA graph replay and
exact prefix parity for 64, 65, 127, 128, 256, 257, 509, 512 and 1,023
tokens against a 1,024-token call in each mode. All eight tests passed with
the optional local checkpoint enabled. These local errors do not establish
token agreement across the entire network.

The stress case uses a 3,584-column matrix of ones. Each input row has
1,792 values of +4,096 followed by 1,792 values of −4,096. Adding 128 to
the first element gives an exact dot product of 128. FP32 returned 128.
Even the shortest FP16 partial exceeded the representable range before
opposite signs could cancel, and every mixed output was NaN. Replaying
the same graphs with inputs of 0.5 returned 1,792 in all modes.

## What the kernel computes

[The CUDA source](../torch_gpu/kernels/prefill_linear.cu) multiplies contiguous
FP16 activations by the existing [packed W4A16 projection](INT4.md). It does
not change model loading, checkpoint ordering, or the small-batch decode path.
The public entry point is `project(linear, x, *, accumulation="fp32")`. A
successful call returns contiguous FP16 output. A return value of `None` tells
the caller to use the general projection. Accepted inputs have 64 through 1,024
tokens, one of the four projection shapes below, contiguous FP16 storage and
16-byte alignment. In a partial
last tile, inactive lanes read the final valid activation row. Only real
rows are stored.

Each thread block reuses an activation tile across its warps. Asynchronous
16-byte copies move groups of four input vectors per row from device memory
to shared memory. Within each 32-feature slice, eight adjacent lanes read
eight consecutive 16-byte vectors. This transposition at load time preserves
the K permutation used in the packed weights. Every warp handles its own
output columns, subtracts the exact biased zero before scaling the weights,
and multiplies FP16 fragments with `mma.sync.m16n8k16`. No expanded weight
matrix or inter-block reduction buffer is needed.

The default uses FP32 throughout each dot product. The opt-in modes
`fp16_32`, `fp16_64`, and `fp16_128` use FP16 tensor-core partials for
32, 64, or 128 inputs before adding them to a running FP32 sum.
Rounding in the partials is irreversible. The final output type alone does
not determine the numerical behavior.

## Workload and arithmetic

For a 512-token prompt, the four projections in one Qwen2.5-7B layer have
`(K, N)` equal to `(3584, 4608)`, `(3584, 3584)`, `(3584, 37888)`, and
`(18944, 3584)`. Across 28 layers this gives 6,525,288,448 weight values
and 6.682 trillion multiply/add operations counted as two FLOPs per pair.

At the reference boost clock, [NVIDIA's RTX 3070 specifications, table 8](https://www.nvidia.com/content/dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf#page=41)
list 40.6 dense TFLOPS for FP16 inputs with FP32 accumulation and 81.3 for
FP16 accumulation. A 120 ms projection budget would require 55.68 TFLOPS.
At the listed FP32 accumulation peak the arithmetic alone would take 164.58 ms.
Actual GPU clocks can exceed the reference boost clock. The shorter measured
FP32 time corresponds to 43.35 TFLOPS. Clock variation, memory traffic,
conversion, scheduling and launch overhead all affect the observed time.

## Measurement protocol

[The benchmark](../bench/prefill_linear.py) uses CUDA events and captured graphs.
It warms up each path with three individual calls, captures a fixed number of
calls per replay, then warms up the graph. Each sample is one event interval
divided by the number of calls per replay. The fixed baseline reproduces the
original general dispatch, including the switch to tiled expansion and
`torch.mm` above 256 tokens.

For the checkpoint runs, a short repeated English prompt is tokenized locally.
The benchmark reconstructs the first layer's inputs using the checkpoint's
embedding, RMSNorm weights, projection weights and biases, RoPE, causal
attention and SwiGLU. Every variant sees those same activation tensors.
The four-projection graph replays just QKV, O, gate/up and down in sequence
on those inputs. Results scaled by 28 are **estimates of projection time**.
They exclude attention, normalization, Python dispatch, tokenization,
host transfers, loading and model quality. They do not time the full model.

For accuracy, the independent products use PyTorch FP32 `linear` on the
expanded FP16 weights and input values, with TF32 disabled. The relative L2
error divides the norm of the difference by the reference norm. Gain is
the output/reference dot product divided by squared reference norm, so
a value below one indicates contraction in the reference direction.
The exact-match fraction compares the result to the reference rounded to FP16.

## Variant selection

The [exploratory measurements](../evidence/prefill-linear-search.json) retain
951 projection and graph timing rows, including alternatives removed from
the current command line. The initial trials compared two or three activation
buffers, explicit weight prefetch into registers and staging both operands
in shared memory. No pipeline won consistently across shapes and precision
modes. The retained kernel double-buffers activations and loads packed
weights directly into registers. Four warps share a block. The dispatch
selects 16, 32 or 64 token rows and 16 or 32 output columns per warp.
It favors smaller tiles when padding would leave too many rows idle.
NVRTC's SM86 assembler reported zero stack and spill bytes in all retained
variants. An earlier attempt to force two blocks per SM spilled registers
in several eight-warp variants and was discarded before GPU timing.

On the fixed-layout 512-token trial, 256- and 512-input partials were
slower and generally less accurate than 128-input partials. A later
16-input trial improved local accuracy but raised the 28-layer projection
estimate to 122.95 ms. The public kernel offers 32, 64 and 128 as explicit
alternatives to FP32.

## Reproduce

With the CUDA environment active, set `QWEN_AWQ_DIR` to the local checkpoint
directory from [the pinned model downloader](../tools/fetch.py). The commands
below use PowerShell syntax.

```powershell
python -m pytest -q tests_gpu/test_prefill_linear.py
python -m bench.prefill_linear --checkpoint $env:QWEN_AWQ_DIR --batch 64 128 256 512 1024 --paths baseline fp32 fp16_128 fp16_64 fp16_32 --repeats 7 --inner 2 --block --accuracy
python -m bench.prefill_linear --checkpoint $env:QWEN_AWQ_DIR --batch 65 127 257 509 --paths fp16_32 fp16_64 fp16_128 fp32 baseline --repeats 7 --inner 2 --block --accuracy
python -m bench.prefill_linear --checkpoint $env:QWEN_AWQ_DIR --batch 512 --paths fp16_32 fp16_64 fp16_128 fp32 baseline --repeats 11 --inner 3 --block --accuracy
```

Omitting `--checkpoint` and `--block` enables a synthetic per-projection
benchmark. The `sweep_fp32` and `sweep_fp16_128` paths inspect the retained
tile variants individually. Loading and warming the CUDA module before
graph capture keeps compilation outside the measurement.
