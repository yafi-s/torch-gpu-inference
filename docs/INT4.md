# Grouped 4-bit projections on Ampere

[Q4Linear](../torch_gpu/linear.py) applies bias-free linear projections to contiguous
FP16 activations shaped `[tokens, in]`. It returns FP16 `[tokens, out]`.
The [CUDA kernel](../torch_gpu/kernels/linear.cu) uses FP32 accumulation on tensor
cores. The measurements below cover individual projections on one GPU.

## Projection latency

Median microseconds per call, one token, on an NVIDIA GeForce RTX 3070.
Weights are seeded synthetic tensors with Qwen2.5-7B dimensions. Each row
compares the same quantized values in three execution paths.

| Projection | Out × in | W4A16 | Resident FP16 | Expand + FP16 | FP16 / W4A16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| qkv | 4608 × 3584 | 21.504 | 76.186 | 169.165 | 3.54× |
| out | 3584 × 3584 | 17.203 | 60.006 | 131.482 | 3.49× |
| gate_up | 37888 × 3584 | 157.286 | 602.931 | 1466.163 | 3.83× |
| down | 3584 × 18944 | 78.643 | 291.021 | 679.526 | 3.70× |
| head | 152064 × 3584 | 617.062 | 2358.272 | 5708.390 | 3.82× |

The resident FP16 baseline dequantizes once before timing and runs PyTorch
`linear`. Its memory requirement is for one projection at a time. The expansion
baseline starts with packed weights on every call and runs tiled dequantization
followed by FP16 `torch.mm`. Each measurement excludes loading, repacking, graph
capture, and host dispatch. These are kernel timings. They do not measure model
throughput or output quality.

**The advantage shrinks with more tokens.** At 16 tokens the gate/up projection
took 166.707 µs against 625.050 µs for resident FP16. At 128 tokens it took
873.267 µs against 859.341 µs. At 256 tokens the times were 1857.946 µs and
1677.926 µs, with 2621.645 µs for expand + FP16. At 512 tokens the dispatch
uses the expansion path, which adds conversion cost over resident FP16.
The 256-token cutoff is a heuristic based on the tested shapes.

[Raw measurements, configuration, and exploratory variants](../evidence/linear-rtx3070.json)
include all sampled event intervals divided by calls per graph, early validation
failures, and discarded variants. The two main runs used Windows 11, Python
3.12.10, PyTorch 2.11.0+cu128, CUDA 12.8, SM86 and seed 737. Each path ran
three warm-up calls, captured five projections, replayed once for warm-up, then
timed seven graph replays with CUDA events. The reported median uses the seven
per-call measurements. `payload_GB_s` counts weight bytes once per projection.
Cache hits, repeated reads, activation traffic and temporary buffers make it
different from physical DRAM bandwidth.

Run from the repository root with the CUDA environment active.

```sh
python -m bench.linear --shapes qkv out gate_up down --batch 1 8 16 32 128 256 512 --paths dispatch fp16 expand --repeats 7 --inner 5
python -m bench.linear --shapes head --batch 1 8 16 --paths dispatch fp16 expand --repeats 7 --inner 5
python -m pytest -q tests_gpu/test_linear.py
```

## Packing contract

The [Qwen configuration](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/blob/main/config.json)
specifies 4-bit AWQ GEMM with zero points and groups of 128 input features.
For `K` inputs and `N` outputs, `from_awq` expects the following tensors.

| Tensor | Shape | Interpretation |
| --- | --- | --- |
| `qweight` | `[K, N/8]` | 8 unsigned 4-bit weights per int32 |
| `qzeros` | `[K/128, N/8]` | 8 unsigned 4-bit zero points per int32 |
| `scales` | `[K/128, N]` | Scale stored as FP16 |

[AutoAWQ's GEMM packer](https://github.com/casper-hansen/AutoAWQ/blob/main/awq/modules/linear/gemm.py)
writes output columns in the order `0,2,4,6,1,3,5,7` from the lowest nibble up
in **both** integer tensors. The [reference unpacker](https://github.com/casper-hansen/AutoAWQ/blob/main/awq/utils/packing_utils.py)
uses the direct zero point in `(q - zero) * scale`. Repacking preserves every
quantized value. Calling `cat([q,k,v])` or `cat([gate,up])` combines outputs
in the same order without an additional quantization step.

`from_fp` handles unpacked weights such as an optional output head. It stages
FP16 chunks of up to 16 MiB on the tested dimensions, includes zero in each
group's min/max range, stores the rounded FP16 scale, rounds the zero point
and values to nearest even, then clamps the codes to 0–15. This is a lossy
min/max quantizer. Its output can change logits and selected tokens. The
microbenchmark does not establish quality relative to a full-precision head.

## Execution layout

- Each 8-output by 128-input tile uses 512 bytes of packed weights and 32 bytes
  of metadata. Each output has a scale and a biased zero point. Padded output
  rows count toward `nbytes`. For aligned outputs this costs 4.25 bits per weight.
- Each lane loads four 32-bit words from a tile. A word holds eight input
  values, with even and odd indices separated by 16 bits. A mask and a bitwise
  OR form the FP16 pair `1024 + q`. Subtraction of `1024 + zero` is exact,
  and multiplication by the scale produces the dequantized FP16 pair.
- Two tiles supply the weight operand of
  [`mma.sync.m16n8k16`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#matrix-fragments-for-mma-m16n8k16-with-floating-point-type).
  Both operands use the same permutation of K. A single block produces 16
  outputs for a tile of 1, 8, 16, or 32 tokens. Two, four or eight warps divide
  the input groups and combine FP32 partial sums in shared memory. The one-token
  specialization broadcasts the input and writes only the first result column.
- Through 256 tokens, the fused path uses one kernel launch and no global
  reduction buffer. A contiguous view starting at an unaligned offset requires
  a copy for 128-bit loads. Larger batches expand up to 64 MiB of FP16 weights
  per tile on the tested dimensions. `dequantize()` intentionally materializes
  the whole projection for inspection. Kernels run on the current PyTorch stream.
  Load and warm up the required shapes before CUDA graph capture.

## Correctness and limits

Set `QWEN_AWQ_DIR` to a local Qwen2.5-7B-Instruct-AWQ checkpoint to enable
the real-weight test. The [12 tests](../tests_gpu/test_linear.py) passed on the
RTX 3070 with this fixture enabled. The first layer's complete key projection
matched an independent CPU unpacker exactly. The fused products are checked
against CPU FP32 products rounded to FP16 with absolute tolerance 0.001 and
relative tolerance 0.0015. Other cases cover partial output tiles, synthetic
Qwen input widths, FP16/BF16 head packing, unaligned views, concatenation and
CUDA graph replay with changed inputs.

The earlier dense fallback at 65 tokens missed that FP32 tolerance on three
fixtures. The greatest difference among the failing real-weight entries was
0.0015869140625. Dense prefill inherits PyTorch's installed cuBLAS FP16
reduction settings. The final tests check 65 and 256 tokens against the CPU
reference and the 257-token fallback against a CUDA FP16 linear operation on
independently reconstructed weights. No process-wide precision setting is
changed. This implementation assumes finite model weights representable in
FP16, positive sizes, K divisible by 128 and 32-bit tensor indexing. It has
only been measured on SM86.
