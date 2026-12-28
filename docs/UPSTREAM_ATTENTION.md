# One-token decode against historical vLLM CUDA kernels

On an RTX 3070, this project's FP16 kernel had lower median latency than
**both** historical vLLM PagedAttention kernels on **14 of 20 shapes**.
It lost all four 64-token cases. Centered INT8 beat both on just 4 of 20.
A second run with different inputs and the shape order reversed reproduced
the same winning and losing shapes.

The comparison covers one layer and two historical kernels from the
[vLLM v0.24.0 release](https://github.com/vllm-project/vllm/releases/tag/v0.24.0).
Upstream [removed these CUDA kernels](https://github.com/vllm-project/vllm/pull/47361)
in July 2026. The labels v1 and v2 identify two kernel implementations.
No vLLM engine or backend selection logic runs here. Current [vLLM backend priorities](https://docs.vllm.ai/en/latest/design/attention_backends/)
put FlashAttention first for standard GQA on Ampere. This benchmark measures
neither that backend nor end-to-end vLLM throughput.

## Results

[Primary samples and errors](../evidence/upstream-attention-rtx3070.json) ·
[Reverse-order repeat](../evidence/upstream-attention-rtx3070-reverse.json) ·
[Benchmark](../bench/upstream_attention.py)

Each cell below is the primary run's median in microseconds per invocation.
Lower is better. All paths use FP16 query and output. Only the last column
compresses the cache. The v2 column includes the reduction kernel.

| Head dim | Batch | Tokens | Dense PyTorch SDPA | Historical v1 | Historical v2 | Local FP16 | Local centered INT8 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 1 | 64 | 7.14 | 3.69 | 5.65 | 7.37 | 12.23 |
| 64 | 1 | 512 | 27.93 | 9.32 | 13.30 | 8.60 | 13.31 |
| 64 | 1 | 513 | 30.57 | 10.11 | 14.62 | 9.08 | 13.98 |
| 64 | 1 | 2048 | 98.81 | 32.13 | 15.67 | 9.32 | 14.18 |
| 64 | 1 | 8192 | 353.27 | 106.65 | 21.22 | 15.68 | 23.73 |
| 64 | 8 | 64 | 6.48 | 4.20 | 5.60 | 6.22 | 10.33 |
| 64 | 8 | 512 | 25.18 | 11.56 | 14.97 | 8.63 | 12.65 |
| 64 | 8 | 513 | 27.54 | 12.20 | 15.10 | 8.52 | 13.03 |
| 64 | 8 | 2048 | 94.46 | 42.67 | 41.82 | 25.96 | 30.46 |
| 64 | 8 | 8192 | 364.08 | 175.94 | 126.85 | 82.48 | 100.24 |
| 128 | 1 | 64 | 9.16 | 4.12 | 5.43 | 11.03 | 21.91 |
| 128 | 1 | 512 | 29.29 | 12.03 | 14.12 | 12.85 | 23.64 |
| 128 | 1 | 513 | 34.30 | 13.39 | 14.90 | 13.07 | 23.86 |
| 128 | 1 | 2048 | 108.10 | 39.63 | 23.14 | 23.91 | 24.91 |
| 128 | 1 | 8192 | 423.81 | 200.70 | 61.66 | 48.61 | 67.84 |
| 128 | 8 | 64 | 9.40 | 6.64 | 7.99 | 11.32 | 21.99 |
| 128 | 8 | 512 | 33.87 | 30.40 | 32.84 | 29.03 | 42.79 |
| 128 | 8 | 513 | 40.06 | 31.46 | 33.95 | 30.54 | 43.55 |
| 128 | 8 | 2048 | 114.82 | 108.57 | 121.34 | 85.40 | 114.12 |
| 128 | 8 | 8192 | 437.71 | 668.70 | 448.12 | 306.33 | 428.72 |

For each shape divide the lower of the two historical medians by the
local median. This gives the historical kernels the benefit of choosing
the faster variant after measurement. A ratio above one favors the local
path. Each shape gets equal weight, including 512 and 513 tokens to exercise
both sides of a partition boundary.

| Local cache | Primary median ratio | Repeat median ratio | Primary ratio range | Shapes above 1.05 in both runs |
| :--- | ---: | ---: | ---: | ---: |
| FP16 | 1.098× | 1.130× | 0.373–1.681× | 11/20 |
| Centered INT8 | 0.809× | 0.835× | 0.188–1.373× | 3/20 |

The 1.05 cutoff illustrates the sensitivity to small differences. It is
not a statistical confidence bound. Against dense SDPA, local FP16 had lower
medians on 17 shapes in the first run and 18 in the repeat. Centered INT8
won 14 in each. At batch 8, 8,192 tokens and head dimension 128, the FP16
page payload was 128 MiB and centered INT8 used 66 MiB including scales.
The synthetic rotation table and key bias added 4 MiB and 1 KiB respectively.
On this workload INT8 quantization saved cache storage while centered
decode took longer than local FP16. The JSON itemizes page tables and temporary split buffers.

## Correctness and timing

- The Qwen2.5 head shapes are 14 query heads sharing 2 KV heads at dimension
  64 and 28 sharing 4 at dimension 128. Each row attends a uniform prefix
  through its current token. Every method sees the same seeded synthetic
  FP16 Q, K and V before cache encoding. The query and values are standard
  normal. Keys start as standard normal plus a shared Gaussian projection
  bias of standard deviation 0.5, followed by split-half RoPE with base
  1,000,000. This exercises centered reconstruction without a model checkpoint.
- All paged paths use the same shuffled physical IDs, 16-token pages and
  int32 lengths. Each implementation gets its native memory layout. Dense
  PyTorch SDPA folds the seven independent queries sharing each KV head into
  the query length dimension, with a fully visible prefix and no KV replication.
- Before and after timing, every FP16 output must match explicit FP32
  matrix products and softmax on the original logical inputs, with absolute
  and relative tolerance 0.002 each. Centered INT8 uses the same tolerance
  on KV reconstructed by gather. Its total error against original inputs
  is reported separately. Gather shares decoding code with the INT8 kernel,
  so this check alone cannot establish quantizer correctness.
- Across both runs the largest absolute errors against original FP32
  attention were 0.000528 for SDPA, 0.001253 for both historical variants,
  0.000449 for local FP16 and 0.012048 for centered INT8. Against its own
  reconstructed KV the centered path peaked at 0.000425. These are tensor
  errors on synthetic inputs. Language quality requires model-level tests.
- For each path the harness warms up five calls, captures a CUDA graph
  containing 20 calls, replays for verification and warms the graph once
  more. Ten CUDA-event samples time one replay each on the same PyTorch
  stream, divided by 20. Each method occupies each timing position twice,
  rotating through a forward and a reverse order. Short prefixes may stay
  in GPU cache. Desktop clock changes and other system activity can still
  affect timings.
- The timed region excludes compilation, graph capture, projection and
  RoPE setup, KV writes, gather, layout conversion, scheduling, sampling
  and the rest of a model. Centered INT8 performs key restoration inside
  timed decode. This test uses static inputs and repeated reads.

## Source and launch fidelity

The [fetch and compile helper](../bench/upstream_attention_source.py)
pins commit [ee0da84ab9e04ac7610e28580af62c365e898389](https://github.com/vllm-project/vllm/tree/ee0da84ab9e04ac7610e28580af62c365e898389).
It verifies SHA-256 for all 13 files on every run, including the upstream
[Apache-2.0 license](https://github.com/vllm-project/vllm/blob/ee0da84ab9e04ac7610e28580af62c365e898389/LICENSE).
The external cache preserves the original source files, including vLLM
and NVIDIA FasterTransformer attribution. No upstream source or compiled
extension is bundled here.

NVRTC instantiates the original [kernel templates](https://github.com/vllm-project/vllm/blob/ee0da84ab9e04ac7610e28580af62c365e898389/csrc/libtorch_stable/attention/attention_kernels.cuh)
directly by name. The only upstream text edit is in memory, removing the
host string-to-enum parser in the FP8 header. The FP16 specialization uses
the upstream unquantized enum directly. In-memory headers supply fixed-width
integer types and the exact FP32 maximum, resolve relative includes and
omit unused host includes, the built-in assert header and a duplicate include.
The attention math, vector operations, warp primitives and kernel bodies
remain unchanged.

The Python driver binding mirrors the [v1 launcher](https://github.com/vllm-project/vllm/blob/ee0da84ab9e04ac7610e28580af62c365e898389/csrc/libtorch_stable/attention/paged_attention_v1.cu)
and [v2 launcher](https://github.com/vllm-project/vllm/blob/ee0da84ab9e04ac7610e28580af62c365e898389/csrc/libtorch_stable/attention/paged_attention_v2.cu)
for dense FP16, without ALiBi or block sparsity. Both use 128 threads,
keys packed in groups of eight FP16 elements and channel-major values. The v1 grid has one
block per query head and sequence. The v2 grid adds 512-token partitions
and a separate reduction, even for one partition. The launchers use their
own dynamic shared-memory formulas. Both projects compile via NVRTC with
C++17 and restricted pointers. This build can differ from an official
wheel compiled with NVCC. The JSON records compiler flags, expressions,
the upstream CUBIN digest and local source hashes normalized to LF.
The recorded local kernels, bindings and shared timing helper match
commit `a339eec074a19540926722569acf746d1f3bf9ce`. The new benchmark and
source helper are identified by their hashes in both result files.

## Reproduce

The recorded system ran Windows 11, Python 3.12.10, PyTorch 2.11.0+cu128,
NVRTC 12.8 and driver 621.01 on an 8 GiB GeForce RTX 3070 (SM86).
Peak PyTorch allocation reached 1,183 MiB under a 1,850 MiB allocator cap.
From the repository root, use the project's CUDA-enabled PyTorch and runtime
headers. The optional tests also require pytest. Only the fetch step needs a
network connection. The compile check requires NVRTC and performs no GPU work.

```sh
python -m pytest -q bench/upstream_attention_test.py
python -m bench.upstream_attention_source --fetch
python -m bench.upstream_attention_source --compile-sm 86
python -m bench.upstream_attention --out primary.json
python -m bench.upstream_attention --seed 948 --dims 128 64 --batches 8 1 --lengths 8192 2048 513 512 64 --out reverse.json
```

The default external cache is `~/.cache/torch-gpu/vllm-<commit>`. Pass
`--cache PATH` consistently to both modules to use another location.
The benchmark detects its GPU architecture automatically. Choose fresh
output filenames, since the harness refuses to overwrite evidence.
