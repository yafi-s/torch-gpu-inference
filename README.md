# Torch GPU Inference

**Serve a 7B language model on an 8 GiB RTX 3070.** Rust owns the physical pages. Handwritten CUDA kernels multiply packed weights and read quantized KV directly from those pages. A single Python worker schedules requests and streams results to local clients. A separate [14B configuration](docs/LAYER_STREAMING.md) moves projection weights through the same GPU.

**0.1.1** fixes excessive prompt splitting with streamed weights. On two 14B bursts of eight concurrent requests, median completion time fell from 33.62 s to 7.42 s. All 16 response texts matched. [What changed and how we checked it](docs/STREAMED_SCHEDULING.md).

[Explore the benchmarks](artifacts/benchmarks.html) · [Read the engineering report](output/pdf/Torch-GPU-Inference.pdf) · [Replay traffic](artifacts/replay.html) · [Install the release](docs/RELEASE.md) · [Inspect the measurements](evidence) · [Run the checks](docs/REPRODUCE.md) · [Read the implementation](docs/ENGINE.md)

![Replay of a measured eight-slot Qwen 7B workload](artifacts/replay.png)

The image shows aggregate traffic in a deliberately constrained 100-page pool. The [standalone HTML replay](artifacts/replay.html) works from disk with no server. Use the time slider, inspect a request or select a page state. The local server adds an interactive playground, real workloads, cancellation and live scheduling controls.

## What the 3070 actually did

We ran Qwen2.5-7B-Instruct-AWQ with 96 generated tokens per request, cold pretokenized prompts, no drafts and no prefix hits. Each cell is the median **total output tokens per second**, including scheduling and prompt processing, from 16 timed groups across four launches. Concurrent rates sum all requests.

| Concurrent requests × prompt tokens | vLLM 0.36 Windows | Torch control | Torch bounded | Torch speed |
|---|---:|---:|---:|---:|
| 1 × 128 | 88.28 | 87.25 | 96.61 | **100.68** |
| 1 × 512 | 79.41 | 78.35 | 85.99 | **93.86** |
| 1 × 2,048 | 55.04 | 52.46 | 55.73 | **63.44** |
| 4 × 512 | 218.86 | 201.87 | 213.55 | **245.92** |
| 8 × 128 | 536.84 | 512.62 | 531.91 | **602.89** |

**Speed** led the Windows baseline in **80 of 80** groups. Median paired gains ranged from 12.2% to 18.2%. At 512 input tokens with one request, the first token arrived at 120.7 ms versus 165.5 ms for vLLM. This profile changes prompt arithmetic, output scoring and KV precision. It matched vLLM on 238 first tokens and 141 complete 96-token sequences out of 240.

**Bounded** kept the control's FP16 KV and FP32 prompt arithmetic. It returned **the same 240 complete outputs as the control** and ran 3.8% to 10.8% faster across the five shapes. Against vLLM it won all 48 single-request groups and lost all 32 batched groups. Both bounded and control matched vLLM on 219 complete outputs. The control itself trailed vLLM in all 80 groups.

Both engines ran on the same Windows PC with Python 3.12, PyTorch 2.14.1 and CUDA 13.2. The [community build of vLLM](https://github.com/SystemPanic/vllm-windows/releases/tag/v0.36.0) ran TorchInductor, Marlin, FlashAttention 2 and CUDA graphs. A verified adapter limited Windows memory during weight loading. The timed vLLM execution path was unchanged. These results do not rank Linux deployments, commercial model labs or production traffic.

The table uses the pinned study revision. A [repeat on the packaged runtime](docs/FOUR_WAY.md#release-replay) reproduced 59 of 60 complete speed outputs and 60 of 60 bounded outputs on the first round. Median rates were within 1% of the earlier local runs. The repeat does not increase the number of comparisons against vLLM.

**What made it faster?** In an [eight-configuration internal study](docs/FACTORS.md), switching the output layer improved median throughput by 11.35% across matched settings. Short FP16 prompt partials added 6.63% in their own matched comparisons. INT8 KV cut cache bytes by 48.4% but cost 1.88% in throughput. All of these short prompts already fit the FP16 cache. Use `-KV fp16 -Head refine -PackPrompts` when there is ample room. Keep INT8 for longer contexts or more simultaneous requests.

[Four-way experiment and launch order](docs/FOUR_WAY.md) · [Recorded tokens and timings](evidence/direct) · [Prior matched comparison](docs/MATCHED_STACK.md) · [Windows setup](docs/WINDOWS_COMPARISON.md) · [Separate llama.cpp HTTP benchmark](evidence/paired-7b-tiled.json)

### What happens when people arrive while the server is busy?

The [traffic study](docs/TRAFFIC.md) matched 2,560 usable cache positions, enabled prefix reuse and recorded 504 completions. Every engine reported the same cache hit count on every request. The speed arm led all nine paired traces. The bounded arm trailed vLLM by 0.5% to 2.2% on the workload medians.

| 7B traffic | vLLM Windows | Torch bounded | Torch speed | Speed vs vLLM |
|---|---:|---:|---:|---:|
| 16 independent documents | 124.00 tok/s | 123.64 tok/s | 147.36 tok/s | +18.8% |
| 16 documents sharing 640 tokens | 420.17 tok/s | 412.33 tok/s | 460.38 tok/s | +9.5% |
| 24 requests arriving 150 ms apart | 219.60 tok/s | 218.05 tok/s | 250.61 tok/s | +14.0% |

For staggered arrivals, 95th-percentile time to first token fell from 2.31 s to 1.93 s with speed. Its longest pause between tokens was 130 ms, versus 629 ms for vLLM. Speed matched all 64 vLLM tokens in 112 of 168 requests. Inspect each recorded arrival, delay, answer duration and gap in the **Traffic** tab of the [offline explorer](artifacts/benchmarks.html).

### How can a GPU skip vocabulary rows safely?

For greedy generation, the [bounded head](docs/BOUNDED_HEAD.md) computes an INT8 estimate and a conservative interval for every possible next token. A row stays in contention if its upper endpoint can reach the best lower endpoint. The GPU then rereads the original FP16 weights of every possible winner from pinned RAM. The shortlist has no fixed cap. Even an exact tie is retained.

We exhaustively scored **2,491,416,576 rows** across 16,384 hidden vectors. INT8 alone changed 134 decisions. After the FP16 retries, all 16,384 winning token IDs and scores matched the fixed-order full scan. The median number of original rows read was **four out of 152,064**. The single-token projection took 1.21 ms versus 2.31 ms for PyTorch's dense FP16 projection. This head is greedy-only. Its remaining scores are approximate, and the reduction order of another GPU library can still change a near tie.

[CUDA code](torch_gpu/kernels/bounded.cu) · [Rounding argument and limits](docs/BOUNDED_HEAD.md) · [Row counts, winning IDs and raw GPU timers](evidence/bounded-7b.json)

### What did speed cost?

We executed the same AWQ checkpoint with independent, unmodified Transformers decoder layers, unpacking each projection to FP16. On **16,384 held-out next-token predictions** from 64 WikiText-2 blocks, the reference perplexity was 13.9002. Lower is better.

| Profile | Perplexity | Change from reference, paired 95% interval | Top-token agreement |
|---|---:|---:|---:|
| FP16 KV and head, FP32 prompt accumulation | 13.8996 | −0.004% [−0.016%, +0.008%] | 99.74% |
| INT8 KV, 64-row head refinement | 13.9662 | +0.475% [+0.288%, +0.660%] | 99.24% |
| INT4 KV, 64-row head refinement | 14.6360 | +5.293% [+4.199%, +6.409%] | 87.18% |

These quality checks used PyTorch 2.11.0 with CUDA 12.8 and single-prompt teacher forcing, separately from the compiled throughput comparison. On the raw text, the speed profile chose the observed next token 49.46% of the time versus 49.52% for the reference. Agreement and accuracy measure different things.

The original per-token INT4 implementation collapsed on the first diagnostic sample. Large, position-dependent key offsets consumed nearly the entire quantizer range. The CUDA path now subtracts the rotated key bias before storing a key and reconstructs it at the correct **logical** position. This includes shared pages at arbitrary physical addresses. INT8 is the recommended default. INT4 remains an explicit accuracy tradeoff.

[Full failure record](evidence/quality-7b-v1.json) · [Ablations](evidence/ablation-7b-v1.json) · [Fresh precision control](evidence/confirm-7b-control.json) · [Fresh quantized results](evidence/confirm-7b-speed.json)

### Does a changed continuation change the answer?

On all **1,319 GSM8K test questions**, the local 7B profiles generated the same token sequence 932 times. The speed profile solved 973 questions (73.77%) and the precision control solved 966 (73.24%). The paired difference was **+0.53 percentage points** with a 95% interval of **−0.61 to +1.67**. It cleared the prespecified two-point tolerance. The interval includes zero, so there is no clear evidence of a gain.

Each profile missed the requested final-line format on 216 questions. A separate, more permissive last-number check scored 88.32% and 87.72%. Both scoring rules were fixed before the test. These are two profiles of this engine, with the same AWQ model and no external tools. [Protocol and limitations](docs/ANSWERS_PROTOCOL.md) · [Raw paired scores and hashes](evidence/answers)

### Long prompts and changing demand

At 32,000 input tokens the [tiled prompt kernel](docs/PROMPT_ATTENTION.md) reduced median time to the first token from **19.30 to 12.70 seconds**. Peak allocated tensors fell from 5,069 to 4,636 MiB. The two paths produced identical tokens for all 15 synthetic retrieval prompts. Every label was correct. Both used the same file-backed output head without graphs for this test.

When clients asked for up to 384 tokens but usually stopped after a number, [incremental reservations](docs/RESERVATIONS.md) let eight requests share a pool that otherwise admitted just one. Median paired burst speedup was 2.55× with fixed arithmetic and 3.18× with speed arithmetic. Jobs that consumed their full budgets could pause while older jobs grew. A [follow-up with changing reply lengths](docs/DEMAND.md) found that reserving the full limit gave the smoothest streaming. It stays the default.

For [14B](docs/LAYER_STREAMING.md), the default keeps half of the 48 blocks resident on the card. A [compact placement](docs/PLACEMENT.md) with 40 resident blocks reached **6.11 tokens/s** on a single request and **23.38 tokens/s** across four. These were three repeats with 128 input and 16 output tokens per request. The windowed vocabulary and smaller metadata preserved all 240 output IDs from the original placement. The transfer cost makes 7B a better interactive choice on this machine.

## Run it

Windows x64, Python 3.12, Rust with an MSVC linker and a CUDA-capable NVIDIA driver. The measured platform is Ampere SM86. The kernels compile at launch with NVRTC from the PyTorch environment. No local CUDA toolkit or hosted inference account is required.

If the model and environment are already staged on this PC, double-click **Torch GPU Inference.cmd** or run `.\tools\Start.ps1`. Otherwise, from the repository root in PowerShell, install the dependencies and fetch the desired public model once.

```powershell
.\tools\Setup.ps1 -Models 7b
.\tools\Start.ps1 -Model 7b
```

For a smaller first run, replace `7b` with `small`. The 7B and 0.5B downloads are about 5.6 GB and 1 GB respectively, plus dependencies. The script verifies the model files. The server binds to [127.0.0.1:8123](http://127.0.0.1:8123/). Stop it with Ctrl+C. Weights and benchmark datasets stay outside version control.

Run `.\tools\Start.ps1 -Check` to test the CUDA kernels and Rust allocator offline without loading any checkpoint. Add `-CacheKernels` to the check and to future launches to reuse locally compiled CUDA modules. For a Python installation set `TORCH_GPU_KERNEL_CACHE` to an absolute, trusted, private directory. A checksum detects accidental file corruption. Do not point this setting at untrusted files.

To [plan before loading weights](docs/PLACEMENT.md), run `.\tools\Start.ps1 -Model 14b -Plan -Fit -Context 512 -Pages 64`. Remove `-Plan` to serve with the selected placement. The planner respects your cache and context limits. It cannot predict how much memory other applications will need later.

For an offline audit of the recorded evidence, run `.\tools\Verify.ps1`. With the lab dependencies installed and the server stopped, add `-RequireCheckpoints` to exercise the GPU, Rust, Node and Python tests against both the 0.5B and 7B checkpoints.

With the 7B dashboard running, try `python examples/prefix_demo.py` from a second terminal. It streams three answers and reports exactly how many tokens were reused. In the [recorded demonstration](evidence/dashboard/prefix-demo.json), the second question reused 672 input tokens. Switching to a fresh tenant forced a cold read.

```powershell
$body = @{
    model = 'local'
    messages = @(@{ role = 'user'; content = 'Explain how a radix tree stores prefixes.' })
    max_tokens = 96
} | ConvertTo-Json -Depth 4
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8123/v1/chat/completions -ContentType application/json -Body $body
```

To reproduce the leading table, use the matched environment and the [four-way driver with prompt packing](docs/FOUR_WAY.md). The local HTTP path uses normal stop tokens, a queue and optional prefix reuse. It is a separate workload. The installed app uses the CUDA 12.8 build. For an existing environment, run from the checkout with `python -m torch_gpu serve --model <directory> --warm`. A single answer can be generated with `python -m torch_gpu generate --model <directory> "Explain grouped-query attention."`

| Workload | Flags for the Python entry point |
|---|---|
| Full checkpoint output head, FP32 prompt reductions | `--head fp16 --kv fp16 --prefill-math fp32` |
| [Greedy screening with a bound on every row](docs/BOUNDED_HEAD.md) | `--head bounded --kv fp16 --prefill-math fp32 --pack-prompts` |
| [Short outputs with a large declared limit](docs/RESERVATIONS.md) | `--reservation elastic` |
| [Lossless packing of AWQ scales and zero points](docs/COMPACT_LINEAR.md) | `--compact-metadata` |
| [Estimate future output from recent tenant history](docs/DEMAND.md) | `--reservation adaptive` |
| [Long 7B prompts without expanding KV sevenfold](docs/PROMPT_ATTENTION.md) | `--prompt-attention tiled` |
| [Stream Qwen2.5-14B-Instruct-AWQ](docs/LAYER_STREAMING.md) | `--resident-layers 24 --head gather --context 512 --pages 64 --batch 4 --pack-prompts` |
| [Fit 14B to the available memory](docs/PLACEMENT.md) | `--fit --context 512 --pages 64 --batch 4 --pack-prompts` |
| Fixed reduction order across shared prefixes on 7B | `--prefill-math stable` |
| Long documents | `--context 32768 --pages 2048 --batch 1 --kv int8` |
| [Fit 4,096 positions into an 88 MiB KV budget](docs/CACHE_BUDGET.md) | `--kv mixed --kv-mib 88` |
| Frequent switches between longer documents | `--host-mib 128 --host-mode adaptive` |
| Disjoint prompts submitted together | `--pack-prompts` |
| Greedy edits or repeated phrases | `--lookahead 7 --batch 8` |

Context includes prompt plus output. The pool is shared across requests. The 32,000-token test used 2,001 pages and a short answer. Reserve enough pages, RAM and VRAM for your own workload. Enabling every option simultaneously is not guaranteed to fit.

## Where to look

- [Runtime and cache design](docs/ENGINE.md) · [Rust ownership](docs/GPU_PAGES.md) · [CUDA attention](docs/GPU_ATTENTION.md)
- [Packed linear projections](docs/INT4.md) · [Prompt kernels](docs/PREFILL_LINEAR.md) · [Current FlashAttention 2 comparison](docs/FLASH_COMPARE.md) · [Historical kernels](docs/UPSTREAM_ATTENTION.md)
- [Local API](docs/HTTP.md) · [Dashboard guide](docs/DASHBOARD.md) · [Experiment plan](docs/EXPERIMENTS.md)
- [Original KV-Weave CPU work](KV_WEAVE.md) · [MIT license](LICENSE)

This is an independent single-GPU research engine for the tested Qwen2.5 configurations. It provides a limited OpenAI-style text API on localhost. Tenant IDs partition prefix lookup and are not authentication. The engine has no TLS, network isolation, autoscaling or distributed failover. Keep the service on a trusted machine.

The project was built with AI assistance from [KV-Weave](https://github.com/yafi-s/kv-weave/tree/f7a69064fb025952bc7133d4d9eabb2c92702632). The Rust prefix index remains part of the live GPU path. Model and dataset licenses are independent of the source license.
