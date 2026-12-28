# Tiled prompt attention on a long prefix

Qwen2.5-7B has 28 query heads but only four sets of keys and values. The original single-sequence prompt path repeats the KV data seven times and constructs a causal mask for the suffix. The optional CUDA path reads the four KV heads directly after the normal gather. It can avoid both the repeated tensors and the explicit suffix mask.

Select `--prompt-attention tiled` or `-PromptAttention tiled` on the Windows launcher. The compatibility path is `sdpa`. This option changes single-sequence prefill on the tested 7B architecture only. Packed groups and single-token decoding still use the paged kernel. Fixed-order stable mode already uses its own paged prefill. It cannot use this option at the same time. The published [four-way comparison](FOUR_WAY.md) used the compatibility path.

## Implementation

A thread block handles 64 rows of a single query head. The head index divided by seven selects the KV head. Four warps hold the output accumulators in FP32. Shared memory alternates asynchronous loads of 64 keys and 64 values. Tensor-core dot products and a running softmax avoid materializing the full attention matrix. The last query in a suffix sees all keys. Earlier rows see only keys at or before their absolute logical position. Unused columns in a partial tile are masked.

For a prefix of at least 4,096 total tokens and at most 256 new rows, the kernel partitions the key range across several blocks, then merges the partial softmax numerators and denominators in FP32. This costs at most 7.22 MiB of extra space. Larger query tiles already supply enough work to use the GPU effectively and write only the output tensor. The page gather is still a separate pass.

[Kernel](../torch_gpu/kernels/prompt_attention.cu) · [Operator](../torch_gpu/prompt_attention.py) · [Tests](../tests_gpu/test_prompt_attention.py) · [Microbenchmark](../bench/prompt_attention.py)

## Synthetic operator results

The [regular sweep](../evidence/prompt-attention-7b.json) covers 18 shapes, with five warmups and 11 CUDA event samples averaging two calls each. The [tail sweep](../evidence/prompt-attention-tails.json) adds 28 shapes with uneven lengths. These inputs are synthetic FP16 tensors. Timers use the warm allocator and exclude KV gather. The incremental PyTorch peak includes the returned tensor. The reference uses FP32 attention at sampled query rows with TF32 disabled. The tests also check every row on smaller examples and graph replay with changing masking requirements.

| New queries at length 32,768 | Repeated KV + SDPA | Tiled CUDA | Peak with SDPA | Peak with tiles |
|---:|---:|---:|---:|---:|
| 128 | 5.78 ms | 1.45 ms | 461.1 MiB | 8.1 MiB |
| 256 | 8.05 ms | 2.84 ms | 474.3 MiB | 9.0 MiB |
| 512 | 12.69 ms | 5.59 ms | 499.8 MiB | 3.5 MiB |

## Paired model protocol

After inspecting the operator timing results and before running the full network with this kernel, specify the following comparison. Use the same 7B AWQ weights for both paths, a 2,001-page corrected INT8 cache, prompt projection partials of length 64, 512-token chunks, one live request and at most 16 new greedy tokens. For Windows commit headroom, both arms use the file-backed `gather` vocabulary head and no graph capture. Do not compare absolute throughput directly to the separate serving experiment.

Replay the same synthetic warehouse labels at 10%, 50% and 90% depth at 512, 4,096, 8,192, 16,384 and 32,000 tokens. Alternate order by case. Warm each path outside timing and drop unused allocator blocks before each submission. Use fresh page ownership with no prefix hits. Save completed pairs atomically and preserve interruptions. Measure time to the first token, full answer, ID equality, actual tiled layer calls, retries and peak allocated bytes. Check the original 16,384-token WikiText confirmation sample again with the tiled path and the regular INT8 speed profile. The reused text and retrieval prompts make these regression checks, not new held-out experiments.

## Paired model results

All 30 answers were exact. Both arms produced identical generated IDs on all 15 pairs. The telemetry recorded one tiled call per layer per prompt chunk, zero tiled calls on the control path and no precision retries. Peak allocations include the model, the cache and the active workspace. The allocator can hold more reserved memory. The median of the paired latency ratios can differ from the ratio of medians.

| Prompt length | SDPA first token | Tiled first token | Paired speedup | Peak SDPA | Peak tiled |
|---:|---:|---:|---:|---:|---:|
| 512 | 120.5 ms | 118.7 ms | 1.017× | 4,575 MiB | 4,576 MiB |
| 4,096 | 1,141.1 ms | 1,024.7 ms | 1.113× | 4,591 MiB | 4,584 MiB |
| 8,192 | 2,666.3 ms | 2,227.8 ms | 1.195× | 4,663 MiB | 4,591 MiB |
| 16,384 | 6,859.6 ms | 5,154.2 ms | 1.334× | 4,802 MiB | 4,607 MiB |
| 32,000 | 19,302.3 ms | 12,701.5 ms | 1.516× | 5,069 MiB | 4,636 MiB |

At 32,000 tokens, median first-token time dropped by **6.60 seconds**, or 34.2%. The end-to-end benefit is smaller than the operator improvement because projection, gathering, final scoring, selection and scheduling continue to consume time. The [earlier 19.22-second result](../evidence/retrieval-7b-v2.json) used a different output head and enabled graph replay. For this comparison use the matched 19.30-second baseline above.

In a separate [quality regression](../evidence/tiled-quality-7b.json), the speed profile with tiled attention matched the dense reference's highest logit on 99.22% of the same 16,384 positions. Perplexity was 13.9700 versus 13.9002 for the reference, a relative change of +0.502% with a paired 95% interval of +0.315% to +0.686%. The [earlier default](../evidence/confirm-7b-speed.json) produced 13.9662 and 99.24% agreement. Close aggregate scores do not imply identical text. This regression registered the FP16 rows directly from the checkpoint and scored the log probabilities in 16-row slices to limit temporary allocations. It used all 1,792 tiled prompt calls and 256 decode graph replays.

We kept all complete pairs when the Windows guard stopped a process. Three attempts ended during the first 32,000-token pair. One attempted a more aggressive PyTorch cache reclamation threshold. No partial pair or measurement from that threshold change was used. The three complete 32,000-token pairs were collected with the original allocator settings when more host commit was available. The first and third attempts had recorded the first SDPA answer, SILVER, in 19.138 and 19.108 seconds. The complete paired control time for that case was 19.167 seconds.

[Driver](../bench/long_prompt.py) · [All 15 pairs](../evidence/long-prompt) · [Reproduction environment](REPRODUCE.md)

```powershell
& $py -m bench.long_prompt --model $large --out "$work/long-prompt"
& $py -m bench.prompt_attention --batch 128 256 512 --length 512 2048 4096 8192 16384 32768 --warmup 5 --repeats 11 --inner 2 --output "$work/attention.json"
```
