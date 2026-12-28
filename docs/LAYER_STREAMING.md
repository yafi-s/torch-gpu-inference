# A 14B checkpoint on the 8 GiB card

The 7B AWQ model is the recommended interactive option. The same engine also runs the [Qwen2.5-14B-Instruct-AWQ checkpoint](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct-AWQ/tree/539535859b135b0244c91f3e59816150c8056698) with only part of its projections permanently in GPU memory. The larger model is useful for local experiments where a slower answer is acceptable.

## Launch

The downloader checks all three published shard hashes. Skip setup on an existing installation with this model.

```powershell
.\tools\Setup.ps1 -Models 14b
.\tools\Start.ps1 -Model 14b -ResidentLayers 24 -Pages 64 -Context 512 -Slots 4 -PackPrompts
```

This starts a four-slot, 1,024-position shared pool with a 512-token limit per request. Leave room for the prompt when choosing an output cap. The CLI uses `--resident-layers 24 --head gather --kv int8 --pages 64 --context 512 --batch 4 --pack-prompts`. The application defaults to 24 resident 14B blocks even if the flag is omitted. The 7B and 0.5B defaults keep all body projections resident.

Each extra resident 14B block trades roughly 139.45 MiB of GPU space for one fewer upload on most passes. When at most two layers are streamed, their weights can stay in the staging slots between calls. Leave headroom for activation buffers, the output head, the CUDA context, the allocator, other programs and the desktop. The separate mixed-layer profiles are calibrated only for 0.5B and 7B. The 7B stable arithmetic mode is specific to that architecture.

## Where the bytes go

The runtime does all model projection arithmetic on the RTX 3070. During loading, it repacks the model's existing AWQ nibbles, scales and zero points for the CUDA kernels. In this study, 24 of 48 projection blocks remain on the GPU. The other 24 occupy a temporary, file-backed 3,509,452,800-byte map. This map stores public weights only. It does not contain user requests, generated answers or KV entries. The operating system may keep its contents in the file cache. Physical disk traffic depends on available RAM.

Two 139.45 MiB pinned host buffers feed two device buffers on a dedicated CUDA stream. A transfer event protects each host bank from premature reuse. A compute event protects each device bank from a write while the previous layer still reads it. Layer numbers are checked on acquisition. The mapped file closes on unload. The runtime checks for scratch space for its packed layers plus 1 GiB. Select a writable local folder with `--scratch`. The launcher uses its data directory.

The output projection uses a 4-bit first pass, then fetches the top 64 FP16 rows from a read-only view of the checkpoint. This keeps the entire vocabulary out of pinned memory. The remaining tail is approximate and a better-scoring row could fall outside that shortlist. This path uses host synchronization. CUDA graph replay is disabled during layer streaming. With a resident model body, the updated runner can capture through shortlist selection and finish the row lookup after replay. The cache remains on the GPU.

## What was measured

For the later comparison with a compact body and a windowed vocabulary, see [the placement study](PLACEMENT.md). Those options trade memory in different parts of the network. The initial results below use a fully resident 4-bit vocabulary and two streaming slots for the body.

Source revision `da13745`, PyTorch 2.11.0+cu128, Windows, RTX 3070. Once loaded, each trial processes 128 prompt tokens per request and generates exactly 16 new tokens without prefix hits. FIFO with packing, 64 pages of 16 tokens, INT8 KV, 512 maximum context and greedy continuation. Times include prefill and scheduling. The throughput column adds all output tokens in the group. Three repeats use the same synthetic text offsets. The batch-four prompts partially overlap in content, with sharing disabled.

| Concurrent requests | First token, median | Total tokens/s, median | Decode tokens/s, aggregate median | Peak allocated tensors |
|---:|---:|---:|---:|---:|
| 1 | 383 ms | 2.72 | 2.74 | 4,178 MiB |
| 4 | 488 ms | 10.67 | 10.87 | 4,226 MiB |

The measured 14B checkpoint took 11.88 seconds to initialize. The 4,021.8 MiB GPU weight payload includes both device slots. The cache payload was 99 MiB. Allocator figures exclude other processes and some driver memory. Every timed group uploaded **52.29 GiB** of projections, whether one or four answers were generated. This explains why batching matters here. The counters describe issued copies and do not measure physical PCIe link utilization.

We first compared the smaller 7B checkpoint with every block resident against the same model with five blocks streamed. Both used the same gathered head, disabled graphs and identical arithmetic. All seven logit tensor digests in two passes, four chat outputs and all 160 fixed-budget generated token IDs matched exactly. Single-request throughput fell from 69.92 to 13.64 tokens/s. Neither of these paths is the normal 7B speed profile. The actual 14B run also reproduced all seven logit tensor digests across two passes. An exhaustive resident 14B engine run was not attempted under the shared Windows memory budget.

A separate layer-at-a-time Transformers reference used the same 14B AWQ checkpoint unpacked into FP16, the original FP16 head and dense SDPA. On eight WikiText-2 diagnostic blocks of 128 positions, 1,017 of 1,024 top choices matched. Perplexity was 20.2866 against 20.1493, a relative increase of 0.682%. The last eight positions of each block were also replayed through single-token decoding and all 64 matched. This small test checks implementation fidelity. It cannot establish broad 14B model quality or equivalence of free-running answers.

[14B runs and per-block losses](../evidence/staging-14b.json) · [Resident 7B](../evidence/resident-7b.json) · [Staged 7B](../evidence/staged-7b.json) · [Implementation](../torch_gpu/layer_stream.py) · [Driver](../bench/staging.py)

## Reproduce

In a fresh working directory, set the two checkpoint paths, the WikiText-2 raw test parquet and a scratch folder on a local disk. See the [environment guide](REPRODUCE.md).

```powershell
& $py -m bench.staging --model $large --scratch $work --repeats 2 --out "$work/resident.json"
& $py -m bench.staging --model $large --scratch $work --resident 23 --repeats 2 --compare "$work/resident.json" --out "$work/staged.json"
& $py -m bench.reference --model $fourteen --corpus $test --count 8 --length 128 --dest "$work/teacher14"
& $py -m bench.staging --model $fourteen --scratch $work --resident 24 --teacher "$work/teacher14" --out "$work/14b.json"
```
