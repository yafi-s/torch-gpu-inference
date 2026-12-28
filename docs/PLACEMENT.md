# Plan a run before allocating the weights

The exact footprint of the GPU tensors depends on more than the number of model parameters. The engine can read the local model configuration, count the weights, scale words, cache entries, rotary table, transfer slots and host buffers, then compare those counts with a snapshot of free GPU memory and Windows commit headroom.

```powershell
.\tools\Start.ps1 -Model 7b -Plan
.\tools\Start.ps1 -Model 14b -Plan -Fit -Context 512 -Pages 64 -Slots 4
.\tools\Start.ps1 -Model 14b -Fit -Context 512 -Pages 64 -Slots 4 -PackPrompts
```

The Python equivalents use `python -m torch_gpu plan --model <folder>`, adding `--fit` to choose a placement, or use `--fit` on `serve` and `generate`. Plan mode opens a CUDA context without loading the checkpoint tensors. The values in its JSON report are bytes. Fitting is opt-in. The automatic policy keeps the requested context, KV format, number of pages, precision settings and output cap. It never shortens a request to fit the GPU.

## Reading the estimate

- **GPU payload** counts persistent device weights, KV storage including scales, and the rotary table. The body projection count comes from the actual matrix shapes. Two active staging slots are included when needed. Request metadata, temporary allocations, CUDA code, graph pools and other applications have separate memory requirements.
- **Pinned** counts the logical contents of host transfer slots, mapped output weights and any host cache. The PyTorch pinned allocator can reserve larger size classes internally.
- **Scratch file** counts the packed weights in temporary file-backed storage. Allow at least one additional GiB of free disk. The input checkpoint is separate and must remain available for the entire run.
- **Per-pass upload** counts issued bulk copies of staged body projections and output windows. It excludes selected embedding and retry rows, ordinary input data, context transfers and initial packing. It is a placement heuristic, not a measured PCIe bandwidth figure.

The planner sets aside 512 MiB on the device, with extra allowance for the original repeated-KV attention path. On Windows it includes the potential commit charge for device allocations and leaves another 1,024 MiB for the host. These choices are operating margins for this implementation. They cannot guarantee enough memory under changes in other processes. Compare the actual startup report to the estimate. For a fitted launch the runtime checks the measured tensor payloads before serving requests.

For the supplied AWQ checkpoints, fitting uses [losslessly packed metadata](COMPACT_LINEAR.md). With automatic head selection, it compares the mapped 64-row refinement, host lookup and windowed projection. It minimizes estimated bulk bytes per forward pass among the placements that meet the budgets. When costs tie it prefers mapped refinement, then row lookup, then windowed scoring, with more resident blocks preferred within each choice. To preserve the bounded greedy selection rule use `-Head bounded` explicitly. Do not combine a fixed resident count with automatic fitting.

## Where the vocabulary goes

The model has two different ways of keeping the original FP16 vocabulary rows off the GPU. The mapped path pins a copy or registers a read-only checkpoint view. The gathered path pulls candidate IDs back to the CPU, then uploads the 64 selected rows. For a fully resident transformer body a CUDA graph can run the model through shortlist selection. The remaining CPU step stays outside graph replay.

A **windowed** head reduces GPU weight residency further. The checkpoint's FP16 output matrix is quantized once into temporary, file-backed, group-128 INT4 data. Each forward pass sends 3,072 vocabulary rows at a time through two alternating host and device slots. CUDA events protect both sides during reuse. Each window uses the same reduction tree as the full-width 4-bit vocabulary. The global shortlist is chosen only after every row has a score. The selected rows are rescored from the original checkpoint. Like ordinary refinement, the rest of the distribution is still approximate.

The 14B output weights alone require 394.45 MiB in the packed format. Two staging slots occupy 15.94 MiB on the device plus the same payload in pinned host memory. This saves VRAM by sending the entire packed output matrix over the host link on every forward pass. On 7B, keeping that matrix resident was considerably faster. Streaming the vocabulary is a capacity option for a constrained card.

[Planner](../torch_gpu/capacity.py) · [Windowed head](../torch_gpu/windowed.py) · [Projection tests](../tests_gpu/test_windowed.py) · [Payload tests](../tests_gpu/test_capacity.py) · [Larger-model study](LAYER_STREAMING.md)

## Hardware checks

In separate plan-only runs on this PC, the fitter chose all 24 dense blocks for 0.5B, all 28 AWQ blocks for 7B, and 32 of 48 AWQ blocks with a gathered vocabulary for 14B. When we later launched the models, the host had more commit space. The actual 14B fit chose 40 resident blocks and the windowed head. All three models returned “Paris” for the capital of France. This checks that each configuration starts and produces an answer. The runtime compared predicted and actual GPU tensor sizes for every fitted launch. See [plans and startup reports](../evidence/fitted.json).

With Qwen2.5-14B-Instruct-AWQ, using a smaller output-weight buffer leaves more room for the much larger body. The table combines the [original layer study](LAYER_STREAMING.md) with three subsequent placements. Every timed group used 128 input tokens and 16 output tokens per request, same prompt hashes, greedy decoding and no prefix reuse. Rates are medians of three repeats and include prefill. Peak tensors are the largest measured PyTorch allocation in any timed trial. Bulk uploads count the body and packed vocabulary bytes issued by the engine per group. The measurements come from separate processes and revisions. They vary block placement, metadata storage and vocabulary handling together.

| Resident 14B layers | Vocabulary | GPU weight payload | Peak tensors | Bulk uploads | 1 request | 4 requests |
|---|---|---:|---:|---:|---:|---:|
| [24 / 48](../evidence/staging-14b.json) | Gathered | 4,022 MiB | 4,226 MiB | 52.29 GiB | 2.72 tok/s | 10.67 tok/s |
| [32 / 48](../evidence/window-14b-32.json) | Windowed | 4,654 MiB | 4,844 MiB | 40.26 GiB | 3.72 tok/s | 13.98 tok/s |
| [36 / 48](../evidence/window-14b-36.json) | Windowed | 5,200 MiB | 5,392 MiB | 31.73 GiB | 4.68 tok/s | 17.77 tok/s |
| [40 / 48](../evidence/window-14b-40.json) | Windowed | 5,745 MiB | 5,941 MiB | 23.21 GiB | 6.11 tok/s | 23.38 tok/s |

All three windowed placements matched every repeated logit digest, all four chat outputs, and all 240 fixed-budget output IDs of the original implementation. The 32-layer run also reproduced the original per-block results for all 1,024 teacher-forced targets and 64 replayed targets, including their scores. The same comparison on 7B matched all 160 fixed-budget IDs across both [gathered graph replay](../evidence/gather-7b-confirm.json) and [windowed graph replay](../evidence/window-7b-confirm.json). These particular experiments measured only two repeats of each 7B workload.

The memory guard stopped two earlier attempts to keep 40 and 38 ordinary blocks resident with the gathered head. The first had completed only the single-stream portion. The other stopped before scoring. Both were excluded. We then reduced the resident weight payload with the compact metadata and windowed head. The 36- and 40-layer configurations need substantially more free memory than the 24-block default. Use the plan check on the actual machine before selecting fixed counts.

### Reproduce the 14B placement checks

Use the paths and reference from [the first 14B study](LAYER_STREAMING.md). The original run is the source for the comparison digests. Each rerun requires a new destination.

```powershell
& $py -m bench.staging --model $fourteen --scratch $work --head windowed --resident 32 --teacher "$work/teacher14" --compare evidence/staging-14b.json --out "$work/window32.json"
& $py -m bench.staging --model $fourteen --scratch $work --head windowed --resident 36 --compare evidence/staging-14b.json --out "$work/window36.json"
& $py -m bench.staging --model $fourteen --scratch $work --head windowed --resident 40 --compare evidence/staging-14b.json --out "$work/window40.json"
```
