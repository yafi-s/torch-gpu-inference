# Faster greedy generation with a controlled output layer

The original 7B speed profile changed the output head, the KV representation and the prompt arithmetic together. We wanted to isolate the output layer. In this follow-up the bounded and control arms differ at that projection and in where its weights live. All four arms use the same input token IDs.

[All recorded groups](../evidence/direct) · [Per-pair ratios and matching lengths](../evidence/direct/wave-summary.json) · [Startup records](../evidence/direct/wave-launches.json) · [Frozen plan](BOUNDED_HEAD.md) · [Analysis code](../bench/sweep.py)

## Results

The **bounded** arm matched all 240 complete 96-token outputs from the local precision control, while beating its throughput in every one of the 80 timed groups. The smallest median gain was 3.8%, with eight simultaneous requests. The largest was 10.8%, with a single short prompt. This is an empirical result on these inputs. The [numerical argument](BOUNDED_HEAD.md) applies only to selecting the winning token for a given hidden vector with the specified reduction.

| Batch × input | vLLM Windows | Precision control | Bounded | Speed | Bounded vs vLLM | Speed vs vLLM |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 128 | 88.28 | 87.25 | 96.61 | **100.68** | +9.5% | +14.1% |
| 1 × 512 | 79.41 | 78.35 | 85.99 | **93.86** | +8.2% | +18.2% |
| 1 × 2,048 | 55.04 | 52.46 | 55.73 | **63.44** | +1.1% | +15.2% |
| 4 × 512 | 218.86 | 201.87 | 213.55 | **245.92** | −2.3% | +12.2% |
| 8 × 128 | 536.84 | 512.62 | 531.91 | **602.89** | −0.9% | +12.3% |

Rates are medians of total output tokens divided by group wall time in seconds. This includes scheduling and prefill. Ratios use within-group pairs before taking the median, so they can differ from ratios of displayed values. The four software variants ran sequentially on one shared RTX 3070. No conclusion about Linux, multi-GPU operation or proprietary services follows from these results.

| Comparison against vLLM Windows | Faster groups | Same first token | Same full output | Maximum allocated tensors during trials |
|---|---:|---:|---:|---:|
| Precision control | 0 / 80 | 240 / 240 | 219 / 240 | 4,645 MiB |
| Bounded | 48 / 80 | 240 / 240 | 219 / 240 | 4,062 MiB |
| Speed | 80 / 80 | 238 / 240 | 141 / 240 | 3,743 MiB |

The baseline reached 5,650 MiB of allocated tensors. PyTorch counters exclude some GPU allocations and all pinned CPU memory. Peak device use, sampled during the entire process including load, was 6,251 MiB for vLLM, 5,551 for control, 4,889 for bounded and 4,541 for speed. Device readings include unrelated desktop allocations. The bounded and speed profiles both use 1,039.5 MiB of pinned host memory for the FP16 vocabulary. The three local profiles use a file-backed input embedding. The vLLM port keeps both dense vocabulary tensors on the GPU after loading.

## Separating response time from total throughput

Median time to first token in milliseconds. Each first figure uses all requests in the cell. For concurrent cases, the figure in parentheses is the median time until the **last request** in a group received its first token.

| Batch × input | vLLM Windows | Control | Bounded | Speed |
|---|---:|---:|---:|---:|
| 1 × 128 | 46.7 | 48.5 | 47.2 | 32.6 |
| 1 × 512 | 165.5 | 176.8 | 174.8 | 120.7 |
| 1 × 2,048 | 675.5 | 743.2 | 740.0 | 535.7 |
| 4 × 512 | 578.1 (674.6) | 485.1 (799.5) | 479.9 (787.3) | 352.2 (586.4) |
| 8 × 128 | 246.2 (343.0) | 225.1 (380.7) | 224.4 (376.3) | 161.5 (275.1) |

With 2,048 input tokens the bounded configuration delivered its first token about 64.5 ms later than the baseline. It completed the entire 96-token response slightly earlier. At four requests of 512 tokens it started the median request earlier but made the last one wait about 113 ms longer. Record both numbers before choosing a serving configuration.

The direct driver submits token IDs to each engine's own scheduler. Local timestamps follow greedy ID readback. vLLM timestamps use the first public engine step that returned the ID. The direct comparison excludes HTTP, detokenization and first-load compilation. A separate [loopback comparison](../evidence/paired-7b-tiled.json) includes those client costs other than startup.

## How we ran it

The driver and implementation were pinned at `5486920` before collecting this comparison. We used the [same installed Windows stack and verified loader](MATCHED_STACK.md), including [vLLM 0.36.0 from the community Windows port](https://github.com/SystemPanic/vllm-windows/releases/tag/v0.36.0), PyTorch 2.14.1+cu132, driver 621.01 and Python 3.12.10. The independent output-layer audit ran with the application environment, PyTorch 2.11.0+cu128. The two sets of measurements have separate denominators.

| Implementation | Prompt reductions | KV | Vocabulary |
|---|---|---|---|
| vLLM Windows | Marlin with TorchInductor | FP16 | Dense FP16 |
| Control | FP32 | FP16 | Dense FP16 |
| Bounded | FP32 | FP16 | INT8 screen and FP16 retry for every possible winner |
| Speed | 64-input FP16 partials, FP32 totals | Corrected INT8 | INT4 screen and a fixed 64 FP16 retries |

All runs use the same Qwen2.5-7B-Instruct-AWQ body, 2,560 maximum context, 8 slots, 512-token input chunks, ordinary greedy selection and no prefix reuse or drafts. The vLLM pool holds 2,880 positions. The local pool holds 2,560. The largest group occupies at most 2,432 including final output IDs. Local schedulers pack disjoint prompts and use full reservation. The vLLM port uses FlashAttention 2, Marlin and compiled decode graphs. The adapter changes checkpoint loading only. Its conversion and byte checks are in [the Windows setup notes](WINDOWS_COMPARISON.md).

Four independent launch rounds × four timed repeats × five shapes × four implementations yield **320 timed groups**. Each launch first warms all five shapes. The order of shapes reverses every repeat. Round 6 starts with vLLM, control, bounded and speed. Each next round moves the first arm to last. Each arm runs once at every launch position. This reduces order bias. The 16 comparisons per shape are repeated measurements on one device. They do not represent 16 independent machines. The validation excerpts may overlap one another or earlier studies.

During vLLM round 7 the host commit monitor stopped the process with 530 MiB remaining. The [partial record](../evidence/direct/incomplete/direct-7b-wave-vllm-7.json) contains four warmup groups and zero timed groups. All four warmup output arrays matched the fresh process that completed round 7. We waited for host headroom and repeated the same launch. The minimum recorded commit headroom across all **completed** launches was 894 MiB. The guard did not modify the system's pagefile or another process.

## Replication

Use the variables, re-sharded checkpoint and environment in [the matched comparison setup](MATCHED_STACK.md). Set `$work` to a fresh directory and place the verified validation token file there. Run from the pinned checkout.

```powershell
$arms = @('vllm','control','bounded','torch')
foreach ($round in 6..9) {
    foreach ($position in 0..3) {
        $arm = $arms[($round - 6 + $position) % 4]
        $extra = if ($arm -eq 'vllm') { @('--compiled','--pread','--tile-loader','--map-vocab') } else { @('--pack') }
        & $vbPython -m bench.direct --engine $arm --model $checkpoint --context 2560 --inputs "$work/validation-tokens.json" --run $round --out "$work/direct-7b-wave-$arm-$round.json" @extra
        if ($LASTEXITCODE) { throw "Stopped $arm in round $round" }
    }
}
```

Use the current checkout for aggregation. Run `python -m bench.sweep --root $work` on the new records or `python -m bench.sweep` to check the published data. The verification command compares the saved summary with all underlying group records and inspects the launch metadata.

## Release replay

After the placement planner, optional compact metadata and precision-specific kernel entry points were added, we reran the two faster profiles on the 60 timed requests from round 6 with the same options and software as this comparison. The runtime release candidate was `d9309ad`. It used the original default layouts for this replay. The port was not rerun here. These repeat measurements do not increase the sample size of the four-way experiment.

| Local arm | Same first ID | Same full continuation | Median ratio versus the earlier local run |
|---|---:|---:|---:|
| [Speed](../evidence/direct/direct-7b-release-torch-6.json) | 60/60 | 59/60 | 0.991× |
| [Bounded](../evidence/direct/direct-7b-release-bounded-6.json) | 60/60 | 60/60 | 1.007× |

The changed speed output was the last request of the last eight-request batch. It shared 47 tokens with the original. The number of packed prompts across the launch changed from 36 to 40. That difference is observable. It does not establish which scheduling or arithmetic change caused the divergence. The bounded run retained the same packing count. The matched four-way data above remain attributed to the measured revision.
