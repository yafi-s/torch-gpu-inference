# Follow-up with a compiled baseline

The initial measurements used the normal application environment and a separate Windows build of vLLM, both with graph replay at decode. A later pilot on the 0.5B model showed that enabling TorchInductor in the port is feasible and can change the comparison substantially. The local engine also gained a path to jointly process disjoint prompts. This follow-up is specified before timing those two configurations on fresh validation inputs. Use it as the stronger engine comparison.

- Same physical GPU, CPU exclusions, model weights, input token indices, greedy completion budget, cache policy and direct engine driver. The direct protocol describes the five workload shapes. No token proposal, prefix reuse or network requests.
- Both implementations use the same Python environment with PyTorch 2.14.1+cu132. vLLM 0.36.0 for Windows uses Marlin on AWQ, FlashAttention 2, TorchInductor compilation mode 3 and full decode CUDA graphs. The Torch engine uses compiled NVRTC kernels, CUDA decode graphs and packed disjoint prompts. The application remains installable without any vLLM packages.
- Fresh trials use run numbers 3, 4 and 5 to generate validation excerpts. There are four measured groups per shape, per launch, after one warmup per shape. Workloads reverse by repeat. Launch order rotates by round on 7B. The small model alternates the two implementations. The earlier round-0 compile and packing pilots are excluded.
- Report the same throughput, first-token, first-choice and all-96-token comparisons. Include losses, version constraints and the loading-only adapter. The earlier measurements remain available to explain why the baseline changed. These are measurements of specific Windows configurations, not rankings of deployments or families of inference engines.

The 7B compilation pilot crossed the host memory guard. Before collecting any 7B timed measurements for this follow-up, reduce both 7B context limits to 2,560 tokens. This is above the largest group footprint, 4 × (512 + 96) = 2,432 tokens. Reserve 160 MiB of KV in vLLM and 160 pages of 16 positions in Torch. Release transient blocks after loading and before warmup on both engines. The smaller model uses 4,096 positions. The earlier experiments keep their original settings.
## Results and revision history

The 7B speed profile led all 60 groups, with median paired throughput ratios of 1.137, 1.178, 1.154, 1.123 and 1.122 in the order given in the [direct protocol](DIRECT_PROTOCOL.md). The precision control trailed in all 60 groups. Its ratios ranged from 0.923 to 0.989. The control used FP32 accumulation for prompt projections with the original FP16 vocabulary weights and FP16 KV. The speed profile used FP16 partials of length 64, INT8 KV and a 4-bit vocabulary projection with 64 FP16 row retries. The original AWQ body weights are the same.

On the smaller model, 22 of 60 groups favored Torch. Median differences ranged from a loss of 5.4% at 1 × 2,048 to a gain of 3.2% at 8 × 128. The 1 × 512 cell differed by about 0.1%. This is a useful check on the comparison design. Earlier runs with compilation off gave a much larger advantage to Torch. The data do not separate compiler effects from changes to request packing, software versions, measurement round and inputs.

For 7B the measured source is `b257028` and for 0.5B it is `a678294`. These are pre-release revisions in this repository. The comparison on 7B used round 4, then 5, then 3 due to available host memory. Within each launch the order of engines follows the plan. Processes run separately, never at the same time.

An incomplete Torch round 5 reached the lab's memory stop threshold during a change in available Windows commit headroom. The lab monitor stopped that worker, and we restarted the whole process and its trials with the same inputs. [Interrupted record](../evidence/direct/incomplete/direct-7b-build7-torch-5.json). Only complete processes enter the summary. Earlier setup attempts stopped before collecting a complete workload matrix. The original records, including preparation failures, were retained locally. No system memory limits, clocks or power settings were changed.

The 7B driver used file-backed read-only vocabulary weights to limit transient host commitment. The loading-only vLLM adapter mapped the same bytes for copying to GPU. [An independent check](../evidence/direct/vocab-check.json) compared every element of these two FP16 tensors against the standard loader. The adapter also capped transient conversion memory by slicing AWQ columns as described in the [original guide](WINDOWS_COMPARISON.md). All vLLM measurements used the port's unmodified timed forward and sampling paths. Run configuration, launch logs and minimum observed host headroom are in the [large](../evidence/direct/matched-7b.json) and [small](../evidence/direct/matched-small.json) summaries.

## Rerun the stronger comparison

Prepare inputs using the original guide and run all three arms in the **same** Windows port environment. For 7B the model path refers to the byte-verified re-sharded checkpoint. The example assumes a fresh results directory. Use a separate checkout for these measurements to avoid accidental edits. Set the local processor-affinity mask for the test host before launching any workloads.

```powershell
$env:CUDA_PATH = Join-Path (Split-Path (Split-Path $vbPython)) 'Lib/site-packages/nvidia/cu13'
$env:TORCHDYNAMO_DISABLE = '0'
$env:TORCHINDUCTOR_COMPILE_THREADS = '1'
$env:MAX_JOBS = '1'
$env:PYTORCH_ALLOC_CONF = 'garbage_collection_threshold:0.65'
$env:VLLM_ENABLE_V1_MULTIPROCESSING = '0'
$env:VLLM_USE_FLASHINFER_SAMPLER = '0'
$env:VLLM_NO_USAGE_STATS = '1'
$env:DO_NOT_TRACK = '1'
$env:HF_HUB_OFFLINE = '1'
$orders = @(@('vllm','control','torch'),@('control','torch','vllm'),@('torch','vllm','control'))
foreach ($i in 4,5,3) {
    foreach ($name in $orders[$i-3]) {
        $extra = if ($name -eq 'vllm') { @('--compiled','--pread','--tile-loader','--map-vocab') } else { @('--pack') }
        & $vbPython -m bench.direct --engine $name --model $checkpoint --context 2560 --inputs "$work/validation-tokens.json" --run $i --out "$work/direct-7b-build7-$name-$i.json" @extra
        if ($LASTEXITCODE) { throw "Trial stopped" }
    }
}
& $vbPython -m bench.direct_stats --root $work --label 7b-build7 --start 3
```

The 0.5B comparison used the original checkpoint, 4,096 positions, alternating launch order across runs 3–5, FP16 for both arms, and no allocator threshold override. Omit the 7B control and use `--kv fp16 --pack` for the local engine. File labels are `small-build3`. The original and matched comparisons are both selectable in the [offline explorer](../artifacts/benchmarks.html).

These measurements cannot establish performance on a different GPU, under a higher memory limit or in a production deployment. The text-generation quality check uses other samples and a different reference code path.

## Capacity, timing and repeatability

The context cap is shared across implementations, but pool sizes differ. vLLM reported 2,880 physical positions for 7B and 8,192 for 0.5B. The local runner had 2,560 and 4,096 respectively. The largest batch fit both, and neither path reused the prompt. The vLLM 512-token budget is an aggregate scheduler-step limit. Torch processes up to 512 prompt tokens in addition to current decoders.

The driver measures time from the beginning of group submission to the return of the last ID. For first-token latency, Torch timestamps the point after token selection while vLLM timestamps the first public step returning token IDs. These are engine-side timings. A client will also pay for tokenization, queue handoff, decoding text, transport and presentation.

The first 7B attempt at round 5 ended before all groups were complete. The nine recorded timed groups cover 22 requests. All 22 outputs matched the replacement run. The median ratio of the interrupted measurements to the replacement was 0.997. These nine groups were **excluded** from headline estimates to keep the design balanced.

A separate [7B replay](../evidence/direct/direct-7b-audit-torch-4.json) on revision b33eeff reran round 4 after changing the sampler and the weight staging path. It matched 60 of 60 first tokens and 58 of 60 complete outputs. The two divergences were in the last request of an eight-request group, after 13 and 41 common tokens. The number of packed prompts also changed. Neither difference alone identifies a cause. The median paired throughput ratio against the measured local run was 0.981. The [0.5B replay](../evidence/direct/direct-small-audit-torch-4.json) matched all 60 outputs and measured a ratio of 1.009. Neither replay adds observations to the paired race.

Use the current aggregation script after collecting with a pinned revision. On the small model omit the context argument when using the original a678294 driver. Run `python -m bench.direct_stats --label small-build3 --engines vllm torch --start 3` to inspect that follow-up. For 7B the current default is `python -m bench.direct_stats --label 7b-build7 --start 3`.
