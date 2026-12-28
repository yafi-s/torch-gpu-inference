# Which changes account for the throughput difference?

The fast configuration changes three things together. The earlier end-to-end comparisons do not tell us which change pays for which workload. This follow-up compares every combination inside one engine, including configurations that may be slower.

## Design fixed before timing

Use the direct driver from revision `d9309ad` in the same PyTorch 2.14.1+cu132 environment used in the [four-way study](FOUR_WAY.md), with the same RTX 3070, local Qwen2.5-7B-Instruct-AWQ weights, physical CPU exclusions, clock settings, packed prefill, 512-token chunk, 2,560-position cap, no speculative proposals or prefix reuse, 96 greedy tokens and 8 slots. Use the new validation offset index 10. These excerpts can overlap earlier validation material.

The three digits in a condition specify switch positions in this order.

| Digit | 0 | 1 |
|---|---|---|
| Output layer | Original FP16 weights on GPU | INT4 estimate with 64 original FP16 retries from pinned RAM |
| KV storage | FP16 | INT8 with rotated key-bias correction |
| Prompt projections | FP32 accumulation | 64-input FP16 partials accumulated into FP32 |

Use a separate process for each of the eight conditions. Shuffle the binary strings from lexicographic order with Python seed 1342. This yields 101, 110, 000, 111, 011, 100, 010, 001. Within each launch warm all five workload shapes, then run four measurements of each in alternating order. One launch per condition limits how well this can separate timing noise and machine drift. Keep interruptions and repeat the whole failed launch with the same parameters.

Report each condition's complete-output agreement with 000 and median paired throughput change. For each factor, hold the other two fixed and compute the ratio of total tokens/s with the switch on over the setting with it off. This gives four matched comparisons per input group. Report the median ratio within each shape and the counts of identical 96-token sequences across the edge pairs. Raw timings, IDs and all other pairings stay available. The rendered effect of a switch includes its memory placement and any scheduling consequences of changed service times. Exact output agreement measures reproducibility, without grading the response.

These are exploratory internal comparisons. No external engine participates in this follow-up. Do not use its separate timing samples to revise the Windows port's paired results.

## Additional quality check

After starting the serving sweep, we also chose to score all eight combinations against the same independent dense Transformers logits. The 000 and 111 endpoints were already known from the [confirmation](EXPERIMENTS.md#independent-confirmation). This regression and attribution exercise reuses that same sample. Use the application environment, the 64 confirmation windows with 256 predictions each, and score the full vocabulary in slices of 16 positions. Report perplexity change and argmax agreement for every combination. Also retain the 1,024 teacher-forced suffix results per configuration. No outcome in this sweep changes the defaults or the paired comparison protocol.

## Results on the 3070

The **vocabulary change** helped the short-input cases most. FP16 partials in the prompt kernel helped the longer inputs most. The INT8 cache used less space but was usually slower on this grid. These effects come from different pairs and should not be summed to predict the combined change.

| Switch with other two fixed | 1 × 128 | 1 × 512 | 1 × 2,048 | 4 × 512 | 8 × 128 | Faster groups | Same 96-token outputs |
|---|---:|---:|---:|---:|---:|---:|---:|
| INT4 head with 64 FP16 retries | +16.98% | +15.59% | +10.52% | +10.11% | +11.15% | 80/80 | 236/240 |
| Corrected INT8 KV | −2.43% | −0.87% | −2.50% | −1.07% | −1.81% | 3/80 | 139/240 |
| FP16 partials of 64 inputs | +1.09% | +4.16% | +12.01% | +10.74% | +6.63% | 80/80 | 189/240 |

Pooling the matched edges gave median changes of +11.35%, −1.88% and +6.63%, respectively. Switching only the output head on the FP16 cache and FP32 prompt control reproduced all 60 complete outputs. Across all settings the projection switch changed four outputs, all in the eight-request case. Repacking and reduction order are possible contributors. The test cannot attribute each individual divergence to one instruction.

INT8 KV reduced the 2,560-position tensor payload from 140.0 MiB to 72.1875 MiB, a **48.4% reduction** including scales. Its benefit on this device is capacity. All measured prompts already fit the FP16 cache. When there is space for FP16, the estimate-and-retry head plus short prompt partials and FP16 KV is worth testing. For a hard guarantee on the winning row of a specified dot-product implementation, see the separate [bounded greedy head](BOUNDED_HEAD.md).

## Speed and model fidelity by configuration

The speed column is the median paired throughput change over 20 groups versus 000. Identical refers to the 60 generated continuations of 96 tokens. Perplexity and top-token agreement are against the independent dense reconstruction on 16,384 teacher-forced positions from the other evaluation environment. Each profile ID links to its per-block results.

| ID | Rate vs 000 | Identical | Perplexity | Relative change | Top-token agreement |
|---|---:|---:|---:|---:|---:|
| [000](../evidence/factors/fidelity-000.json) | — | 60 / 60 | 13.8996 | −0.004% | 99.74% |
| [001](../evidence/factors/fidelity-001.json) | +6.37% | 55 / 60 | 13.9000 | −0.001% | 99.72% |
| [010](../evidence/factors/fidelity-010.json) | −2.35% | 38 / 60 | 13.8983 | −0.014% | 99.30% |
| [011](../evidence/factors/fidelity-011.json) | +4.39% | 32 / 60 | 13.8985 | −0.012% | 99.23% |
| [100](../evidence/factors/fidelity-100.json) | +10.86% | 60 / 60 | 13.9653 | +0.468% | 99.74% |
| [101](../evidence/factors/fidelity-101.json) | +19.79% | 56 / 60 | 13.9664 | +0.476% | 99.72% |
| [110](../evidence/factors/fidelity-110.json) | +8.84% | 38 / 60 | 13.9668 | +0.479% | 99.29% |
| [111](../evidence/factors/fidelity-111.json) | +18.84% | 33 / 60 | 13.9662 | +0.475% | 99.24% |

The output layer accounts for most of the small perplexity increase. Recomputing a shortlist can rescue the winning token without restoring the remaining probability distribution. Conversely, storing INT8 KV reduced exact continuation agreement while moving aggregate perplexity very little. Near ties and repeated conditioning make these metrics answer different questions.

The best median paired throughput in this internal experiment was 101, with FP16 KV, the refined head and short prompt partials. It generated 103.47 tokens/s for a single 128-token prompt and 610.82 tokens/s across eight 128-token prompts. It did not lead every workload. With four 512-token inputs, 111 returned 247.47 tokens/s versus 246.74 for 101. A single launch is not enough to resolve close differences. Without pressure, 101 is a useful starting point. With limited cache space, 111 remains the capacity-oriented default.

### Run a configuration

```powershell
.\tools\Start.ps1 -Model 7b -KV fp16 -Head refine -PrefillMath fp16_64 -PackPrompts
```

For the recorded timings use the [matched environment](MATCHED_STACK.md), a clean `d9309ad` checkout and the same token file as the other direct trials. The Windows launcher above uses the application environment. The comparison used the pretokenized direct driver.

```powershell
foreach ($code in '101','110','000','111','011','100','010','001') {
    $head = if ($code[0] -eq '1') { 'refine' } else { 'fp16' }
    $cache = if ($code[1] -eq '1') { 'int8' } else { 'fp16' }
    $math = if ($code[2] -eq '1') { 'fp16_64' } else { 'fp32' }
    & $vbPython -m bench.direct --engine torch --model $checkpoint --inputs "$work/validation-tokens.json" --run 10 --context 2560 --pack --head $head --kv $cache --math $math --out "$work/direct-7b-factor$code-torch-10.json"
    if ($LASTEXITCODE) { throw "Timing stopped in $code" }
}
```

For each quality run, supply the same three options to the [quality driver](../bench/quality.py) in the application environment. Use `--heads` in place of `--head`, plus `--measure-block 16 --teacher "$work/ref7"`. The reference directory comes from [the reproduction guide](REPRODUCE.md). All eight timing runs and all eight quality runs completed. Use the current checkout for the analysis. Run `python -m bench.factors` on the [recorded data](../evidence/factors) or supply `--root` with your own folder. The [summary](../evidence/factors/summary.json) includes each matched ratio and the number of packed prompts.
