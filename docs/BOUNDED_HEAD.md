# Greedy vocabulary screening with error bounds

The full Qwen2.5-7B vocabulary matrix has 152,064 rows of 3,584 FP16 numbers. Reading every row costs 1,039.5 MiB per model call. An approximate shortlist can reduce that cost, but the correct token may be outside any fixed shortlist. This experiment asks whether we can size the shortlist separately for every token while retaining a precise rule for when it is safe to discard a row.

## Contract

The bounded head serves **greedy requests only**. It uses an INT8 approximation to eliminate rows. All rows whose upper bound could still reach the highest lower bound are evaluated again using the original checkpoint weights. The goal is the same maximum FP16 score and the same smallest maximizing index as the **exhaustive reducer in this kernel** on the same FP16 hidden vector. This defines the rounding order. A dense PyTorch or external projection can use a different reduction and can choose another token near a tie.

The other returned scores include INT8 estimates. Never use them for perplexity, log probabilities, temperature sampling, top-p sampling or margins. The engine rejects nonzero sampling temperature and the model rejects the full-distribution prefill API. This check concerns a single output layer. Changing attention, prompt arithmetic or the rest of the network can still change the hidden state. No equivalence claim extends to those changes.

[CUDA implementation](../torch_gpu/kernels/bounded.cu) · [Python binding](../torch_gpu/bounded.py) · [Adversarial tests](../tests_gpu/test_bounded.py)

## Why the filter is conservative

For row $w_i$, construct $\tilde w_i$ from one signed byte per coefficient times a binary16 scale shared over 128 coefficients. The scale is stored after rounding. Its product with each signed integer in $[-127,127]$ is exactly representable in binary32. Compute norms using the actual reconstruction. For a finite binary16 input $x$, let $a_i$ be the computed approximate binary32 score, and $f_i$ the score from a full scan before final rounding.

$$
 |a_i-f_i| \leq \|x\|_2 \big[\|w_i-\tilde w_i\|_2 +
     2^{-15}(\|w_i\|_2+\|\tilde w_i\|_2)\big] = R_i.
$$

The first term is Cauchy–Schwarz. The second covers rounding in both dot products. For round-to-nearest binary32, the bound for a path with at most $k$ rounding stages is $\gamma_k=ku/(1-ku)$ times the sum of absolute products, with $u=2^{-24}$. This follows by expanding each product's multiplicative rounding factors along the sum tree. Apply Cauchy–Schwarz again to bound that sum. Even $k=256$ gives less than $2^{-15}$.

The screen processes 16 input components per lane per iteration. At most 16 stripe updates at width 8,192 follow short partial dot products, then five warp additions. The full reducer has at most 32 scalar product updates and eight reductions. Both paths are well below 256. All products and intermediate sums for finite FP16 inputs are in FP32 range. Nonzero values are multiples of powers of two no smaller than $2^{-48}$. The kernels use explicit rounding operations and are compiled without fast math.

- Directed rounding up is used for nonnegative squared terms, sums, square roots and radius products. Residual components are the larger operand minus the smaller, rounded upward.
- Round the endpoints $a_i-R_i$ down and $a_i+R_i$ up in FP32. Convert both to the final FP16 format using the same monotone rounding rule as the result. If an upper endpoint is **strictly below** the best lower endpoint, neither the full score nor the approximate score can reach the maximum.
- An equal endpoint survives, including ties caused by FP16 rounding. The retry list has space for every row, with no top-k cap. Invalid endpoints force an exact retry. The zero vector returns zeros without reading the source rows. Nonfinite inputs or final scores cause greedy selection to fail.
- The retry kernel and exhaustive control share the same dot product implementation. In the control, every row comes from a dense GPU tensor. In the serving path the GPU reads only candidate rows from mapped, pinned host slabs. No CPU decision, dynamic allocation based on candidate count or extra synchronization is required during graph replay.

## Frozen experiments

A validation-only pilot used 512 hidden states to select a scale group of 128 and screen tiles of one, two, four or eight vectors. The targeted end-to-end smoke test used one short English request. Before evaluating the test sample or comparing full-engine throughput, fix the following protocol.

1. Select 64 further windows of 257 tokens from the WikiText-2 raw test split, seed 184679. Exclude the 32 diagnostic windows and both earlier 64-window sets. Also exclude overlap with the eight 14B diagnostic windows. Keep the first 256 normalized hidden states of every window. Use 7B AWQ, FP16 KV and FP32 prompt accumulation. Collect hidden states separately from vocabulary scoring to bound memory. Store hashes and token indices, with local tensors outside the repository.
2. Evaluate all 152,064 rows for every state with the fixed-order exhaustive reducer. Count bound violations, changed winning IDs, changed winning scores, retained candidates and changes versus the unscreened INT8 score. Any out-of-range score or changed winner against this reducer fails the check. Separately count differences between the reducer and PyTorch FP16 linear. No equality requirement applies to PyTorch's reduction order.
3. Time captured graphs for the bounded and PyTorch FP16 heads on the same hidden states at batch 1, 2, 4 and 8. Alternate order, change the inputs on each trial and record all 64 paired CUDA event intervals per batch. Include filtering and FP16 retries. Exclude loading, warmup and host selection. Do not present this measurement as whole-engine throughput.
4. Re-run the [matched stack comparison](MATCHED_STACK.md) on the next four launch indices, 6 through 9, with packed prompts in all three local arms. The bounded arm retains FP16 KV and FP32 prompt arithmetic from the precision control. Use all five workloads and four timed groups per launch per workload, 96 greedy tokens per request. Rotate all four arms through all four launch positions, with the first order vLLM, control, bounded, speed. Use the same compiled Windows port, 2,560 context, weights, device and cache budgets as the preceding matched comparison. Only complete launches count. Retain and report aborted timed launches. Report all shapes, including losses, generated token agreement and per-group ratios versus both the control and the external baseline. This sample uses different offsets from the preceding experiment, drawn from the same finite validation corpus. Overlapping excerpts are possible.

## Output layer results

Using the frozen driver at `5486920`, the scan covered 16,384 final normalized hidden states and **2,491,416,576 row scores**. The full and screened paths returned the same winning ID and maximum FP16 score for all 16,384 positions. The uncorrected INT8 estimate would have changed the winner 134 times. The recorded interval checks reported zero violations. The audit also checked the graph result after every timed input change.

| Batch | PyTorch FP16 median | Bounded median | Median paired ratio | Faster pairs |
|---:|---:|---:|---:|---:|
| 1 | 2.312 ms | 1.212 ms | 1.918× | 64 / 64 |
| 2 | 2.329 ms | 1.220 ms | 1.907× | 64 / 64 |
| 4 | 2.339 ms | 1.359 ms | 1.719× | 64 / 64 |
| 8 | 2.348 ms | 1.745 ms | 1.341× | 64 / 64 |

In total the GPU fetched 122,017 original rows, around 0.0049% of all row comparisons. A typical position needed four rows. The mean was 7.45, the 95th percentile 22, the 99th percentile 48 and the maximum 303. A tie-heavy input could force all rows to survive. Sparse retry latency has no fixed upper advantage over a dense projection. At 528.45 MiB for the index and 1,039.5 MiB for the pinned source rows, this option spends more host memory to reduce the GPU read volume. The original checkpoint must remain available during initialization.

The fully dense PyTorch comparison used a batch of eight for the agreement check. It returned the same winning ID as the fixed-order reducer throughout these test blocks. In an earlier 512-position validation pilot the two dense reductions differed once. A reduction order can move a near tie even when every vocabulary weight is read. The exhaustive control intentionally shares its reduction code with the retry kernel. The independent dense PyTorch call helps expose errors common to both.

[Stored IDs, counts, diagnostics and raw event timings](../evidence/bounded-7b.json) · [Frozen protocol and harness](../bench/bounded.py). The archive stores counters for the interval check, not the billions of individual bounds. The full test requires rerunning the GPU audit. The offline verifier can reconstruct the ID comparisons, candidate distribution and timing statistics.

### Run the greedy profile

```powershell
.\tools\Start.ps1 -Model 7b -Head bounded -KV fp16 -PrefillMath fp32 -PackPrompts
```

Set temperature to zero. To replicate the head-only test, use the same checkout and public model for both commands. The intermediate activation file remains local. Use fresh paths.

```powershell
& $py -m bench.bounded collect --model $large --corpus $test --hidden "$work/hidden"
& $py -m bench.bounded audit --model $large --hidden "$work/hidden" --out "$work/bounded.json"
```

### Repeat audit

After extending the tests for tensor views, invalid endpoints and pinned-memory lifetime, we [replayed the full head audit](../evidence/bounded-repeat-7b.json) from revision `8d75c20`. The hidden-state digest, all candidate counts and all four sets of winning IDs were identical. For this run we additionally compared every surviving row's score against the exhaustive reducer. All 122,017 scores agreed. Median event time for a single input was 1.211 ms with bounds and 2.312 ms for the PyTorch dense call. This checks reproducibility on the same sample and machine.
