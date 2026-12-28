# Layer sensitivity experiment

The fast cache has two useful endpoints. INT8 retained 99.24% next-token agreement on 7B. INT4 reduced its cache size substantially but kept 87.18% agreement. These results motivated this experiment. The confirmation data for those results are excluded from the new evaluation.

## Question

Under a fixed cache byte budget, does allocating more bits to sensitive layers improve predictive fidelity compared with evenly spaced layers or randomly chosen layers at exactly the same byte cost?

## Method fixed before running

1. Use the pinned Qwen2.5-7B-Instruct-AWQ and Qwen2.5-0.5B-Instruct models. Use original FP16 vocabulary scores and FP32 prompt accumulation for calibration, with the rotated key offsets removed. Select eight fixed validation windows of 256 targets each. The distribution with all layers in INT8 is the calibration baseline.
2. For each layer, demote its keys and values together to INT4, independently of the other layers. Estimate the mean next-token KL divergence from the INT8 distribution. Store per-window divergence. The least-sensitive layers get four bits first. This is an additive heuristic, not a guarantee that layers' errors are independent.
3. At startup, compute physical storage including all K and V scales. Pick the highest number of INT8 layers that fits the budget and keep the allocation fixed for the lifetime of the cache. Do not resize a live prefix. The same physical block ID covers every layer. Use the existing per-format CUDA kernels.
4. Compare all INT8, all INT4, a 50/50 layer split by sensitivity, an alternating split, and three random equal-size splits (seeds 11, 23 and 37). Include a quarter and three-quarters demoted by sensitivity as tradeoff points. Compare centered cache formats under the same output head and prefill arithmetic within each model. Avoid selecting a winner from the random controls.
5. Reserve 64 new WikiText-2 test windows by excluding the original 32 blocks and the earlier 64 confirmation blocks, then drawing without replacement with seed 846317. Primary result is per-window next-token loss paired to the alternating equal-cost allocation. Also report perplexity, teacher agreement and KL divergence. Compute uncertainty by resampling whole blocks. Measure differences on actual decoded suffixes as a secondary check.

Only the validation split is used for ranking. This project does not claim that per-layer precision allocation is new. The experiment targets this model, page layout and hardware.
