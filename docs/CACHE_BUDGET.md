# Which layers should keep eight bits?

With 4,096 positions available, the 7B model takes 115.5 MiB of INT8 KV or 59.5 MiB of INT4 KV. If the budget is 88 MiB, at most 14 of the 28 layers can keep eight bits. We measured how much the choice of those layers matters.

**Recommendation.** Keep INT8 for general use. If the cache has to fit a smaller budget, select `--kv mixed` and specify the limit in MiB. The supplied ranks preserved more of the reference model's top choices than the tested alternatives on both checkpoints. On 7B they did not beat the three random controls on perplexity.

## Reproduce an allocation

```powershell
.\tools\Start.ps1 -Model 7b -KV mixed -KvMiB 88 -Head fp16 -PrefillMath fp32
```

The equivalent Python flags are `--kv mixed --kv-mib 88 --pages 256 --page-size 16 --head fp16 --prefill-math fp32`. The setting limits KV tensor payload, including per-token scales. It is independent of model weights, graph memory, allocator overhead and the optional host archive. With no explicit byte limit, mixed mode uses four bits in half the layers. A budget below the all-INT4 footprint raises an error. Rounding down to whole layers means a profile can leave some of its budget unused.

The physical page ID comes from the same Rust lease for every layer. Two CUDA arenas store independent sets of layers. The engine transfers both regions into disjoint ranges of the optional host slab. A layer never changes precision inside a sequence or while another request can reuse cached data.

## Calibration and held-out results

The [plan](MIXED_PROTOCOL.md) predates calibration. Start from the all-INT8 distribution and lower a single layer to INT4. Measure the average KL divergence of the resulting next-token distribution from the starting distribution over eight validation blocks. Keep eight bits in the layers with the largest divergence. This is a simple ranking, so interactions between two or more demoted layers can defeat it.

Both models use the original FP16 vocabulary head. The 7B model uses FP32 prompt accumulation and the smaller model uses its dense reference path. The reference reconstructs each body projection from the same checkpoint. The 64 new test blocks exclude both the first 32 diagnostic blocks and the earlier 64 confirmation blocks. Each column below uses the same 16,384 next-token targets. Perplexity numbers cannot be compared with the other report's split directly.

| Allocation | 7B KV MiB | 7B perplexity | 7B agreement | 0.5B KV MiB | 0.5B perplexity | 0.5B agreement |
|---|---:|---:|---:|---:|---:|---:|
| INT8 throughout | 115.5 | 14.583 | 99.19% | 25.5 | 24.511 | 98.88% |
| Ranked, quarter at INT4 | 101.5 | 14.754 | 95.12% | 22.5 | 24.795 | 93.74% |
| **Ranked, half at INT4** | **87.5** | **14.861** | **92.44%** | **19.5** | **25.241** | **90.51%** |
| Alternating, half at INT4 | 87.5 | 14.966 | 91.00% | 19.5 | 26.292 | 86.69% |
| Random 11, half at INT4 | 87.5 | 14.735 | 91.15% | 19.5 | 25.570 | 88.51% |
| Random 23, half at INT4 | 87.5 | 14.779 | 90.84% | 19.5 | 25.561 | 88.78% |
| Random 37, half at INT4 | 87.5 | 14.839 | 90.74% | 19.5 | 26.143 | 87.30% |
| Ranked, three quarters at INT4 | 73.5 | 15.023 | 89.94% | 16.5 | 25.751 | 87.44% |
| INT4 throughout | 59.5 | 15.144 | 87.30% | 13.5 | 27.546 | 82.48% |

Compared with an alternating split at equal byte cost, the ranked 7B allocation reduced perplexity by 0.70% (paired 95% block interval 0.06% to 1.32%). On the smaller model the reduction was 4.00% (3.25% to 4.80%). The 7B ranked allocation had 0.86% higher perplexity than the random-11 allocation (paired interval +0.13% to +1.62%). Choosing layers for agreement and choosing them for next-token loss need not give the same result. The random controls have only three seeds.

[7B calibration](../evidence/layer-scores-7b.json) · [0.5B calibration](../evidence/layer-scores-small.json) · [7B trials](../evidence/layer-eval-7b.json) · [0.5B trials](../evidence/layer-eval-small.json)

At 7B, mean KL divergence from the reference was 0.0244 nats for ranked versus 0.0402 for alternating. On the smaller model the respective results were 0.0290 and 0.0637. The teacher-forced suffixes reuse 1,024 existing targets. On 0.5B the ranked half split lost to two random controls on those suffixes, despite its stronger full-block result.

## Run the study

Start with the environment, pinned test and validation files and fresh working directory in [REPRODUCE.md](REPRODUCE.md). Use separate output folders for the two checkpoints.

```powershell
& $py -m bench.precision calibrate --model $large --corpus $val --out "$work/divergence.json" --profile "$work/profile.json"
& $py -m bench.reference --model $large --corpus $test --dest "$work/teacher" --confirm --mixed --count 64
& $py -m bench.precision evaluate --model $large --teacher "$work/teacher" --profile "$work/profile.json" --out "$work/mixed.json"
```

An initial full-vocabulary 7B scoring process was stopped to preserve Windows commit headroom. The successful run scores slices of 32 target rows, aggregates by actual target count, and stages output weights in small blocks. The experiment retains every target. It makes no throughput claim.

The method is informed by earlier work on per-layer sensitivity, including [KVTuner](https://arxiv.org/abs/2502.04420) and [KVmix](https://arxiv.org/abs/2506.08018). This implementation uses a forward-only validation sweep. It does not reproduce those papers' optimization procedures or published numbers.
