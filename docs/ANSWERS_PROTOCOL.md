# Does the faster profile change useful answers?

The direct experiments tracked free-running equality. A different continuation can still reach the same answer. To measure this distinction, compare the two local 7B profiles on every question in the public [GSM8K main test set](https://huggingface.co/datasets/openai/gsm8k). The [original project](https://github.com/openai/grade-school-math) describes the benchmark.

## Fixed evaluation

- Use the same Qwen2.5-7B-Instruct-AWQ weights and the installed local Windows environment, with no remote calls. Keep the model's instruction template. Use a zero-shot request with a fixed system instruction to end with a numeric answer after four hash marks. No examples, retries, external calculator, tools, temperature sampling, stop hints from a reference or answer-dependent request scheduling.
- **Precision control** uses FP16 KV, original vocabulary head and FP32 prompt accumulation. **Speed** uses corrected INT8 KV, the 64-row head refinement and segmented FP16 prompt accumulation with 64 inputs per segment. These are local engine profiles. This is not a task-accuracy measurement for vLLM.
- Decode greedily, no drafting, no prefix sharing, FIFO, up to 8 live requests, packed disjoint prompts, 512 maximum output tokens. Process the original 1,319 test items in order with fixed block boundaries every 32 items. A stopped worker may restart the incomplete block. Only committed blocks count. A separate small train-split run may check the harness before test decoding.
- The **primary** answer check requires normal stopping and a final line with `####` and a signed number. Whitespace, thousands separators and a leading currency sign are accepted. Compare as exact decimals. Missing markers, malformed answers and truncated responses count as failures. Report how many. No manual regrading.
- Report correct counts, both-correct and both-wrong counts, wins and losses for speed, equal extracted answers and exact continuation identity. The primary contrast is speed minus control in percentage points over all 1,319 items. A paired bootstrap with seed 774913 and 10,000 resamples estimates a two-sided percentile 95% interval. This describes variation over questions, not model seeds. Only describe the speed profile as within two points of control on this task if the lower limit is strictly above −2.0 points.
- The data are public and may have appeared in model training. This is an operational comparison of two runtime profiles. Do not compare the percentages to published leaderboard scores with different templates, answer extraction or reasoning budgets. Record numeric answers, tags, token counts and digests only. No raw benchmark items or generated solutions are redistributed.

## Data

After the 32-item training-only smoke test and before generating any test answers, we added a secondary diagnostic. Six control and seven speed responses missed the strict format in that pilot. For the diagnostic only, score the last signed decimal number on the last nonempty line, with the same normal-stop requirement. Thousands separators are allowed. This can misinterpret units, multiple numbers, fractions or an unrelated final number. The prompt, strict primary score, extraction rule and model settings remain fixed.

[openai/gsm8k revision 740312add88f781978c0658806c59bc2815b9866](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main) · MIT license. File digests are checked by the driver. The only question metadata inspected before freezing was the total size, length budget and whether reference answers use numeric syntax.

## Results

Both runs used the clean `8e91241` checkout with PyTorch 2.11.0+cu128 on the RTX 3070. The strict paired difference exceeded the predeclared lower bound of −2 percentage points. The interval also includes zero. The study supports the two-point tolerance for this task, while leaving the direction of the difference uncertain.

| Scoring rule | Precision control | Speed | Speed minus control, points | Paired 95% interval |
|---|---:|---:|---:|---:|
| Required final line | 966 / 1,319 (73.24%) | 973 / 1,319 (73.77%) | +0.53 | [−0.61, +1.67] |
| Last number, secondary | 1,157 / 1,319 (87.72%) | 1,165 / 1,319 (88.32%) | +0.61 | [−0.15, +1.36] |

| Outcome | Strict | Secondary |
|---|---:|---:|
| Both correct | 939 | 1,147 |
| Only speed correct | 34 | 18 |
| Only control correct | 27 | 10 |
| Both wrong or unparseable | 319 | 144 |
| Same parsed number, including matching errors | 1,047 | 1,276 |
| Same generated token sequence | 932 | 932 |

Each arm produced 216 responses that failed the primary syntax check. The last-number rule found no number in two control replies and one speed reply. No answer hit the token cap. No prompt chunk needed an FP32 retry. The speed path generated 192,838 tokens and the control 193,683. A host-memory precaution interrupted speed generation after 13 completed blocks. These blocks stayed unchanged. The resumed process started with item 416 (zero-based). Block times exclude the restart, model loading and thermal pauses, so this study should not be used as a latency comparison.

The [summary](../evidence/answers/summary.json) and [84 ordered block files](../evidence/answers) let a reviewer recompute all paired results from the numeric records. The token hashes let a fresh generation run check exact identity. The hashes do not let the reader independently re-extract answers from the generated text. Exact continuation matches differ from the 96-token direct experiment because the prompt population, output budgets, software and reference implementation differ.

### Audit and rerun

Use the repository root with the lab dependencies installed. The first commands use only the included anonymous records and NumPy.

```powershell
python -m bench.answers --score --out evidence/answers
python -m bench.answers --score --relaxed --out evidence/answers
python -m bench.verify --bootstrap
```

For a fresh run, use an empty output directory in the pinned checkout. Set `$checkpoint` to the 7B directory and `$gsm` to the parent of the dataset's `main` directory. Repeat an interrupted command with the same arguments to resume at the first missing block.

```powershell
foreach ($arm in 'speed','control') {
    python -m bench.answers --model $checkpoint --data $gsm --split test --out runs/gsm --profile $arm
    if ($LASTEXITCODE) { throw "Stopped $arm" }
}
python -m bench.answers --score --out runs/gsm
```
