# A direct comparison on Windows

One RTX 3070, two implementations, the same token IDs. These tests use the local engine APIs. They exclude server startup, HTTP, tokenization and detokenization. The HTTP measurements have a different baseline and are reported separately.

**The headline comparison is the [matched-stack follow-up](MATCHED_STACK.md).** It uses PyTorch 2.14.1 and CUDA 13.2 for both engines. vLLM uses TorchInductor. Torch GPU Inference uses its NVRTC kernels and packs disjoint prompts. The original trial below remains reproducible and selectable in the interactive explorer.

## Original trial

- vLLM 0.36.0 via the [SystemPanic Windows community release](https://github.com/SystemPanic/vllm-windows/releases/tag/v0.36.0). The [upstream installation guide](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/) lists Windows alternatives. Results depend on this port and its configuration. They cannot be generalized to a Linux deployment.
- The two runtimes used separate Python 3.12 environments. The port required PyTorch 2.14.1+cu132. Torch GPU Inference used 2.11.0+cu128. NVIDIA driver 621.01. The CPU affinity list in the individual trials excludes both threads on cores 2 and 6. Windows and desktop applications remained active.
- The 7B input was [Qwen2.5-7B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ) from a fixed revision. Torch also ran a control with the original half-precision vocabulary projection and KV, and FP32 partial sums in its prompt matrix multiplies. The fast version changed all three. Both used FP16 input embedding rows fetched on demand from system memory. No additional model or remote inference was involved.
- The port logged FlashAttention 2 for all 28 attention layers and Marlin for all 112 linear projections. Both engines captured full CUDA graphs for decoding. The port used mode 0 with TorchInductor disabled and four decode shapes. The measured work used greedy tokens. No FlashInfer sampler was installed or needed. [Backend excerpts](../evidence/direct/loader.json) show what was selected.
- Maximum 8 live sequences, 4,096 tokens per request, chunks up to 512 tokens, no prefix caching, no speculative decoding, and 96 output tokens even after EOS. The port had a 256 MiB KV budget on 7B, or 4,672 token positions. Torch reserved 4,096 positions. Every group fit both budgets.
- [Protocol](DIRECT_PROTOCOL.md) and [measurement driver](../bench/direct.py). Fifteen requests across five groups per repeat. Four repeats per launch and three separately started rounds. A full sweep of warmups was excluded from every launch. Trial order rotated by implementation and reversed by repeat. Every paired input digest, actual length and group rate is checked by [direct_stats.py](../bench/direct_stats.py). Rows contain token IDs so an independent reader can count agreement.
- The vLLM engine returned token deltas from its public step API. The Torch driver submitted the same token lists to its own scheduler and read back generated token IDs. The launch cost and the GPU synchronization before each group are outside the timed interval. The measure includes admission, queueing, prefill, generation and CPU delivery of token IDs.

## The loading constraint

A Windows commit limit stopped several attempts to load the large checkpoint. No machine settings were changed. The first attempts were stopped before recording generation timings. The working approach was as follows.

1. Use [tools/reshard.py](../tools/reshard.py) to divide the two safetensors into 32 files, keeping each tensor whole. This preserves all 731 names, dtypes, shapes and 5,570,747,392 payload bytes. Each output tensor's SHA-256 was independently recomputed and compared. [Record](../evidence/reshard.json).
2. Read one tensor at a time using the safetensors pread backend. File mapping a shard with Windows copy-on-write incurred a large transient commit charge. Separately, the shipped local driver uses a read-only file mapping for individual input embedding rows.
3. During the port's **untimed** startup, call its existing AWQ pack conversion on disjoint column slices. Reassemble packed weights along the output axis and zero points along the transposed output axis. This cuts the transient cost of expanding an entire 3,584 × 37,888 matrix into 32-bit integers. Then let the normal Marlin setup run. The original functions are restored when the model constructor exits. [Adapter](../bench/vllm_loader.py).
4. Compare whole and sliced conversions on random packed integers at all four projection shapes. Both paths use the installed helper. The verifier provides single-rank metadata for this isolated unit test. The actual engine initializes its own rank. All packed words, shapes, strides, parameter types and packing axes matched. [Verification](../evidence/direct/repack.json).

This is a Windows-specific loading adaptation. The timed vLLM scheduling, kernels, attention, output processing and generation code are unchanged. The small model used pread without the AWQ adapter. The table for 7B uses revision 4b4b9c0, and the small runs use 62f6235. The latter precedes the improved peak accounting and does not claim page high-water marks.

## Replay

The external build is optional. The normal app has no vLLM dependency. On a compatible Windows machine, create an isolated environment for the community build. Start with the [release instructions](https://github.com/SystemPanic/vllm-windows/releases/tag/v0.36.0), matching Python 3.12 and PyTorch 2.14.1+cu132. The amd64 wheel in this trial has SHA-256 `fe28943f7a2edb73e8924641276a7daa46e996d4e30d2d6bd8f12be97638e997`. The isolated environment omitted optional SM120-specific FlashInfer and Quack packages. It used FlashAttention 2 on SM86. Do not install the port over the application environment.

Collect using the indicated benchmark revision. Score using the current checkout, which includes the aggregation scripts. The commands below use the repository root. Set `$vbPython` to the port environment's Python. Set `$py` to the app environment with the research requirements. Set `$work` to a fresh directory with write access. Select a revision listed above for exact replication. The commands below show the 7B track. Ensure the machine has sufficient free device and host memory for the whole run.

```powershell
$model = 'models/Qwen2.5-7B-Instruct-AWQ'
$checkpoint = "$work/sliced/Qwen2.5-7B-Instruct-AWQ"
& $py tools/reshard.py $model $checkpoint
& $py -m bench.direct --engine prepare --model $model --corpus "$work/corpus/wikitext-2-raw-v1/validation-00000-of-00001.parquet" --inputs "$work/validation-tokens.json"
$env:VLLM_NO_USAGE_STATS = '1'
$env:DO_NOT_TRACK = '1'
$env:VLLM_ENABLE_V1_MULTIPROCESSING = '0'
$env:VLLM_HOST_IP = '127.0.0.1'
$env:MASTER_ADDR = '127.0.0.1'
$env:VLLM_USE_FLASHINFER_SAMPLER = '0'
$env:VLLM_CUDART_SO_PATH = Join-Path (Split-Path (Split-Path $vbPython)) 'Lib/site-packages/torch/lib/cudart64_13.dll'
$env:HF_HUB_OFFLINE = '1'
$env:TORCHDYNAMO_DISABLE = '1'
$env:CUDA_MODULE_LOADING = 'LAZY'
$env:CUDA_MODULE_DATA_LOADING = 'LAZY'
& $vbPython -m bench.vllm_loader "$work/repack.json"
$orders = @(@('vllm','control','torch'),@('control','torch','vllm'),@('torch','vllm','control'))
foreach ($i in 0..2) {
    foreach ($name in $orders[$i]) {
        $exe = if ($name -eq 'vllm') { $vbPython } else { $py }
        & $exe -m bench.direct --engine $name --model $checkpoint --inputs "$work/validation-tokens.json" --run $i --out "$work/direct-7b-sliced-$name-$i.json" --pread --tile-loader
        if ($LASTEXITCODE) { throw "Trial stopped" }
    }
}
& $py -m bench.direct_stats --root $work --label 7b-sliced
```

The prompts come from the pinned WikiText-2 raw validation file, revision `b08601e04326c79dfdd32d625aee71d232d685c3` of [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext). The input source is checked by digest, and each trial records prompt token digests. To recompute results from the stored trials, run `python -m bench.direct_stats --label 7b-sliced` and `python -m bench.direct_stats --label small-main --engines vllm torch`. This uses only the Python standard library.
