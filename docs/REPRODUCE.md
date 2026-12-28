# Reproduce the measurements

## Check the evidence offline

These standard-library checks read request records, model scores, kernel timings and the dashboard trace. They need no GPU, network, credentials or model.

```powershell
python -m bench.verify
python -m bench.sweep
python -m bench.traffic_stats
python -m bench.reservation_stats
python -m bench.demand_stats
python -m bench.factors
python -m bench.direct_stats
python -m bench.direct_stats --label small-build3 --engines vllm torch
```

They check arithmetic, input matching and output agreement. They cannot independently establish where a device measurement occurred. The commands below execute the models and timing paths.

## Local environment

Use Python 3.12 x64, Cargo with a Windows linker and an NVIDIA driver compatible with CUDA 12.8. The measurements used SM86. The repository imports modules directly from the checkout.

```powershell
.\tools\Setup.ps1 -Models both -Research
. .\tools\Environment.ps1
$py = $PythonExe
$small = Join-Path $ModelRoot 'Qwen2.5-0.5B-Instruct'
$large = Join-Path $ModelRoot 'Qwen2.5-7B-Instruct-AWQ'
$fourteen = Join-Path $ModelRoot 'Qwen2.5-14B-Instruct-AWQ'
$work = Join-Path $DataRoot ('runs\' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $work
$env:TORCH_GPU_SMALL_DIR = $small
$env:QWEN_AWQ_DIR = $large
```

For an already provisioned checkout start with the second line. Machine-specific paths and CPU affinity settings are ignored by Git. Keep only one GPU experiment or live server running at a time. Close the server before rebuilding the Rust DLL.

For a manual environment, install [requirements-lab.txt](../requirements-lab.txt) and install `torch==2.11.0+cu128` from the PyTorch CUDA 12.8 index. Build the release DLL with `cargo build --locked --release`. Run `python tools/fetch.py small 7b --root models` once. The downloader pins public model revisions and verifies the files. The CLI and tests run offline with local paths.

## Correctness

On Windows, `.\tools\Verify.ps1` runs the recorded-data checks and the explorer rebuild check. Use `.\tools\Verify.ps1 -RequireCheckpoints` to include offline builds and the runtime suite. Add `-ChromiumPath $headlessChromiumPath` to exercise the offline pages at five widths. The browser harness uses an installed headless executable and saves its audit and screenshots in a fresh folder under the local data directory.

```powershell
cargo fmt --check
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
& $py -m pytest -q tests_gpu bench/upstream_attention_test.py --import-mode=importlib -rs
node --test tests_gpu/dashboard.test.mjs
& $py -m bench.verify --bootstrap
```

A missing GPU or checkpoint can skip cases. Inspect the summary for skips. CUDA tests include independent attention and dense projection references. The lookup verifier uses exhaustive small cases. Rust binding tests exercise randomized allocation, reclaim, concurrent leases, prefix publication and cancellation.

## Model quality

The corpus is [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext), Salesforce, derived from Wikipedia. The dataset card lists CC BY-SA 3.0 and GFDL. The raw splits are not distributed here. Allow roughly 10 GB for two reference files, in addition to checkpoints, tools and workspace.

```powershell
$revision = 'b08601e04326c79dfdd32d625aee71d232d685c3'
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = '1'
$env:HF_HUB_DISABLE_XET = '1'
$hf = Join-Path $EnvDir 'Scripts\hf.exe'
& $hf download Salesforce/wikitext wikitext-2-raw-v1/test-00000-of-00001.parquet wikitext-2-raw-v1/validation-00000-of-00001.parquet --revision $revision --repo-type dataset --local-dir "$work/corpus" --max-workers 1
$test = "$work/corpus/wikitext-2-raw-v1/test-00000-of-00001.parquet"
$val = "$work/corpus/wikitext-2-raw-v1/validation-00000-of-00001.parquet"

& $py -m bench.reference --model $large --corpus $test --dest "$work/ref7" --count 64 --confirm
& $py -m bench.quality --model $large --teacher "$work/ref7" --out "$work/fast.json" --kv int8 int4 --heads refine --math fp16_64
& $py -m bench.quality --model $large --teacher "$work/ref7" --out "$work/control.json" --kv fp16 --heads fp16 --math fp32
& $py -m bench.quality --model $large --teacher "$work/ref7" --out "$work/tiled.json" --kv int8 --heads refine --math fp16_64 --prompt-attention tiled --vocab-source checkpoint --measure-block 16
& $py -m bench.reference --model $small --corpus $test --dest "$work/ref05" --count 64 --confirm
& $py -m bench.quality --model $small --teacher "$work/ref05" --out "$work/small.json" --kv fp16 int8 int4 --heads fp16
```

The reference uses Transformers Qwen2 decoder layers and SDPA. For AWQ, it reconstructs dense FP16 matrices from the checkpoint one layer at a time. It measures the same 4-bit checkpoint. The methods share a GPU, PyTorch and tokenization. This is a code-path check rather than independent laboratory replication.

For the initial development runs omit `--confirm` and use 32 windows. Add `--raw-keys --math reference` to reproduce the first key-format failure. The key and value ablation uses `python -m bench.ablate --model <model> --corpus <validation file> --out <new.json>`. Its local per-channel simulation sees a whole 16-token tile. Treat that simulation as a diagnostic only.

## System workloads

```powershell
& $py -m bench.retrieval --model $large --out "$work/retrieval.json"
& $py -m bench.long_prompt --model $large --out "$work/long-prompt"
& $py -m bench.schedule --model $large --seeds 11 23 37 --math stable --pack --out "$work/stable.json"
& $py -m bench.schedule --model $large --seeds 11 23 37 --math fp16_64 --pack --out "$work/fast-queue.json"
& $py -m bench.tier --model $large --out "$work/archive.json"
& $py -m bench.lookahead --model $large --out "$work/lookahead.json"
& $py -m bench.demo --model $large --out "$work/demo" --chromium $headlessChromiumPath
```

Supply the headless browser executable as the last argument or omit the browser option for API-only recording. Rebuild the supplied offline view with `python -m bench.demo --replay evidence/dashboard/frames.json.gz --out replay.html`.

The initial 7B queue trials in `schedule-7b-v2.json` and the stable pilot sampled concurrency after a step. This can undercount the peak when a request finishes in that step. The revised runs record page counts immediately after admission. Use the revised files for capacity comparisons. The pilots are preserved for debugging. The first long-context pilot stopped to preserve Windows commit headroom. The final run uses read-only input embedding rows and trims retained scratch blocks during large suffixes.

## External baselines

For the current 7B comparison, use the [four-way experiment](FOUR_WAY.md). The [Windows comparison guide](WINDOWS_COMPARISON.md) describes loading the community port. The [current FlashAttention 2 sweep](FLASH_COMPARE.md) and [historical kernel experiment](UPSTREAM_ATTENTION.md) measure individual CUDA operators.

The HTTP comparator came from [llama.cpp b13732](https://github.com/ggml-org/llama.cpp/releases/tag/b13732), Windows x64 CUDA 12.4 build and matching runtime. Its GGUF inputs were the official [Qwen 7B Q4_K_M shards](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/tree/bb5d59e06d9551d752d08b292a50eb208b07ab1f) and [0.5B FP16](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67). Q4_K_M and AWQ are different representations of the weights. This comparison measures the selected runnable configurations.

```powershell
& $py -m bench.paired --model $large --llama $llamaServer --gguf $firstQ4KMShard --out "$work/http.json" --logs "$work/logs" --rounds 4 --per-round 4 --sizes 128 512 2048 --math fp16_64 --chunk 512
```

Provide the paths of the server and first shard. This launches loopback services and retires them after each round. The client rejects unmatched token counts and measures the last streamed text and completion marker separately. The repetitive inventory prompts test timing and output equality. They are a different workload from direct inference. Earlier records used different prompt code and 256-token chunks.

## Interpretation

Throughput is total returned output tokens divided by elapsed group time. First-token latency includes scheduling delay. A 95th percentile within a small burst is descriptive only. Block bootstrap intervals resample 64 complete evaluation windows with replacement 10,000 times, preserving paired inputs. They describe variation across windows. The trials used a single shared PC.
