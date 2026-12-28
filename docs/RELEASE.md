# Use and verify the local release

Version 0.1.1 changes how the adaptive scheduler sizes competing prompt chunks when model weights must move between the host and GPU. Fully resident 7B serving keeps the prior behavior. The [streamed-model regression check](STREAMED_SCHEDULING.md) compares both releases.

This repository contains a single-GPU inference engine and the measurement records behind the report. The project's Git history descends from [KV-Weave at f7a6906](https://github.com/yafi-s/kv-weave/tree/f7a69064fb025952bc7133d4d9eabb2c92702632). The original CPU experiments are in [KV_WEAVE.md](../KV_WEAVE.md). The GPU runtime uses the Rust page manager in this repository. It does not need vLLM, llama.cpp or a hosted model service.

## On the prepared PC

Double-click **Torch GPU Inference.cmd** and wait for the loopback dashboard. Use **Playground** for a single response or **Run workload** to drive the scheduler with multiple inputs. Press Ctrl+C in the launcher to stop the process. The offline [benchmark explorer](../artifacts/benchmarks.html) and [traffic replay](../artifacts/replay.html) open directly from disk without using the GPU.

In a PowerShell session from the checkout, test the installation or inspect placement before loading a large model.

```powershell
.\tools\Start.ps1 -Check
.\tools\Start.ps1 -Model 7b -Plan -Fit
.\tools\Start.ps1 -Model 14b -Plan -Fit -Pages 64 -Context 512 -Slots 4
```

The local environment, checkpoint directory and processor mask are read from an ignored `.torch-local.json` file. They stay on the machine. The launcher intersects the requested processor mask with the calling process's current mask, checks the result and passes it to its child processes. Do not copy another computer's topology settings. The optional kernel cache belongs in a private directory trusted by the operator.

## Choose a release file

| File | What it contains |
|---|---|
| `Torch-GPU-Inference.zip` | Source, guides, tests, offline HTML, report and evidence at the named revision |
| `Torch-GPU-Inference.bundle` | Full Git history and main branch, suitable for local cloning |
| `torch_gpu_inference-0.1.1-py3-none-win_amd64.whl` | Windows x64 runtime, native Rust DLL, CUDA source, dashboard assets and calibrated profiles |
| `REVISION.txt` | Git commit used for the export |
| `SHA256SUMS.txt` | Checksums for the other files in the same package folder |

Neither source package includes the model weights, datasets, CUDA libraries, Python environment or compiler cache. The runtime wheel omits research drivers and historical source files. It requires Python 3.12 or later. Use Python 3.12 to match the tested environment. The GPU kernels target NVIDIA SM80 or later. Local hardware testing here used SM86.

To restore the source with history, clone the bundle into a fresh directory.

```powershell
git clone -b main .\Torch-GPU-Inference.bundle "Torch GPU Inference"
Set-Location -LiteralPath "Torch GPU Inference"
python -S -m bench.verify
```

To install just the Windows runtime, first install the dependencies described in [REPRODUCE.md](REPRODUCE.md), including the CUDA-enabled PyTorch wheel. With those dependencies present and the release folder as the working directory, install the runtime locally.

```powershell
python -m pip install --no-index --no-deps .\torch_gpu_inference-0.1.1-py3-none-win_amd64.whl
python -m pip check
torch-gpu-inference doctor
torch-gpu-inference serve --model "D:\models\Qwen2.5-7B-Instruct-AWQ" --warm
```

Replace the model path with a complete local checkpoint. The wheel does not need Cargo at runtime. A standalone wheel installation does not read the checkout's PowerShell settings. On a machine with excluded processors, launch it from a process with the correct affinity already applied.

## Check the data independently

`python -S -m bench.verify` requires only the Python standard library. It reconstructs summary statistics from the included records and checks the SHA-256 manifest. The optional `--bootstrap` check repeats resampling using NumPy. Hashes detect changed files relative to the supplied manifest. They cannot prove authorship or substitute for rerunning on independent hardware.

The optional input auditor reads the three public checkpoint directories and local source datasets. It reconstructs the WikiText inputs, paired test-question labels and prompts, scheduled arrival inputs and training-question bursts. Run from the repository root with lab dependencies installed.

```powershell
. .\tools\Environment.ps1
& $PythonExe -m bench.audit_inputs --models $ModelRoot --corpus "$DataRoot\corpus" --weights
```

For this command the corpus folder must contain `wikitext-2-raw-v1` and `gsm8k/main`, each with the pinned parquet files. Omit `--weights` to skip rehashing the full checkpoints. All three tokenizer directories are still required. Prompt digests check the exact token sequence, including chat formatting. The numeric-answer archive deliberately does not contain the generated reasoning text. Re-extracting answers requires a generation rerun.

## Bound a local measurement

The original lab supervisor sampled Windows commit space, GPU memory and temperature while each experiment ran. The [portable supervisor](../bench/guard.py) supplies the same type of resource checks for a single local module. It writes a log, a CSV of resource samples and an exit record into a new folder. A limit stops only its own worker and descendants. Interruption can leave a partially written result. The individual study guides describe which records can be resumed.

```powershell
. .\tools\Environment.ps1
$run = Join-Path $DataRoot ('runs\guard-' + [guid]::NewGuid())
& $PythonExe -m bench.guard --out $run --seconds 120 torch_gpu doctor
```

The defaults are local operating choices, with 740 MiB of spare host commit on Windows, 480 MiB reported free on the device, a cooldown target of 69 °C and a stop at 86 °C. The monitor samples periodically. A large allocation can cross a threshold between checks. It cannot reserve memory or prevent every failure. On systems with more than one GPU, use the physical NVML index of the target device. This monitor does not change clocks, fan curves, power limits or OS memory settings.

## Build from source

Use the [setup guide](REPRODUCE.md) and a checked-out main branch. With the Python build requirements already installed, `.\tools\Bundle.ps1` exports the committed revision into a new folder under `dist`. The script verifies the Git bundle and ZIP, extracts the source, repeats the evidence and explorer checks and builds the Windows wheel from the exported tree without using a package index. Uncommitted changes and the local settings file stay outside that package.
