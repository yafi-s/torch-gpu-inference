# Why an eight-request 14B burst was taking 34 seconds

During a post-release check of the Windows wheel we saw an unusually long delay before queued 14B requests began. The weights were moving between RAM and the card. The adaptive scheduler estimated a decode step that already exceeded its 110 ms target. Its remaining prompt budget collapsed to the minimum of 16 tokens. A 128-token suffix could then require eight passes through the same streamed projections.

In 0.1.1 the driver keeps the configured prompt chunk limit when the number of streamed blocks exceeds the number of staging slots. It can amortize one transfer over many prompt tokens. The scheduler still chooses admissions, honors capacity constraints and protects the queue head. This exception also applies to the limit used for packing disjoint prompts. The original feedback rule remains active when all body blocks are resident, including when one or two blocks can remain in their staging slots indefinitely.

## How the check was run

| Version and scheduler | Burst 1 | Burst 2 | Median burst | Median time until all eight clients had text |
|---|---:|---:|---:|---:|
| 0.1.0 adaptive | 33.610 s | 33.630 s | 33.620 s | 27.793 s |
| 0.1.0 FIFO | 7.414 s | 7.400 s | 7.407 s | 1.589 s |
| 0.1.1 adaptive | 7.404 s | 7.446 s | 7.425 s | 1.618 s |
| 0.1.1 FIFO | 7.505 s | 7.510 s | 7.508 s | 1.588 s |

The two adaptive bursts finished about **4.53 times faster** on the revised path. All 16 adaptive responses had the same generated text digests as the original release. No burst used a cached prefix. This brings the measured adaptive burst duration close to FIFO. Two repeats are insufficient to establish a consistent advantage over FIFO.

The [diagnostic](../bench/scheduler_probe.py) runs a local Windows wheel on Qwen2.5-14B-Instruct-AWQ, with 33 of 48 blocks resident, a windowed vocabulary, elastic reservations, a 512-token chunk limit and eight slots. After a warmup, send eight independent requests for 24 output tokens each, with 128 prompt tokens per request. Clear the idle cache before each burst. Use the same burst twice, in adaptive and FIFO order, then use another set of prompts in the opposite order. Client measurements include loopback HTTP and the complete streamed response.

This is a targeted regression check on two sets of eight prompts. The slow case informed the fix. The two builds ran in different processes and at different times. The same FIFO comparison is included on both sides. A larger chunk can still delay an already active decoder. Do not extrapolate these rates to other GPUs, fully resident serving or more irregular request lengths.

[Original wheel measurements](../evidence/streamed-0.1.0.json) · [Revised wheel measurements](../evidence/streamed-0.1.1.json) · [Scheduler regression tests](../tests_gpu/test_packing.py)

To reproduce, install the wheel in its own Python environment, use the lab dependencies for the client and launch the probe from a trusted checkout. Supply the exact installed command path, 14B checkpoint and a fresh output directory.

```powershell
& $py -m bench.scheduler_probe --repo . --exe $installedCommand --model $fourteen --out "$work/streamed-scheduler"
```
