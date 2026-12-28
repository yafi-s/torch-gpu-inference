# Torch GPU Inference dashboard

Follow the [local HTTP setup](HTTP.md) and open the server root. The dashboard uses plain HTML, CSS and JavaScript. It loads no remote assets and requires no frontend build.

## Inspect an inference run

1. Open **Run workload** and choose **Shared prefix**. Choose a request count and generation limit that fit the model. Submitting the form creates real requests on the running service.
2. Use **Monitor** to watch the physical pages and track first-token latency and throughput. Hover over a chart sample to highlight recent requests that were open at that instant. Hover over a request or focus the row with the keyboard to shade its lifetime on the chart. The dashed teal line marks the first token when available.
3. Compare the pattern under **Distinct prompts**. Controls affect the current engine. Counters and cached prefixes persist across batches. Clearing the prefix cache requires the active requests to finish and does not reset the counters.
4. Open **Scheduler** to inspect the last decision, the cumulative admission counts by reason, and the cost estimates used by the controller. The adaptive score is expressed in milliseconds only for latency and pressure decisions. A negative score can still win when it ranks above the other candidates. Estimated costs start from defaults and change with observations.
5. Use **Playground** to send a single user message with greedy decoding. The response streams over the local chat endpoint. Client timing includes transport and decoding of the streamed text. The server records its own first-token timing independently. **Stop** closes the client stream and the service handles the disconnect.

The dashboard is for inspection. For controlled comparisons, hold the prompt trace and sampling conditions fixed and record the initial cache state.

On the live **Scheduler** tab, use **Execution settings** to change prompt packing and the optional draft length while the engine is idle. Toggling packing clears both idle prefix caches because the packed arithmetic can change rounding. Draft length is bounded by the available batch slots. The memory panel distinguishes device-side weights, CPU vocabulary rows and optional host KV pages. Draft and packing counters cover the full server lifetime. Playback from older recordings hides unavailable controls.

## Read the physical map

Each cell represents one physical KV page. Position follows the allocator's zero-based page index in row-major order. The grid changes shape with the viewport. Use the zoom buttons to inspect dense maps. Select the current zoom value to fit the entire pool, or select a legend item to isolate that state. Focus the grid and use the arrow keys to move between pages.

| State | Meaning |
| --- | --- |
| Private | One request holds the page outside the prefix index. |
| Active | One request holds a page in the prefix index. |
| Shared | Multiple requests hold the page. |
| Cached | The prefix index retains the page without a live request. It is eligible for reclamation. |
| Free | No request or prefix index entry holds the page. |

**Allocated pages** includes all states except free. Page pressure and the chart's held-page count exclude idle cached pages. The KV pool size is the memory allocated for the whole pool. It can stay constant while page ownership changes.

## Interpret the measurements

| Readout | Interpretation |
| --- | --- |
| Throughput | Aggregate generated tokens per second over the engine's latest three seconds. The startup denominator is bounded below at 0.25 seconds. |
| First token and TTFT | Time from submission to the first output token, including queue time. The engine retains up to 512 observations. |
| TPOT | Median time between successive output tokens of the same request, using up to 4,096 observations. |
| Prefix reuse | Reused prompt tokens divided by admitted prompt tokens since engine startup. A dash means no denominator or no measurement. |
| GPU memory and utilization | Device-wide counters may include other processes. If device memory counters are missing, the dashboard can display PyTorch's allocated and reserved memory with a separate label. |
| Requests | Current requests followed by up to 64 recent terminal requests. The count strip includes cumulative completions, cancellations and failures. |

The chart has separate colored axes. Its time buttons change the visible history and leave the engine's calculation windows alone. **All** shows the history retained in the current snapshot. Missing latency readings leave gaps. Request highlighting is limited to the rows retained in the snapshot.

## Offline replay

A replay bundle loads `window.TORCH_REPLAY`, an array of recorded state snapshots ordered by increasing Unix time, before `dashboard.js`. The snapshots use the same schema as `GET /api/state`. Each frame carries its own chart history. Set `window.TORCH_FRAME` to a zero-based integer to select a starting frame. The default is the last frame, paused.

For an external script bundle, put these two tags in this order in a copy of `torch_gpu/static/index.html`. Keep the dashboard CSS, JS and recorded trace in the same directory.

```html
<script src="trace.js" defer></script>
<script src="dashboard.js" defer></script>
```

The replay badge and transport replace live controls. Use the slider for precise frame selection or play from the beginning at the chosen speed. Playback follows recorded timestamp gaps, subject to browser timer precision and rendering time. Chart inspection, page zoom and request filtering remain available. The Scheduler tab appears when a frame contains controller data. Replay makes no API calls.

## Local checks

```powershell
node --check torch_gpu/static/dashboard.js
node --test tests_gpu/dashboard.test.mjs
```

The dependency-free tests cover page layout, timed request intervals, chart gaps, missing metrics, streamed UTF-8 and error frames, and static page wiring. They use no GPU. Browser checks with a fixture validate interaction behavior separately from measured inference results.

## Change how memory is allocated

In **Scheduler**, wait for active and queued counts to reach zero before applying execution settings. The reservation picker offers upfront allocation, growth at page boundaries and an [estimate from recent reply lengths](DEMAND.md). Switching reservation mode clears length history and leaves compatible cached prefixes in place. Changing prompt packing asks for confirmation before clearing idle prefixes, because an alternative prompt reduction order can change cached values.

The **KV reservations** panel reports how many pages were added during decode, how many admissions were held to protect completion and how many decoder turns waited at a page boundary. Peak deferred pages counts the largest gap between all live requests' logical limits and their actual allocations. This measures potential demand, not extra physical RAM released. The minimum spare count is the smallest margin after accounting for each active request's maximum growth in admission order. Counters are for the full session. See the [algorithm and pressure experiment](RESERVATIONS.md).

[Live scheduler capture](../artifacts/scheduler.png) · [Mobile capture](../artifacts/scheduler-mobile.png) · [Launcher and browser checks](../evidence/dashboard/launcher-expanded.json). The supplied offline replay is a preserved earlier run. Its controls and counters reflect the version that made the recording.

## Watch reuse across a tenant boundary

With the 7B server running, use `python examples/prefix_demo.py` from the repository root. The standard-library client sends three streaming requests on loopback. Two questions share a document and one tenant. A third repeats the second question under a fresh namespace. It leaves other clients' entries alone. In [one recorded test](../evidence/dashboard/prefix-demo.json) all three labels were correct. Time to first text was 183 ms, 18 ms and 186 ms, with 0, 672 and 0 input tokens reused. This demonstrates the mechanism on one sequence of requests. It is not a latency distribution. The namespace separates prefix lookup. It does not verify a caller's identity.
