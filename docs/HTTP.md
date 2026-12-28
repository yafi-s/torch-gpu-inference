# Local HTTP interface

Start the server from the repository root in the project environment.

```powershell
python -m torch_gpu serve --model models/Qwen2.5-0.5B-Instruct --port 8123
```

Open `http://127.0.0.1:8123/` for the dashboard. The server is intended for loopback use. The HTTP layer accepts `localhost`, `127.0.0.1`, and `[::1]` as hosts. `testserver` is also accepted for automated tests. Bind the server to loopback. Host validation alone does not restrict which network interfaces a server listens on.

## Routes

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | HTTP liveness |
| GET | `/v1/models` | Loaded model identifier |
| GET | `/api/state` | Dashboard and service state |
| POST | `/api/policy` | Set `{"policy":"adaptive"}` (`adaptive`, `fifo`, or `prefix`) |
| POST | `/api/tuning` | Set `{"packing":true,"lookahead":7,"reservation":"elastic"}` while idle. The optional reservation field accepts `full`, `elastic` or `adaptive`. Packing changes clear idle prefixes in both tiers. |
| POST | `/api/clear` | Clear the prefix cache with `{}` |
| POST | `/api/cancel` | Cancel a request with `{"id":"..."}` |
| POST | `/api/workload` | Start a workload with `{"pattern":"mixed","count":4,"max_tokens":32}` |
| POST | `/v1/chat/completions` | Generate from chat messages |
| POST | `/v1/completions` | Generate from a string prompt |

Workload patterns are `shared`, `mixed`, and `distinct`. Count ranges from 1 to 16 and workload max tokens from 1 to 128. POST requests require `Content-Type: application/json`. Unknown fields are rejected.

## Generation

The completion endpoints support a limited OpenAI-style request and response format. They do not implement the full OpenAI API. Chat accepts a nonempty list of messages with `role` set to `system`, `user`, or `assistant` and string `content`. Text completions accept a single string `prompt`.

```powershell
$body = @{ model = 'local'; messages = @(@{ role = 'user'; content = 'Explain prefix caching.' }); max_tokens = 32 } | ConvertTo-Json -Depth 5
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8123/v1/chat/completions -ContentType application/json -Body $body
```

`model` may be `local` or the identifier returned by `/v1/models`. The default is `local`. Supported generation fields are `max_tokens`, `temperature`, `top_p`, `seed`, and `stream`. Defaults are up to 64 output tokens, temperature 0, top-p 1, and nonstreaming output. Temperature ranges from 0 to 2 and top-p must be greater than zero and at most 1. The model limits output and context length. Seed, when supplied, must be a nonnegative signed 64-bit integer. Unsupported fields are rejected.

Set `"stream":true` for server-sent events. Each `data:` frame contains a JSON chunk, followed by `data: [DONE]`. Set `"stream_options":{"include_usage":true}` to receive a final usage chunk. A disconnected client cancels its request. A service cancellation is represented as a `stop` finish reason in the completion format.

`X-Tenant` optionally selects the cache namespace and defaults to `local`. It provides no authentication or access control. Authorization headers and API keys are ignored. Use an authenticated gateway if deploying beyond a trusted local environment.

## Limits and errors

Requests are limited to 256 KiB, including chunked bodies. State-changing requests with an Origin must match the request scheme, host, and port. Cross-site and same-site browser requests are rejected. No cross-origin access is enabled.

Errors use `{"error":{"message":"...","type":"...","param":null,"code":null}}`. Invalid input returns 400, a disallowed host or origin returns 403, oversized bodies return 413, and an unsupported content type returns 415. Service overload returns 503 and other service failures return 500. Errors after streaming starts are sent as an SSE error frame when possible.

## Tests

```powershell
python -m pytest tests_gpu/test_http_api.py -q
```

The tests use an in-memory fake service and cover routing, validation, security boundaries, streaming, and disconnect cancellation. They do not exercise a GPU or model.
