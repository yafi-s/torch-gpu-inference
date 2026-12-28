"""Local HTTP interface for the inference service."""

import asyncio
import json
import time
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from starlette.responses import FileResponse, JSONResponse, StreamingResponse

BODY_LIMIT = 256 * 1024
STATIC = Path(__file__).resolve().parent / "static"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
HEADERS = {
    "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


class ApiError(Exception):
    def __init__(self, message, status=400, kind="invalid_request_error"):
        self.message, self.status, self.kind = message, status, kind


def error_response(error):
    return JSONResponse(
        {"error": {"message": error.message, "type": error.kind, "param": None, "code": None}},
        status_code=error.status,
    )


def _authority(value):
    """Parse a single authority without accepting userinfo or URL syntax."""
    if not value or any(c in value for c in "/\\?#@, \t\r\n"):
        raise ValueError("invalid authority")
    parsed = urlsplit("//" + value)
    if not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("invalid authority")
    return parsed.hostname.lower(), parsed.port


class LocalBoundary:
    """Limit access before routing, including bodies delivered in chunks."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {}
        for key, value in scope["headers"]:
            headers.setdefault(key.lower(), []).append(value.decode("latin-1"))

        async def protected_send(message):
            if message["type"] == "http.response.start":
                existing = list(message.get("headers", []))
                names = {key.lower() for key, _ in existing}
                existing.extend(
                    (key.lower().encode(), val.encode())
                    for key, val in HEADERS.items()
                    if key.lower().encode() not in names
                )
                message = {**message, "headers": existing}
            await send(message)

        async def reject(message, status):
            await error_response(ApiError(message, status))(scope, receive, protected_send)

        try:
            if len(headers.get(b"host", [])) != 1:
                raise ValueError()
            host, port = _authority(headers[b"host"][0])
            if host not in {"localhost", "127.0.0.1", "::1", "testserver"}:
                raise ValueError()
        except ValueError:
            await reject("Host is not allowed.", 403)
            return
        if scope["method"] not in SAFE_METHODS:
            try:
                origins = headers.get(b"origin", [])
                if len(origins) > 1:
                    raise ValueError()
                if origins:
                    origin = urlsplit(origins[0])
                    if (
                        origin.scheme not in {"http", "https"}
                        or origin.path
                        or origin.query
                        or origin.fragment
                        or origin.scheme != scope.get("scheme", "http")
                    ):
                        raise ValueError()
                    oh, op = _authority(origin.netloc)
                    default = 443 if origin.scheme == "https" else 80
                    if (oh, default if op is None else op) != (
                        host,
                        default if port is None else port,
                    ):
                        raise ValueError()
                if any(
                    v.lower() in {"cross-site", "same-site"}
                    for v in headers.get(b"sec-fetch-site", [])
                ):
                    raise ValueError()
            except ValueError:
                await reject("Cross-origin requests are not allowed.", 403)
                return
        lengths = headers.get(b"content-length", [])
        try:
            if len(lengths) > 1 or (
                lengths and (not lengths[0].isdigit() or int(lengths[0]) > BODY_LIMIT)
            ):
                raise ValueError()
        except ValueError:
            await reject("Request body is too large or has an invalid length.", 413)
            return
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > BODY_LIMIT:
                await reject("Request body is too large.", 413)
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break
        replayed = False

        async def replay():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, replay, protected_send)


def _object(value, allowed, required=()):
    if not isinstance(value, dict):
        raise ApiError("Expected a JSON object.")
    extra = set(value) - set(allowed)
    if extra:
        raise ApiError("Unsupported field: " + ascii(sorted(extra)[0][:100]))
    missing = set(required) - set(value)
    if missing:
        raise ApiError("Missing field: " + sorted(missing)[0])
    return value


async def _json(request):
    if (
        request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        != "application/json"
    ):
        raise ApiError("Content-Type must be application/json.", 415)
    try:

        def invalid_constant(_):
            raise ValueError()

        return json.loads(await request.body(), parse_constant=invalid_constant)
    except (ValueError, UnicodeError, RecursionError):
        raise ApiError("Invalid JSON.") from None


def _integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ApiError(f"{name} must be an integer from {low} to {high}.")
    return value


def _number(value, name, low, high):
    if type(value) not in (float, int) or not low <= value <= high:
        raise ApiError(f"{name} must be a number from {low} to {high}.")
    return float(value)


def _choice(value, name, choices):
    if not isinstance(value, str) or value not in choices:
        raise ApiError(f"{name} must be one of: {', '.join(choices)}.")
    return value


def _text(value, name):
    if not isinstance(value, str):
        raise ApiError(f"{name} must be a string.")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ApiError(f"{name} must contain valid Unicode.") from None
    return value


def _service_error(exc):
    if isinstance(exc, ValueError):
        return ApiError(str(exc) or "Invalid request.")
    if isinstance(exc, OverflowError):
        return ApiError("Service is overloaded.", 503, "server_error")
    return ApiError("Service failure.", 500, "server_error")


def _usage(prompt, completion):
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }


def _finish(reason):
    return "stop" if reason == "cancelled" else reason


async def _disconnected(receive):
    while True:
        if (await receive())["type"] == "http.disconnect":
            return


async def _submit_connected(service, arguments, receive):
    """Keep one receive listener alive from submission through response delivery."""
    submission = asyncio.create_task(service.submit(**arguments))
    listener = asyncio.create_task(_disconnected(receive))
    transferred = False
    try:
        done, _ = await asyncio.wait({submission, listener}, return_when=asyncio.FIRST_COMPLETED)
        # A completed disconnect wins even if submit also completed in this turn.
        if listener in done:
            raise ApiError("Client disconnected.", 499)
        try:
            handle = submission.result()
        except (ValueError, OverflowError, RuntimeError) as exc:
            raise _service_error(exc) from exc
        transferred = True
        return handle, listener
    finally:
        if not transferred:
            for task in (submission, listener):
                if not task.done():
                    task.cancel()
            await asyncio.gather(submission, listener, return_exceptions=True)
            # Submit may have returned just as the client disconnected or the
            # request task was cancelled. Release that handle as well.
            if not submission.cancelled() and submission.exception() is None:
                submission.result().cancel()


class EventStream(StreamingResponse):
    """Watch for disconnects even while the model is waiting for its next event."""

    def __init__(self, iterator, handle, listener):
        super().__init__(
            iterator, media_type="text/event-stream", headers={"X-Accel-Buffering": "no"}
        )
        self.handle = handle
        self.listener = listener

    async def __call__(self, scope, receive, send):
        sender = asyncio.create_task(self.stream_response(send))
        listener = self.listener
        try:
            done, _ = await asyncio.wait({sender, listener}, return_when=asyncio.FIRST_COMPLETED)
            if sender in done:
                await sender
        finally:
            if not sender.done() or sender.cancelled() or sender.exception() is not None:
                self.handle.cancel()
            for task in (sender, listener):
                if not task.done():
                    task.cancel()
            await asyncio.gather(sender, listener, return_exceptions=True)
            await self.body_iterator.aclose()


def create_app(service):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(LocalBoundary)

    @app.exception_handler(ApiError)
    async def api_error_handler(request, exc):
        return error_response(exc)

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html", media_type="text/html")

    @app.get("/dashboard.js")
    async def javascript():
        return FileResponse(STATIC / "dashboard.js", media_type="text/javascript")

    @app.get("/dashboard.css")
    async def stylesheet():
        return FileResponse(STATIC / "dashboard.css", media_type="text/css")

    @app.get("/health")
    async def health():
        if not service.snapshot().get("healthy", True):
            raise ApiError("GPU worker is unavailable.", 503, "server_error")
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models():
        return {
            "object": "list",
            "data": [{"id": service.snapshot()["model"], "object": "model", "owned_by": "local"}],
        }

    @app.get("/api/state")
    async def state():
        return service.snapshot()

    async def command(request, action):
        data = await _json(request)
        if action == "policy":
            _object(data, {"policy"}, {"policy"})
            _choice(data["policy"], "policy", ("adaptive", "fifo", "prefix"))
        elif action == "tuning":
            _object(data, {"packing", "lookahead", "reservation"}, {"packing", "lookahead"})
            if "reservation" in data:
                _choice(data["reservation"], "reservation", ("full", "elastic", "adaptive"))
            if type(data["packing"]) is not bool:
                raise ApiError("packing must be a boolean.")
            _integer(data["lookahead"], "lookahead", 0, 16)
        elif action == "workload":
            _object(data, {"pattern", "count", "max_tokens"}, {"pattern", "count", "max_tokens"})
            _choice(data["pattern"], "pattern", ("shared", "mixed", "distinct"))
            _integer(data["count"], "count", 1, 16)
            _integer(data["max_tokens"], "max_tokens", 1, 128)
        elif action == "cancel":
            _object(data, {"id"}, {"id"})
            if not isinstance(data["id"], str) or not data["id"] or len(data["id"]) > 256:
                raise ApiError("id must be a nonempty string of at most 256 characters.")
            _text(data["id"], "id")
        else:
            _object(data, set())
        try:
            return await service.command(action, data)
        except (ValueError, OverflowError, RuntimeError) as exc:
            raise _service_error(exc) from exc

    @app.post("/api/policy")
    async def policy(request: Request):
        return await command(request, "policy")

    @app.post("/api/clear")
    async def clear(request: Request):
        return await command(request, "clear")

    @app.post("/api/cancel")
    async def cancel(request: Request):
        return await command(request, "cancel")

    @app.post("/api/workload")
    async def workload(request: Request):
        return await command(request, "workload")

    @app.post("/api/tuning")
    async def tuning(request: Request):
        return await command(request, "tuning")

    async def complete(request, chat):
        data = await _json(request)
        fields = {
            "model",
            "messages" if chat else "prompt",
            "max_tokens",
            "temperature",
            "top_p",
            "seed",
            "stream",
            "stream_options",
        }
        input_key = "messages" if chat else "prompt"
        _object(data, fields, {input_key})
        snapshot = service.snapshot()
        if data.get("model", "local") not in ("local", snapshot["model"]):
            raise ApiError("Unknown model.")
        messages, prompt = None, None
        if chat:
            messages = data["messages"]
            if not isinstance(messages, list) or not messages:
                raise ApiError("messages must be a nonempty list.")
            for message in messages:
                _object(message, {"role", "content"}, {"role", "content"})
                _choice(message["role"], "role", ("system", "user", "assistant"))
                _text(message["content"], "Message content")
        else:
            prompt = data["prompt"]
            _text(prompt, "prompt")
        max_tokens = _integer(
            data.get("max_tokens", min(64, snapshot["max_output"])),
            "max_tokens",
            1,
            snapshot["max_output"],
        )
        temperature = _number(data.get("temperature", 0), "temperature", 0, 2)
        top_p = _number(data.get("top_p", 1), "top_p", 0, 1)
        if top_p == 0:
            raise ApiError("top_p must be greater than zero.")
        seed = data.get("seed")
        if seed is not None:
            _integer(seed, "seed", 0, 2**63 - 1)
        stream = data.get("stream", False)
        if type(stream) is not bool:
            raise ApiError("stream must be a boolean.")
        options = data.get("stream_options", {})
        _object(options, {"include_usage"})
        include_usage = options.get("include_usage", False)
        if type(include_usage) is not bool or ("stream_options" in data and not stream):
            raise ApiError("stream_options requires streaming and a boolean include_usage.")
        tenant = request.headers.get("x-tenant", "local")
        if not tenant or len(tenant) > 128 or any(ord(c) < 32 or ord(c) == 127 for c in tenant):
            raise ApiError("Invalid X-Tenant header.")
        handle, listener = await _submit_connected(
            service,
            {
                "messages": messages,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "seed": seed,
                "tenant": tenant,
            },
            request.receive,
        )
        base = {"id": handle.id, "created": int(time.time()), "model": snapshot["model"]}
        if stream:

            async def events():
                count, finished = 0, False

                def frame(payload):
                    return (
                        "data: "
                        + json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
                        + "\n\n"
                    )

                try:
                    async for event in handle.events:
                        count = event["completion_tokens"]
                        reason = _finish(event["finish_reason"])
                        choice = (
                            {
                                "index": 0,
                                "delta": {"content": event["text"]} if event["text"] else {},
                                "finish_reason": reason,
                            }
                            if chat
                            else {
                                "index": 0,
                                "text": event["text"],
                                "finish_reason": reason,
                                "logprobs": None,
                            }
                        )
                        yield frame(
                            {
                                **base,
                                "object": "chat.completion.chunk" if chat else "text_completion",
                                "choices": [choice],
                            }
                        )
                        if reason is not None:
                            finished = True
                            break
                    if not finished:
                        yield frame(
                            {
                                "error": {
                                    "message": "Service ended without a finish event.",
                                    "type": "server_error",
                                }
                            }
                        )
                    elif include_usage:
                        yield frame(
                            {
                                **base,
                                "object": "chat.completion.chunk" if chat else "text_completion",
                                "choices": [],
                                "usage": _usage(handle.prompt_tokens, count),
                            }
                        )
                except (ValueError, OverflowError, RuntimeError) as exc:
                    err = _service_error(exc)
                    yield frame({"error": {"message": err.message, "type": err.kind}})
                finally:
                    if not finished:
                        handle.cancel()
                yield "data: [DONE]\n\n"

            return EventStream(events(), handle, listener)

        async def collect():
            parts, count, reason = [], 0, None
            async for event in handle.events:
                parts.append(event["text"])
                count, reason = event["completion_tokens"], _finish(event["finish_reason"])
                if reason is not None:
                    break
            if reason is None:
                raise RuntimeError("Missing finish event")
            return "".join(parts), count, reason

        result = asyncio.create_task(collect())
        try:
            done, _ = await asyncio.wait({result, listener}, return_when=asyncio.FIRST_COMPLETED)
            if listener in done:
                handle.cancel()
                raise ApiError("Client disconnected.", 499)
            try:
                output, count, reason = result.result()
            except (ValueError, OverflowError, RuntimeError) as exc:
                handle.cancel()
                raise _service_error(exc) from exc
        finally:
            if not result.done():
                handle.cancel()
            for task in (result, listener):
                if not task.done():
                    task.cancel()
            await asyncio.gather(result, listener, return_exceptions=True)
        choice = {"index": 0, "finish_reason": reason}
        if chat:
            choice["message"] = {"role": "assistant", "content": output}
        else:
            choice.update(text=output, logprobs=None)
        return {
            **base,
            "object": "chat.completion" if chat else "text_completion",
            "choices": [choice],
            "usage": _usage(handle.prompt_tokens, count),
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        return await complete(request, True)

    @app.post("/v1/completions")
    async def completions(request: Request):
        return await complete(request, False)

    return app
