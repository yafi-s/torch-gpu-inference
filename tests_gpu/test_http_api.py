import asyncio
import json

import httpx
import pytest

from torch_gpu.http_api import BODY_LIMIT, ApiError, _submit_connected, create_app


class Handle:
    id = "req-test"
    prompt_tokens = 3

    def __init__(self, blocked=False):
        self.cancelled = False
        self.blocked = blocked
        self.events = self.generate()

    async def generate(self):
        if self.blocked:
            await asyncio.Event().wait()
        yield {"text": "Hello", "finish_reason": None, "completion_tokens": 1}
        yield {"text": " world", "finish_reason": "length", "completion_tokens": 2}

    def cancel(self):
        self.cancelled = True


class Service:
    def __init__(self):
        self.calls = []
        self.handle = None
        self.failure = None
        self.blocked = False

    def snapshot(self):
        return {"model": "tiny-local", "max_output": 128, "max_context": 1024}

    async def command(self, action, data):
        self.calls.append((action, data))
        if self.failure:
            raise self.failure
        return {"ok": True}

    async def submit(self, **kwargs):
        self.calls.append(("submit", kwargs))
        if self.failure:
            raise self.failure
        self.handle = Handle(self.blocked)
        return self.handle


def run_client(scenario):
    async def main():
        service = Service()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(service)), base_url="http://testserver"
        ) as client:
            await scenario(client, service)

    asyncio.run(main())


def test_routes_and_commands():
    async def scenario(client, service):
        assert (await client.get("/health")).json() == {"status": "ok"}
        assert (await client.get("/v1/models")).json()["data"][0]["id"] == "tiny-local"
        assert (await client.get("/api/state")).json()["max_context"] == 1024
        for path, payload, action in [
            ("policy", {"policy": "fifo"}, "policy"),
            ("tuning", {"packing": False, "lookahead": 0}, "tuning"),
            ("tuning", {"packing": True, "lookahead": 7, "reservation": "elastic"}, "tuning"),
            ("clear", {}, "clear"),
            ("cancel", {"id": "req-test"}, "cancel"),
            ("workload", {"pattern": "mixed", "count": 4, "max_tokens": 12}, "workload"),
        ]:
            assert (await client.post("/api/" + path, json=payload)).status_code == 200
            assert service.calls[-1] == (action, payload)
        bad = {"packing": True, "lookahead": 7, "reservation": "bogus"}
        assert (await client.post("/api/tuning", json=bad)).status_code == 400
        page = await client.get("/")
        assert page.status_code == 200
        assert "script-src 'self'" in page.headers["content-security-policy"]
        assert (await client.get("/dashboard.js")).status_code == 200
        assert (await client.get("/dashboard.css")).status_code == 200

    run_client(scenario)


def test_completion_and_stream():
    async def scenario(client, service):
        r = await client.post(
            "/v1/chat/completions",
            headers={"X-Tenant": "demo"},
            json={"model": "local", "messages": [{"role": "user", "content": "Hi"}], "seed": 7},
        )
        assert r.status_code == 200
        assert r.json()["choices"][0]["message"]["content"] == "Hello world"
        assert r.json()["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
        assert service.calls[-1][1]["tenant"] == "demo"
        assert service.calls[-1][1]["max_tokens"] == 64
        for path, payload in [
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}]}),
            ("/v1/completions", {"prompt": "Hi"}),
        ]:
            r = await client.post(
                path, json={**payload, "stream": True, "stream_options": {"include_usage": True}}
            )
            assert r.status_code == 200
            assert r.headers["content-type"].startswith("text/event-stream")
            frames = [line[6:] for line in r.text.splitlines() if line.startswith("data: ")]
            assert frames[-1] == "[DONE]"
            parsed = [json.loads(frame) for frame in frames[:-1]]
            assert parsed[1]["choices"][0]["finish_reason"] == "length"
            assert parsed[2]["choices"] == [] and parsed[2]["usage"]["total_tokens"] == 5
            assert not service.handle.cancelled
        r = await client.post("/v1/completions", json={"prompt": "Hi"})
        assert r.json()["choices"][0]["text"] == "Hello world"

    run_client(scenario)


def test_validation_and_security():
    async def scenario(client, service):
        for payload in [
            {"prompt": "hi", "n": 2},
            {"prompt": "hi", "temperature": 3},
            {"prompt": "hi", "max_tokens": True},
            {"prompt": "hi", "model": "other"},
            {"prompt": "hi", "top_p": 0},
            {"prompt": "hi", "stream": "true"},
            {"prompt": "hi", "stream_options": {}},
            {"prompt": ["hi"]},
        ]:
            assert (await client.post("/v1/completions", json=payload)).status_code == 400
        assert (
            await client.post(
                "/v1/chat/completions", json={"messages": [{"role": "tool", "content": "x"}]}
            )
        ).status_code == 400
        assert (
            await client.post(
                "/api/workload", json={"pattern": "mixed", "count": 17, "max_tokens": 1}
            )
        ).status_code == 400
        assert (await client.post("/api/clear", content="{}")).status_code == 415
        assert (
            await client.post(
                "/api/clear", content="{", headers={"Content-Type": "application/json"}
            )
        ).status_code == 400
        assert (await client.get("/health", headers={"Host": "evil.example"})).status_code == 403
        assert (
            await client.post("/api/clear", json={}, headers={"Origin": "https://evil.example"})
        ).status_code == 403
        assert (
            await client.post("/api/clear", json={}, headers={"Origin": "http://testserver"})
        ).status_code == 200
        assert (
            await client.post("/api/clear", json={}, headers={"Sec-Fetch-Site": "cross-site"})
        ).status_code == 403
        assert (await client.post("/api/clear", content=b"x" * (BODY_LIMIT + 1))).status_code == 413

        async def chunks():
            yield b"x" * BODY_LIMIT
            yield b"x"

        assert (await client.post("/api/clear", content=chunks())).status_code == 413

    run_client(scenario)


@pytest.mark.parametrize(
    "failure,status", [(ValueError("bad"), 400), (OverflowError(), 503), (RuntimeError(), 500)]
)
def test_service_errors(failure, status):
    async def scenario(client, service):
        service.failure = failure
        for path, payload in [("/api/clear", {}), ("/v1/completions", {"prompt": "hi"})]:
            response = await client.post(path, json=payload)
            assert response.status_code == status
            assert "error" in response.json()

    run_client(scenario)


@pytest.mark.parametrize("stream", [False, True])
def test_disconnect_cancels_waiting_request(stream):
    async def scenario():
        service = Service()
        service.blocked = True
        app = create_app(service)
        queue = asyncio.Queue()
        body = json.dumps({"prompt": "hi", "stream": stream}).encode()
        await queue.put({"type": "http.request", "body": body, "more_body": False})
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/completions",
            "raw_path": b"/v1/completions",
            "query_string": b"",
            "headers": [(b"host", b"testserver"), (b"content-type", b"application/json")],
            "client": ("127.0.0.1", 1234),
            "server": ("testserver", 80),
        }

        async def send(message):
            pass

        receiving = 0

        async def receive():
            nonlocal receiving
            receiving += 1
            try:
                assert receiving == 1, "Concurrent ASGI receive calls"
                return await queue.get()
            finally:
                receiving -= 1

        task = asyncio.create_task(app(scope, receive, send))
        for _ in range(100):
            if service.handle is not None:
                break
            await asyncio.sleep(0.001)
        assert service.handle is not None
        await queue.put({"type": "http.disconnect"})
        await asyncio.wait_for(task, 2)
        assert service.handle.cancelled
        assert receiving == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("stream", [False, True])
def test_disconnect_cancels_pending_submission(stream):
    async def scenario():
        class BackloggedService(Service):
            def __init__(self):
                super().__init__()
                self.started = asyncio.Event()
                self.cancelled = asyncio.Event()

            async def submit(self, **kwargs):
                self.started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    self.cancelled.set()

        service = BackloggedService()
        queue = asyncio.Queue()
        body = json.dumps({"prompt": "hi", "stream": stream}).encode()
        await queue.put({"type": "http.request", "body": body, "more_body": False})
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/completions",
            "raw_path": b"/v1/completions",
            "query_string": b"",
            "headers": [(b"host", b"testserver"), (b"content-type", b"application/json")],
            "client": ("127.0.0.1", 1234),
            "server": ("testserver", 80),
        }

        async def send(message):
            pass

        task = asyncio.create_task(create_app(service)(scope, queue.get, send))
        try:
            await asyncio.wait_for(service.started.wait(), 1)
            await queue.put({"type": "http.disconnect"})
            await asyncio.wait_for(service.cancelled.wait(), 0.3)
            await asyncio.wait_for(task, 1)
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


def test_extreme_numbers_and_invalid_unicode():
    async def scenario(client, service):
        headers = {"Content-Type": "application/json"}
        for field in ("temperature", "top_p"):
            body = '{"prompt":"hi","' + field + '":' + "9" * 1000 + "}"
            assert (
                await client.post("/v1/completions", content=body, headers=headers)
            ).status_code == 400
            body = '{"prompt":"hi","' + field + '":1e9999}'
            assert (
                await client.post("/v1/completions", content=body, headers=headers)
            ).status_code == 400
        for path, body in [
            ("/v1/completions", '{"prompt":"\\ud800"}'),
            ("/v1/chat/completions", '{"messages":[{"role":"user","content":"\\ud800"}]}'),
            ("/api/cancel", '{"id":"\\ud800"}'),
            ("/api/clear", '{"\\ud800":1}'),
        ]:
            assert (await client.post(path, content=body, headers=headers)).status_code == 400

    run_client(scenario)


def test_simultaneous_submission_and_disconnect_releases_handle():
    async def scenario():
        service = Service()

        async def disconnected():
            return {"type": "http.disconnect"}

        with pytest.raises(ApiError) as exc:
            await _submit_connected(service, {}, disconnected)
        assert exc.value.status == 499
        assert service.handle.cancelled

    asyncio.run(scenario())


def test_cancelled_request_cleans_up_submission_and_listener():
    async def scenario():
        started, listening = asyncio.Event(), asyncio.Event()
        submit_stopped, receive_stopped = asyncio.Event(), asyncio.Event()
        handle = Handle()

        class ServiceReturningDuringCancellation:
            async def submit(self, **kwargs):
                started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    return handle
                finally:
                    submit_stopped.set()

        async def receive():
            listening.set()
            try:
                await asyncio.Event().wait()
            finally:
                receive_stopped.set()

        task = asyncio.create_task(
            _submit_connected(ServiceReturningDuringCancellation(), {}, receive)
        )
        await asyncio.wait_for(started.wait(), 1)
        await asyncio.wait_for(listening.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert submit_stopped.is_set() and receive_stopped.is_set() and handle.cancelled

    asyncio.run(scenario())
