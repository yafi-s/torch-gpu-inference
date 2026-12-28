"""In-process driver tests. No model files, sockets or CUDA context required."""

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, decoders, models

from torch_gpu.engine import Engine
from torch_gpu.service import Handle, Service


class FakeDevice:
    def __init__(self, device):
        self.name = "test"

    def sample(self, runner):
        return {}

    def close(self):
        pass


class Codec:
    stop_ids = {6}

    def __init__(self):
        self.tokenizer = Tokenizer(
            models.WordLevel({"Ġ": 0, "Æ": 1, "A": 2, "B": 3, "C": 4, "D": 5, "E": 6})
        )
        self.tokenizer.decoder = decoders.ByteLevel()

    def encode(self, prompt):
        return [2, 3, 4]

    def decode(self, ids):
        return self.tokenizer.decode(ids)


class Driver:
    pages = 8
    page_size = 16
    max_context = 128
    max_batch = 1
    kv = SimpleNamespace(dtype="fp16")
    device = "cpu"

    def __init__(self, fail=False):
        self.model = SimpleNamespace(cfg=SimpleNamespace(vocab=7), codec=Codec(), path=Path("fake"))
        self.fail = fail

    def prefill(self, *args, **kw):
        return torch.eye(7)[[2]]

    def decode(self, ids, *args):
        if self.fail:
            raise RuntimeError("intentional device failure")
        return torch.eye(7)[[t + 1 for t in ids]]


def test_streaming_preserves_bursts_and_incomplete_utf8_tail():
    async def check():
        codec = Codec()
        request = SimpleNamespace(key="r", prompt=[1], output=[2, 3, 4], reason=None, limit=6)
        h = Handle(asyncio.get_running_loop(), request)
        h.deliver(request, codec)
        request.output.extend([0, 1])
        h.deliver(request, codec)
        request.reason = "cancelled"
        h.deliver(request, codec, new_token=False)
        items = [s async for s in h.events]
        assert "".join(i["text"] for i in items) == codec.decode(request.output)
        assert [i["completion_tokens"] for i in items] == [1, 2, 3, 4, 5, 5]
        assert items[-1]["finish_reason"] == "cancelled"

    asyncio.run(check())


@pytest.mark.parametrize("fail", [True, False])
def test_worker_close_and_failure_drop_references_and_publish_final_state(monkeypatch, fail):
    monkeypatch.setattr("torch_gpu.service.Telemetry", FakeDevice)
    service = Service(lambda: Engine(Driver(fail)))

    async def check():
        h = await service.submit(messages=None, prompt="test", max_tokens=5)
        events = []
        try:
            async for event in h.events:
                events.append(event)
        except RuntimeError as exc:
            assert fail and str(exc) == "GPU worker stopped"
        if not fail:
            assert "".join(x["text"] for x in events) == "ABCDE"
            assert events[-1]["finish_reason"] == "stop"

    try:
        asyncio.run(asyncio.wait_for(check(), timeout=5))
    finally:
        service.close()
    snap = service.snapshot()
    assert not snap["healthy"] and not service._handles
    assert snap["pool"]["busy"] == snap["stats"]["active"] == 0
    assert snap["stats"]["failed" if fail else "completed"] == 1
    assert not service.thread.is_alive()


def test_pending_job_is_dropped_before_admission(monkeypatch):
    monkeypatch.setattr("torch_gpu.service.Telemetry", FakeDevice)
    in_flight = threading.Event()
    release = threading.Event()
    driver = Driver()

    def slow(*args, **kwargs):
        in_flight.set()
        release.wait(4)
        return torch.eye(7)[[2]]

    driver.prefill = slow
    s = Service(lambda: Engine(driver))

    async def exercise():
        h = await s.submit(messages=None, prompt="active", max_tokens=1)
        assert await asyncio.to_thread(in_flight.wait, 2)
        future = asyncio.create_task(s.submit(messages=None, prompt="cancel", max_tokens=1))
        await asyncio.sleep(0)
        future.cancel()
        with pytest.raises(asyncio.CancelledError):
            await future
        release.set()
        assert len([i async for i in h.events]) == 1

    try:
        asyncio.run(asyncio.wait_for(exercise(), 6))
    finally:
        release.set()
        s.close()
    assert s.snapshot()["stats"]["completed"] == 1
