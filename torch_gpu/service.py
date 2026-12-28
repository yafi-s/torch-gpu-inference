"""Bounded HTTP-to-CUDA handoff. One owner mutates both the page table and the GPU."""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import queue
import threading
import time
from collections import deque

import torch
from tokenizers.decoders import DecodeStream

from .engine import Engine

LOG = logging.getLogger(__name__)


class Telemetry:
    """NVML device totals include other applications. No subprocess per sample."""

    def __init__(self, device):
        self.api = self.handle = None
        self.device = device
        self.name = torch.cuda.get_device_name(device)
        try:
            import pynvml

            pynvml.nvmlInit()
            self.api = pynvml
            props = torch.cuda.get_device_properties(device)
            uid = str(getattr(props, "uuid", ""))
            if uid:
                self.handle = pynvml.nvmlDeviceGetHandleByUUID("GPU-" + uid.removeprefix("GPU-"))
            elif pynvml.nvmlDeviceGetCount() == 1:
                self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            LOG.info("NVML telemetry unavailable", exc_info=True)

    def sample(self, runner):
        out = dict(
            used_mib=None,
            total_mib=None,
            util_pct=None,
            temp_c=None,
            power_w=None,
            kv_mib=round(runner.kv.nbytes / 2**20, 2),
            allocated_mib=round(torch.cuda.memory_allocated(self.device) / 2**20, 2),
            reserved_mib=round(torch.cuda.memory_reserved(self.device) / 2**20, 2),
        )
        if self.handle is None:
            return out
        api, h = self.api, self.handle
        try:
            mem = api.nvmlDeviceGetMemoryInfo(h)
            out.update(used_mib=round(mem.used / 2**20), total_mib=round(mem.total / 2**20))
        except api.NVMLError:
            pass
        for key, fn in [
            ("util_pct", lambda: api.nvmlDeviceGetUtilizationRates(h).gpu),
            ("temp_c", lambda: api.nvmlDeviceGetTemperature(h, api.NVML_TEMPERATURE_GPU)),
            ("power_w", lambda: round(api.nvmlDeviceGetPowerUsage(h) / 1000, 1)),
        ]:
            try:
                out[key] = fn()
            except api.NVMLError:
                pass
        return out

    def close(self):
        if self.api is not None:
            self.api.nvmlShutdown()


class Handle:
    """The request has a hard token limit, bounding the size of this mailbox."""

    def __init__(self, loop, request):
        self.id = request.key
        self.prompt_tokens = len(request.prompt)
        self.loop = loop
        self.output = asyncio.Queue(maxsize=request.limit + 1)
        self.events = self._events()
        self.abandoned = threading.Event()
        self.decoder = DecodeStream(skip_special_tokens=True)
        self.emitted = ""
        self.delivered = 0

    def cancel(self):
        self.abandoned.set()

    async def _events(self):
        while True:
            event = await self.output.get()
            if isinstance(event, Exception):
                raise event
            yield event
            if event["finish_reason"]:
                break

    def post(self, data):
        if not self.abandoned.is_set() and not self.loop.is_closed():
            try:
                self.loop.call_soon_threadsafe(self.output.put_nowait, data)
            except RuntimeError:
                self.abandoned.set()

    def deliver(self, r, codec, *, new_token=True):
        if not new_token:
            final = codec.decode(r.output[: self.delivered])
            tail = final[len(self.emitted) :] if final.startswith(self.emitted) else ""
            self.post(
                {"text": tail, "finish_reason": r.reason, "completion_tokens": self.delivered}
            )
            return
        for token in r.output[self.delivered :]:
            self.delivered += 1
            text = self.decoder.step(codec.tokenizer, token) or ""
            self.emitted += text
            reason = r.reason if self.delivered == len(r.output) else None
            if reason:
                # DecodeStream can buffer the tail of an incomplete UTF-8 sequence.
                final = codec.decode(r.output)
                if final.startswith(self.emitted):
                    text += final[len(self.emitted) :]
            self.post({"text": text, "finish_reason": reason, "completion_tokens": self.delivered})


def demo_prompts(codec, pattern, count, budget):
    """Real requests for the dashboard. No recorded or synthetic metrics."""
    if pattern not in ("shared", "distinct", "mixed") or not 1 <= count <= 16:
        raise ValueError("bad workload")
    examples = [
        "a database",
        "a scheduler",
        "a bicycle",
        "a telescope",
        "an elevator",
        "a computer",
        "a camera",
        "a microphone",
        "a forest",
        "a telescope lens",
        "a transistor",
        "a car engine",
        "a library",
        "a clock",
        "a train",
        "a rocket",
    ]
    result = []
    for i, topic in enumerate(examples[:count]):
        share = pattern == "shared" or (pattern == "mixed" and i % 3 != 0)
        key = "shared" if share else f"independent {i}"
        guide = (
            f"Notebook {key}. You are a patient engineering instructor. "
            "Explain an everyday mechanism with precise language. Connect each part "
            "to its purpose, and show how the parts work together. "
            "Give a concrete example and describe one failure mode. "
            "Use a short first sentence and then add detail. "
            "Prefer everyday words, do not use jargon where a common term would do. "
            "Use one short paragraph. Address the reader directly. "
            "The audience includes people learning the subject for the first time. "
            "Be concise, specific, and practical."
        )
        question = f"How does {topic} work?"
        tokens = codec.chat(
            [{"role": "system", "content": guide}, {"role": "user", "content": question}]
        )
        if len(tokens) > budget:
            tokens = codec.chat([{"role": "user", "content": question}])
        result.append(tokens)
    return result


class Service:
    """An in-process, single-GPU worker. Never run multiple Uvicorn workers."""

    def __init__(self, factory):
        self.factory = factory
        self._jobs = queue.Queue(maxsize=128)
        self._published = {}
        self._history = deque(maxlen=480)
        self._handles = {}
        self._init = concurrent.futures.Future()
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._worker, name="torch-gpu-driver", daemon=True)
        self.thread.start()
        self._init.result()

    def snapshot(self):
        # Snapshots are published by reference only after all fields are set.
        return self._published

    def close(self):
        self._stop.set()
        self.thread.join()

    async def _send(self, action, data):
        job = concurrent.futures.Future()
        if self._stop.is_set():
            raise RuntimeError("GPU driver unavailable")
        try:
            self._jobs.put_nowait(
                (action, data, job, asyncio.get_running_loop(), time.perf_counter())
            )
        except queue.Full as exc:
            raise OverflowError("driver mailbox full") from exc
        if self._stop.is_set():
            job.cancel()
            raise RuntimeError("GPU driver unavailable")
        async_job = asyncio.wrap_future(job)
        try:
            return await asyncio.shield(async_job)
        except asyncio.CancelledError:
            if not job.cancel():

                def drop_handle(f):
                    if (
                        not f.cancelled()
                        and f.exception() is None
                        and isinstance(f.result(), Handle)
                    ):
                        f.result().cancel()

                job.add_done_callback(drop_handle)
            raise

    async def command(self, action, data):
        return await self._send(action, data)

    async def submit(self, **fields):
        return await self._send("submit", fields)

    def _dispatch(self, engine, action, data, loop, submitted):
        if action == "submit":
            messages = data.pop("messages")
            prompt = data.pop("prompt")
            tokens = (
                engine.codec.chat(messages) if messages is not None else engine.codec.encode(prompt)
            )
            request = engine.submit(tokens, data.pop("max_tokens"), submitted=submitted, **data)
            handle = self._handles[request.key] = Handle(loop, request)
            return handle
        if action == "cancel":
            key = data["id"]
            r = engine.waiting.get(key) or engine.active.get(key)
            cancelled = engine.cancel(key)
            if cancelled and (handle := self._handles.pop(key, None)):
                handle.deliver(r, engine.codec, new_token=False)
            return {"cancelled": cancelled, "id": key}
        if action == "tuning":
            engine.tune(data["packing"], data["lookahead"], data.get("reservation"))
            return {
                "packing": engine.pack_prompts,
                "lookahead": engine.lookahead,
                "reservation": engine.reservation,
            }
        if action == "policy":
            engine.controller.switch(data["policy"])
            return {"policy": engine.controller.policy}
        if action == "clear":
            if engine.busy:
                raise ValueError("wait for active and queued requests before clearing cached pages")
            engine.clear()
            return {"cleared": True}
        if action == "workload":
            n, limit = data["count"], data["max_tokens"]
            if n + len(engine.waiting) + len(engine.active) > engine.max_pending:
                raise OverflowError("insufficient queue capacity")
            tokens = demo_prompts(
                engine.codec, data["pattern"], n, engine.runner.max_context - limit
            )
            for ids in tokens:
                engine.check(ids, limit, "demo")
            ids = [engine.submit(t, limit, tenant="demo", submitted=submitted).key for t in tokens]
            return {"accepted": len(ids), "ids": ids}
        raise ValueError("unknown driver command")

    def _publish(self, engine, sensor):
        s = engine.snapshot()
        stats = s["stats"]
        row = {k: stats[k] for k in ("tokens_s", "ttft_p95_ms", "active", "queued")}
        row.update(time=s["time"], busy=s["pool"]["busy"])
        if not self._history or row["time"] - self._history[-1]["time"] >= 0.2:
            self._history.append(row)
        s.update(
            gpu=sensor.sample(engine.runner),
            device=sensor.name,
            history=list(self._history),
            healthy=not engine.failed,
        )
        self._published = s

    def _serve(self, engine: Engine, sensor):
        last = time.perf_counter()
        while not self._stop.is_set():
            active_before = engine.busy
            commands = False
            for i in range(16):
                try:
                    action, data, job, loop, submitted = self._jobs.get(
                        timeout=0.25 if not i and not engine.busy else 0
                    )
                except queue.Empty:
                    break
                if not job.set_running_or_notify_cancel():
                    continue
                try:
                    response = self._dispatch(engine, action, data, loop, submitted)
                    commands = commands or action != "submit"
                    job.set_result(response)
                except Exception as exc:
                    job.set_exception(exc)
            for key, handle in list(self._handles.items()):
                if handle.abandoned.is_set():
                    engine.cancel(key)
                    del self._handles[key]
            if engine.busy:
                for req in engine.step():
                    h = self._handles.get(req.key)
                    if h is not None:
                        h.deliver(req, engine.codec)
                        if req.reason:
                            del self._handles[req.key]
            if (
                time.perf_counter() - last >= 0.23
                or commands
                or active_before != engine.busy
                or engine.count["generated"] != self._published["stats"]["generated"]
                and not engine.busy
            ):
                self._publish(engine, sensor)
                last = time.perf_counter()

    def _worker(self):
        engine = sensor = None
        try:
            with torch.inference_mode():
                engine = self.factory()
                sensor = Telemetry(engine.runner.device)
                self._publish(engine, sensor)
                self._init.set_result(True)
                self._serve(engine, sensor)
        except Exception as exc:
            if not self._init.done():
                self._init.set_exception(exc)
            else:
                LOG.exception("GPU worker stopped")
        finally:
            self._stop.set()
            if self._published:
                self._published = dict(self._published, healthy=False)
            for h in self._handles.values():
                h.post(RuntimeError("GPU worker stopped"))
            self._handles.clear()
            while True:
                try:
                    _, _, job, _, _ = self._jobs.get_nowait()
                except queue.Empty:
                    break
                if job.set_running_or_notify_cancel():
                    job.set_exception(RuntimeError("GPU worker stopped"))
            if engine is not None:
                try:
                    for key in list(engine.waiting) + list(engine.active):
                        engine.cancel(key)
                    if self._published:
                        # Retain the last device sample even if the device can
                        # no longer be queried. Page ownership is CPU state.
                        self._published = {**self._published, **engine.snapshot(), "healthy": False}
                except Exception:
                    LOG.exception("Failed to publish the final snapshot")
                finally:
                    try:
                        engine.close()
                        close = getattr(engine.runner.model, "close", None)
                        if close is not None:
                            close()
                    except Exception:
                        LOG.exception("Failed to close the page pool")
            if sensor is not None:
                try:
                    sensor.close()
                except Exception:
                    LOG.exception("Failed to close telemetry")
