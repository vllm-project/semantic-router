"""Transparent OpenAI Chat Completions wrappers for sync, async and streaming calls."""

from __future__ import annotations

import copy
import inspect
import random
import time
import uuid
from datetime import datetime, timezone

REQUEST_FIELDS = {
    "messages",
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "seed",
    "stop",
    "response_format",
    "tools",
    "tool_choice",
}
TRANSPORT_FIELDS = {"model", "stream", "stream_options"}
SECRET_FIELDS = {
    "authorization",
    "api_key",
    "apikey",
    "access_token",
    "password",
    "secret",
}


def _clean(value):
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    if isinstance(value, dict):
        return {
            k: _clean(v)
            for k, v in value.items()
            if k.lower().replace("-", "_") not in SECRET_FIELDS
        }
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


class Capture:
    def __init__(self, exporter, content, redactor=None, tags=None, sample_rate=1.0):
        self.exporter = exporter
        self.content = content
        self.redactor = redactor
        self.tags = dict(tags or {})
        self.sample_rate = sample_rate

    def begin(self, kwargs):
        if self.sample_rate < 1 and random.random() >= self.sample_rate:
            return None
        try:
            record = Record(self, kwargs)
        except Exception:
            self.exporter.drop("capture_initialization_failed")
            record = None
        return record


class Record:
    def __init__(self, capture, kwargs):
        self.capture = capture
        self.start = time.monotonic()
        self.finished = False
        self.parts = []
        self.content_bytes = 0
        self.truncated = False
        self.ttft = None
        self.finish_reason = None
        self.usage = None
        identity = uuid.uuid4().hex
        self.event = {
            "schema_version": "sr-workload-v1",
            "event_id": identity,
            "trace_id": identity,
            "span_id": identity,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model": kwargs.get("model", "unknown"),
            "capture_content": capture.content,
            "tags": capture.tags,
        }
        if capture.content:
            self.event["request"] = _clean(
                copy.deepcopy({k: v for k, v in kwargs.items() if k in REQUEST_FIELDS})
            )
            self.event["request_has_unsupported_options"] = bool(
                set(kwargs) - REQUEST_FIELDS - TRANSPORT_FIELDS
            )

    def chunk(self, chunk):
        try:
            value = _clean(chunk)
            if value.get("usage") is not None:
                self.usage = value["usage"]
            choices = value.get("choices") or []
            if choices:
                first = choices[0]
                self.finish_reason = first.get("finish_reason") or self.finish_reason
                content = first.get("delta", {}).get("content")
                if content:
                    if self.ttft is None:
                        self.ttft = (time.monotonic() - self.start) * 1000
                    if self.capture.content:
                        self.content_bytes += len(content.encode())
                        if self.content_bytes <= 128 * 1024:
                            self.parts.append(content)
                        else:
                            self.truncated = True
        except Exception:
            self.truncated = True

    def finish(self, response=None, error=None, stream=False):
        if self.finished:
            return
        self.finished = True
        try:
            event = self.event
            event["duration_ms"] = (time.monotonic() - self.start) * 1000
            event["status"] = "error" if error else "completed"
            if error:
                # Provider exception messages can include private requests/credentials.
                event["error_type"] = type(error).__name__
            if stream:
                if not error and (
                    not self.finish_reason
                    or self.finish_reason != "stop"
                    or self.truncated
                ):
                    event["status"] = "partial"
                event["usage"] = self.usage
                event["ttft_ms"] = self.ttft
                if self.capture.content:
                    event["response"] = {
                        "content": "".join(self.parts),
                        "finish_reason": self.finish_reason,
                    }
            elif response is not None:
                value = _clean(response)
                event["usage"] = value.get("usage")
                if self.capture.content:
                    event["response"] = value
                choices = value.get("choices") or []
                if not choices or choices[0].get("finish_reason") != "stop":
                    event["status"] = "partial"
            if self.capture.redactor:
                event = self.capture.redactor(copy.deepcopy(event))
            self.capture.exporter.submit(event)
        except Exception:
            self.capture.exporter.drop("capture_or_redaction_failed")


class Proxy:
    def __init__(self, wrapped, overrides):
        self._wrapped = wrapped
        self._overrides = overrides

    def __getattr__(self, name):
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._wrapped, name)

    def __enter__(self):
        self._wrapped.__enter__()
        return self

    def __exit__(self, *args):
        return self._wrapped.__exit__(*args)

    async def __aenter__(self):
        await self._wrapped.__aenter__()
        return self

    async def __aexit__(self, *args):
        return await self._wrapped.__aexit__(*args)


class Stream(Proxy):
    def __init__(self, wrapped, record):
        super().__init__(wrapped, {})
        self.record = record

    def __iter__(self):
        return self

    def __next__(self):
        try:
            chunk = next(self._wrapped)
        except StopIteration:
            self.record.finish(stream=True)
            raise
        except BaseException as error:
            self.record.finish(error=error, stream=True)
            raise
        self.record.chunk(chunk)
        return chunk

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            chunk = await self._wrapped.__anext__()
        except StopAsyncIteration:
            self.record.finish(stream=True)
            raise
        except BaseException as error:
            self.record.finish(error=error, stream=True)
            raise
        self.record.chunk(chunk)
        return chunk

    def close(self):
        try:
            result = self._wrapped.close()
        except BaseException:
            self.record.finish(stream=True)
            raise
        if inspect.isawaitable(result):

            async def finish_close():
                try:
                    return await result
                finally:
                    self.record.finish(stream=True)

            return finish_close()
        self.record.finish(stream=True)
        return result

    async def aclose(self):
        result = self.close()
        if inspect.isawaitable(result):
            await result

    def __exit__(self, *args):
        try:
            return self._wrapped.__exit__(*args)
        finally:
            self.record.finish(stream=True)

    async def __aexit__(self, *args):
        try:
            return await self._wrapped.__aexit__(*args)
        finally:
            self.record.finish(stream=True)


def wrap(client, capture):
    original = client.chat.completions.create

    def create(*args, **kwargs):
        record = capture.begin(kwargs)
        try:
            response = original(*args, **kwargs)
        except BaseException as error:
            if record:
                record.finish(error=error)
            raise
        if not record:
            return response
        if kwargs.get("stream"):
            return Stream(response, record)
        record.finish(response)
        return response

    async def create_async(*args, **kwargs):
        record = capture.begin(kwargs)
        try:
            response = await original(*args, **kwargs)
        except BaseException as error:
            if record:
                record.finish(error=error)
            raise
        if not record:
            return response
        if kwargs.get("stream"):
            return Stream(response, record)
        record.finish(response)
        return response

    completions = Proxy(
        client.chat.completions,
        {
            "create": (
                create_async
                if inspect.iscoroutinefunction(inspect.unwrap(original))
                else create
            )
        },
    )
    return Proxy(client, {"chat": Proxy(client.chat, {"completions": completions})})
