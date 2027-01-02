"""Bounded, best-effort background delivery with observable loss."""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
import http.client
import urllib.error
import urllib.request
from urllib.parse import urlsplit

LOG = logging.getLogger("sr_eval")
MAX_BATCH_SIZE = 100
MAX_ATTEMPTS = 3


class Exporter:
    def __init__(self, endpoint, token, *, capacity=1000, batch_size=50, timeout=5):
        url = urlsplit(endpoint)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
        ):
            raise ValueError(
                "endpoint must be an HTTP(S) URL without credentials, query or fragment"
            )
        if not token or not token.startswith("srw_"):
            raise ValueError("Set SR_EVAL_TOKEN to the project's ingest token")
        if (
            not 1 <= batch_size <= MAX_BATCH_SIZE
            or capacity < batch_size
            or timeout <= 0
        ):
            raise ValueError("invalid exporter queue, batch or timeout settings")
        self.url = endpoint.rstrip("/") + "/api/sr-bench/v1/capture/traces"
        self.token = token
        self.timeout = timeout
        self.batch_size = batch_size
        self.queue = queue.Queue(maxsize=capacity)
        self.closed = threading.Event()
        self.condition = threading.Condition()
        self.counts = {
            "queued": 0,
            "delivered": 0,
            "dropped": 0,
            "retries": 0,
            "pending": 0,
        }
        self.last_error = None
        self.thread = threading.Thread(
            target=self._run, name="sr-eval-exporter", daemon=True
        )
        self.thread.start()

    def submit(self, event):
        # Serialize now so application mutation cannot change a queued request.
        try:
            data = json.dumps(event, allow_nan=False, ensure_ascii=False).encode()
            if len(data) > 256 * 1024:
                raise ValueError("event_too_large")
        except (TypeError, ValueError, RecursionError):
            self.drop("event_not_serializable_or_too_large")
            return
        with self.condition:
            if self.closed.is_set():
                self.drop("exporter_closed")
                return
            try:
                self.queue.put_nowait(data)
            except queue.Full:
                self.drop("queue_full")
            else:
                self.counts["queued"] += 1
                self.counts["pending"] += 1

    def drop(self, reason):
        with self.condition:
            self.counts["dropped"] += 1
            self.last_error = reason
            if self.counts["dropped"] == 1 or self.counts["dropped"] % 100 == 0:
                LOG.warning(
                    "sr_eval dropped capture events: %s (inspect sr_eval.status())",
                    reason,
                )

    def status(self):
        with self.condition:
            return {
                **self.counts,
                "last_error": self.last_error,
                "closed": self.closed.is_set(),
            }

    def flush(self, timeout=10):
        deadline = time.monotonic() + timeout
        with self.condition:
            while self.counts["pending"]:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self.condition.wait(remaining)
            return True

    def close(self, timeout=10):
        with self.condition:
            self.closed.set()
        return self.flush(timeout)

    def _send(self, batch):
        body = b'{"events":[' + b",".join(batch) + b"]}"
        for attempt in range(MAX_ATTEMPTS):
            request = urllib.request.Request(
                self.url,
                data=body,
                headers={
                    "Authorization": "Bearer " + self.token,
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                # Disable redirects: the ingest credential must stay on this origin.
                opener = urllib.request.build_opener(_NoRedirect)
                with opener.open(request, timeout=self.timeout) as response:
                    result = json.loads(response.read(8192))
                    if not isinstance(result, dict) or result.get("accepted") != len(
                        batch
                    ):
                        return False, "invalid_ingest_acknowledgment"
                return True, None
            except urllib.error.HTTPError as exc:
                reason = f"ingest_http_{exc.code}"
                if exc.code not in {408, 429, 500, 502, 503, 504}:
                    return False, reason
            except (OSError, ValueError, http.client.IncompleteRead):
                reason = "ingest_unreachable_or_invalid_response"
            if attempt + 1 < MAX_ATTEMPTS:
                with self.condition:
                    self.counts["retries"] += 1
                time.sleep(0.25 * 2**attempt)
        return False, reason

    def _run(self):
        while not self.closed.is_set() or not self.queue.empty():
            try:
                batch = [self.queue.get(timeout=0.1)]
            except queue.Empty:
                continue
            size = len(batch[0])
            while len(batch) < self.batch_size and size < 1024 * 1024:
                try:
                    item = self.queue.get_nowait()
                except queue.Empty:
                    break
                batch.append(item)
                size += len(item)
            ok, reason = self._send(batch)
            with self.condition:
                self.counts["delivered" if ok else "dropped"] += len(batch)
                self.counts["pending"] -= len(batch)
                if not ok:
                    self.last_error = reason
                    LOG.warning(
                        "sr_eval could not deliver %d events: %s", len(batch), reason
                    )
                self.condition.notify_all()
            for _ in batch:
                self.queue.task_done()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None
