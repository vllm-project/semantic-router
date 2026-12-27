"""Opt-in, process-local reuse for a frozen, deterministic model-runtime socket.

Only replay workers use the private socket. Routing, session updates and threshold
comparisons still run in the native router for every request of every candidate.
"""

import hashlib
import json
import socket
import socketserver
import tempfile
import threading
import time
from collections import Counter, OrderedDict
from contextlib import contextmanager
from http import HTTPStatus
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler
from pathlib import Path


def _key(path, headers, request):
    # Only transport deadlines vary during replay. Keep all input limits,
    # task IDs and question order, so a hit needs no result rewriting.
    try:
        doc = json.loads(request)
        tasks = (
            [doc] if path == "/v1/decisions" else [t["decisions"] for t in doc["tasks"]]
        )
        for task in tasks:
            options = task.get("options", {})
            if "deadline_ms" in options:
                if options["deadline_ms"] <= 0:
                    return None
                del options["deadline_ms"]
        return hashlib.sha256(
            json.dumps([path, headers, doc], allow_nan=False).encode()
        ).digest()
    except (KeyError, ValueError, TypeError, AttributeError):
        return None


def _complete(path, request, response):
    try:
        query = json.loads(request)
        reply = json.loads(response)
        if path == "/v1/decisions":
            return _answers(query, reply)
        return bool(query["tasks"]) and all(
            result["status"] == HTTPStatus.OK
            and result["id"] == task["id"]
            and not result.get("error")
            and _answers(task["decisions"], result["decisions"])
            for task, result in zip(query["tasks"], reply["results"], strict=True)
        )
    except (KeyError, ValueError, TypeError, AttributeError):
        return False


def _answers(query, reply):
    questions = query["questions"]
    answers = reply["answers"]
    return (
        bool(questions)
        and isinstance(questions, dict)
        and query["model"] == reply["model"]
        and not query.get("states")
        and not reply.get("error")
        and isinstance(answers, dict)
        and questions.keys() == answers.keys()
        and all(
            isinstance(a, dict)
            and not (a.get("error") or a.get("reason"))
            and any(a.get(k) is not None for k in ("noul", "choice", "score"))
            for a in answers.values()
        )
    )


class Decisions:
    """Bound retained bytes and coalesce identical concurrent calls."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.items = OrderedDict()
        self.stats = Counter()
        self.lock = threading.Condition()
        self.pending = set()

    def resolve(self, path, headers, body, fetch):
        key = _key(path, headers, body)
        if key is None:
            return fetch()
        waited = time.monotonic()
        with self.lock:
            self.lock.wait_for(lambda: key not in self.pending)
            self.stats["wait_s"] += time.monotonic() - waited
            if key in self.items:
                self.stats["hits"] += 1
                self.items.move_to_end(key)
                return self.items[key]
            self.pending.add(key)
            self.stats["misses"] += 1
        start = time.monotonic()
        try:
            result = fetch()
            code, media, data = result
            if (
                code == HTTPStatus.OK
                and media.partition(";")[0] == "application/json"
                and len(data) <= self.capacity
                and _complete(path, body, data)
            ):
                with self.lock:
                    self.items[key] = result
                    self.stats["bytes"] += len(data)
                    while self.stats["bytes"] > self.capacity:
                        self.stats["bytes"] -= len(self.items.popitem(last=False)[1][2])
            else:
                with self.lock:
                    self.stats["not_stored"] += 1
            return result
        finally:
            with self.lock:
                self.stats["inference_s"] += time.monotonic() - start
                self.pending.remove(key)
                self.lock.notify_all()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def exchange(self):
        if "Transfer-Encoding" in self.headers or len(set(self.headers)) != len(
            self.headers
        ):
            self.send_error(400)
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length < 0:
            self.send_error(400)
            return
        body = self.rfile.read(length)
        headers = {
            k.lower(): v
            for k, v in self.headers.items()
            if k.lower() not in ("connection", "accept-encoding", "content-length")
        }

        def fetch():
            connection = HTTPConnection("localhost", timeout=180)
            try:
                connection.sock = socket.socket(socket.AF_UNIX)
                connection.sock.settimeout(connection.timeout)
                connection.sock.connect(self.server.upstream)
                connection.request(self.command, self.path, body, headers)
                reply = connection.getresponse()
                return reply.status, reply.getheader("Content-Type", ""), reply.read()
            finally:
                connection.close()

        if (
            self.command == "POST"
            and self.path in ("/v1/decisions", "/v1/bundle")
            and not {"authorization", "cookie", "x-api-key"}.intersection(headers)
        ):
            code, media, data = self.server.cache.resolve(
                self.path, headers, body, fetch
            )
        else:
            code, media, data = fetch()
        self.send_response(code)
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.exchange()

    def do_POST(self):
        self.exchange()


@contextmanager
def decision_socket(upstream, *, capacity=64 << 20):
    """Yield (socket path, counters) for a single immutable runtime lifetime."""

    class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        request_queue_size = 64

    if not Path(upstream).is_socket() or capacity <= 0:
        raise ValueError(
            "a local model socket and positive cache capacity are required"
        )
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "runtime.sock"
        with Server(str(path), _Handler) as server:
            server.upstream = str(upstream)
            server.cache = Decisions(capacity)
            thread = threading.Thread(target=server.serve_forever, args=(0.05,))
            thread.start()
            try:
                yield path, server.cache.stats
            finally:
                server.shutdown()
                thread.join()
