"""Exercise the real OpenAI SDK through capture HTTP into real Postgres."""

import asyncio
import json
import os
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from cli.sr_bench.service import Server
from cli.sr_bench.store import Store
from cli.sr_bench.workload_store import WorkloadStore


class Provider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        base = {"id": "chatcmpl-local", "created": 1, "model": body["model"]}
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for choice in [
                {"index": 0, "delta": {"content": "4"}, "finish_reason": None},
                {"index": 0, "delta": {}, "finish_reason": "stop"},
            ]:
                chunk = {**base, "object": "chat.completion.chunk", "choices": [choice]}
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        else:
            payload = json.dumps(
                {
                    **base,
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": index,
                            "message": {"role": "assistant", "content": "4"},
                            "finish_reason": "stop",
                        }
                        for index in range(body.get("n", 1))
                    ],
                    "usage": {
                        "prompt_tokens": 8,
                        "completion_tokens": 1,
                        "total_tokens": 9,
                    },
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)


def test_real_sdk_sync_async_stream_capture(tmp_path):
    sr_eval = pytest.importorskip("sr_eval")
    openai = pytest.importorskip("openai")
    dsn = os.environ.get("SR_WORKLOAD_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("requires disposable Postgres")
    store = WorkloadStore(dsn)
    owner = "sdk-" + uuid.uuid4().hex
    project = store.create_project(owner, "SDK pilot")
    service = Server(
        ("127.0.0.1", 0), Store(tmp_path), "local-service-token", workloads=store
    )
    provider = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    threads = [
        threading.Thread(target=s.serve_forever, daemon=True)
        for s in (service, provider)
    ]
    for thread in threads:
        thread.start()
    kwargs = {
        "model": "fixed",
        "messages": [{"role": "user", "content": "What is 2 + 2?"}],
    }
    expected_calls = 5
    url = f"http://127.0.0.1:{provider.server_port}/v1"
    try:
        sr_eval.init(
            endpoint=f"http://127.0.0.1:{service.server_port}",
            token=project["ingest_token"],
            capture_content=True,
        )
        with sr_eval.wrap_openai(
            openai.OpenAI(base_url=url, api_key="not-captured", max_retries=0)
        ) as client:
            assert (
                client.chat.completions.create(**kwargs).choices[0].message.content
                == "4"
            )
            assert len(client.chat.completions.create(**kwargs, n=2).choices) == 2
            with client.chat.completions.create(**kwargs, stream=True) as stream:
                assert "".join(c.choices[0].delta.content or "" for c in stream) == "4"

        async def run_async():
            async with sr_eval.wrap_openai(
                openai.AsyncOpenAI(base_url=url, api_key="not-captured", max_retries=0)
            ) as client:
                assert (await client.chat.completions.create(**kwargs)).choices[
                    0
                ].message.content == "4"
                async with await client.chat.completions.create(
                    **kwargs, stream=True
                ) as stream:
                    content = [c.choices[0].delta.content or "" async for c in stream]
                    assert "".join(content) == "4"

        asyncio.run(run_async())
        assert sr_eval.flush(timeout=10)
        assert sr_eval.status()["delivered"] == expected_calls, sr_eval.status()
        assert sr_eval.status()["dropped"] == 0
        traces = store.traces(owner, project["id"])["traces"]
        assert len(traces) == expected_calls
        assert sum(t["replayable"] for t in traces) == expected_calls - 1
        assert any("unsupported_request_options" in t["reasons"] for t in traces)
        assert "not-captured" not in json.dumps(traces)
        dataset = store.create_dataset(
            owner, project["id"], "Captured calls", [t["event_id"] for t in traces]
        )
        assert dataset["case_count"] == expected_calls
    finally:
        sr_eval.close()
        for server in (service, provider):
            server.shutdown()
            server.server_close()
        for thread in threads:
            thread.join(timeout=5)
        with store.connection() as db:
            db.execute("DELETE FROM workload_projects WHERE owner=%s", (owner,))
