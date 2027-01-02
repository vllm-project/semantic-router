"""Capture eligibility and exporter recovery without live services."""

import http.client
import json
import unittest
from unittest.mock import patch

from sr_eval.capture import Capture
from sr_eval.exporter import Exporter


class Sink:
    def __init__(self):
        self.events = []

    def submit(self, event):
        self.events.append(event)

    def drop(self, reason):
        raise AssertionError(reason)


class Response:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, _limit):
        return b'{"accepted":1}'


class CaptureExporterTest(unittest.TestCase):
    def test_unsupported_generation_option_marks_capture(self):
        sink = Sink()
        capture = Capture(sink, content=True)
        options = {"model": "example", "messages": [{"role": "user", "content": "Hi"}]}
        normal = capture.begin(options)
        normal.finish(response={"choices": [{"finish_reason": "stop"}]})
        multiple = capture.begin({**options, "n": 2})
        multiple.finish(response={"choices": [{"finish_reason": "stop"}]})
        self.assertFalse(sink.events[0]["request_has_unsupported_options"])
        self.assertTrue(sink.events[1]["request_has_unsupported_options"])
        self.assertNotIn("n", sink.events[1]["request"])

    def test_incomplete_response_retries_and_delivers_next_event(self):
        attempts = []

        class Opener:
            def open(self, request, timeout):
                attempts.append(json.loads(request.data))
                if len(attempts) == 1:
                    raise http.client.IncompleteRead(b"partial")
                return Response()

        with patch(
            "sr_eval.exporter.urllib.request.build_opener", return_value=Opener()
        ):
            exporter = Exporter(
                "http://127.0.0.1:8000", "srw_test", batch_size=1, timeout=1
            )
            try:
                exporter.submit({"event_id": "first"})
                self.assertTrue(exporter.flush(timeout=5))
                exporter.submit({"event_id": "second"})
                self.assertTrue(exporter.flush(timeout=5))
                status = exporter.status()
                self.assertEqual(status["delivered"], 2)
                self.assertEqual(status["dropped"], 0)
                self.assertEqual(status["retries"], 1)
            finally:
                exporter.close()


if __name__ == "__main__":
    unittest.main()
