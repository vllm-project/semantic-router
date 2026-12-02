"""Failure-path coverage for the real-generation smoke's acceptance criteria."""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run
from smoke import check_stop, read_stream


def frame(content=None, finish=None):
    return "data: " + json.dumps(
        {"choices": [{"delta": {"content": content}, "finish_reason": finish}]}
    )


class SmokeAssertionsTest(unittest.TestCase):
    def test_stream_requires_finish_and_terminator(self):
        with self.assertRaisesRegex(AssertionError, "finish reason"):
            read_stream([frame("hello"), "data: [DONE]"])
        with self.assertRaisesRegex(AssertionError, "without"):
            read_stream([frame("hello"), frame(finish="stop")])
        self.assertEqual(
            read_stream([frame("hello"), frame(finish="stop"), "data: [DONE]"]),
            "hello",
        )

    def test_cached_weights_require_the_pinned_checksum(self):
        payload = b"small test model fixture"
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "fixture.gguf"
            model.write_bytes(payload)
            with patch.dict(
                run.SPEC,
                {
                    "size_bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                },
            ):
                self.assertTrue(run.verify_model(model))
                model.write_bytes(b"x" + payload[1:])
                self.assertFalse(run.verify_model(model))

    def test_fetch_model_uses_verified_library_path_before_cache(self):
        payload = b"small test model fixture"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            library = root / "模型库" / "gguf" / "Qwen" / "fixture.gguf"
            library.parent.mkdir(parents=True)
            library.write_bytes(payload)
            cache = root / "cache"
            with (
                patch.dict(
                    run.SPEC,
                    {
                        "filename": "fixture.gguf",
                        "size_bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                        "local_model_path": str(library),
                    },
                ),
                patch.dict(os.environ, {"TINY_MODEL_PATH": ""}),
                patch.object(run.urllib.request, "urlopen") as download,
            ):
                self.assertEqual(run.fetch_model(cache).resolve(), library.resolve())
                download.assert_not_called()

    def test_fetch_model_honors_environment_override(self):
        payload = b"small test model fixture"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            library = root / "library" / "fixture.gguf"
            override = root / "override" / "fixture.gguf"
            library.parent.mkdir()
            override.parent.mkdir()
            library.write_bytes(payload)
            override.write_bytes(payload)
            with (
                patch.dict(
                    run.SPEC,
                    {
                        "filename": "fixture.gguf",
                        "size_bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                        "local_model_path": str(library),
                    },
                ),
                patch.dict(os.environ, {"TINY_MODEL_PATH": str(override)}),
            ):
                self.assertEqual(
                    run.fetch_model(root / "cache").resolve(), override.resolve()
                )

    def test_fetch_model_rejects_invalid_library_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            library = root / "library" / "fixture.gguf"
            library.parent.mkdir()
            library.write_bytes(b"invalid")
            with (
                patch.dict(
                    run.SPEC,
                    {
                        "filename": "fixture.gguf",
                        "size_bytes": len(b"invalid") + 1,
                        "sha256": hashlib.sha256(b"invalid").hexdigest(),
                        "local_model_path": str(library),
                    },
                ),
                patch.dict(os.environ, {"TINY_MODEL_PATH": ""}),
            ):
                with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
                    run.fetch_model(root / "cache")

    def test_fetch_model_still_uses_verified_cache_fallback(self):
        payload = b"small test model fixture"
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            cached = cache / "fixture.gguf"
            cached.write_bytes(payload)
            with (
                patch.dict(
                    run.SPEC,
                    {
                        "filename": "fixture.gguf",
                        "size_bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                        "local_model_path": str(cache / "missing" / "fixture.gguf"),
                    },
                ),
                patch.dict(os.environ, {"TINY_MODEL_PATH": ""}),
            ):
                self.assertEqual(run.fetch_model(cache).resolve(), cached.resolve())

    def test_stop_reason_alone_does_not_pass(self):
        with self.assertRaisesRegex(AssertionError, "leaked"):
            check_stop("hello world", "hello world", "world", "stop")
        with self.assertRaisesRegex(AssertionError, "truncate"):
            check_stop("hello world", "unrelated", "world", "stop")
        check_stop("hello world", "hello ", "world", "stop")


if __name__ == "__main__":
    unittest.main()
