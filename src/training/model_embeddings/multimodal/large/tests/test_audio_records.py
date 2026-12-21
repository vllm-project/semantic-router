"""CPU regression test for audio decoding in download_data.build_audio_records."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest import mock

# soundfile comes only from the download group. A failed datasets or
# download_data import still fails the test instead of skipping it.
try:
    import soundfile as sf
except ImportError:
    sf = None

SAMPLE_RATE = 16000


@unittest.skipIf(sf is None, "requires the multimodal/large download dependency group")
class AudioRecordsTest(unittest.TestCase):
    def test_local_wav_decodes_into_one_wav_and_audio_text_pair(self) -> None:
        import numpy as np  # noqa: PLC0415
        from datasets import Dataset  # noqa: PLC0415

        from src.training.model_embeddings.multimodal.large import (  # noqa: PLC0415
            download_data,
        )

        with tempfile.TemporaryDirectory() as tmp:
            fixture = os.path.join(tmp, "fixture.wav")
            seconds = np.arange(SAMPLE_RATE) / SAMPLE_RATE
            tone = (0.5 * np.sin(2 * np.pi * 440 * seconds)).astype(np.float32)
            sf.write(fixture, tone, SAMPLE_RATE, subtype="PCM_16")
            # Only the Hub download is replaced. Casting, decoding and writing
            # run through the installed datasets and soundfile.
            source = Dataset.from_dict({"audio": [fixture], "raw_text": ["a tone"]})
            output_root = os.path.join(tmp, "out")
            source_cache = os.path.join(tmp, "voxpopuli.jsonl")

            with mock.patch.object(
                download_data, "load_dataset", return_value=source
            ) as load:
                records = download_data.build_audio_records(
                    output_root, "voxpopuli", 0, source_cache=source_cache
                )

            load.assert_called_once()
            wav = os.path.join(output_root, "audio", "voxpopuli_000000.wav")
            expected = {
                "query": {"type": "audio", "value": wav},
                "positive": {"type": "text", "value": "a tone"},
                "source": "voxpopuli",
            }
            self.assertEqual(records, [expected])
            data, rate = sf.read(wav)
            self.assertEqual(rate, SAMPLE_RATE)
            self.assertEqual(data.shape, (SAMPLE_RATE,))
            np.testing.assert_allclose(data, tone, atol=1e-3)
            with open(source_cache, encoding="utf-8") as handle:
                cached = [json.loads(line) for line in handle]
            self.assertEqual(cached, [expected])


if __name__ == "__main__":
    unittest.main()
