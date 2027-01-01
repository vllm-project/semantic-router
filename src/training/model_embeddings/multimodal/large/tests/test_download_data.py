"""CPU regression tests for download_data on local fixtures, without the Hub."""

from __future__ import annotations

import argparse
import io
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

# soundfile comes only from the download group. Any other failed import still
# fails the tests instead of skipping them.
try:
    import soundfile as sf
except ImportError:
    sf = None
else:
    import datasets
    import numpy as np
    from PIL import Image

    from src.training.model_embeddings.multimodal.large import download_data

RATE = 16000


def _tone(rate: int):
    return 0.5 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)


def _encode(wave, rate: int, audio_format: str) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, wave, rate, format=audio_format)
    return buffer.getvalue()


@unittest.skipIf(sf is None, "requires the multimodal/large download dependency group")
class DownloadDataTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.output = self.root / "out"
        self.cache = self.output / "audio_voxpopuli_records.jsonl"
        for name in ("HF_DATASETS_CACHE", "DOWNLOADED_DATASETS_PATH"):
            patcher = mock.patch.object(datasets.config, name, self.root / name)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _use_audio_fixture(self) -> None:
        """Point voxpopuli at a local Parquet repository laid out like the Hub one."""
        stereo = np.stack([_tone(44100), _tone(44100)], axis=1)
        rows = {
            "audio": [
                {"bytes": _encode(_tone(RATE), RATE, "WAV"), "path": "a.wav"},
                {"bytes": _encode(stereo, 44100, "FLAC"), "path": "b.flac"},
            ],
            "raw_text": ["mono wav", "stereo flac"],
        }
        repo = self.root / "repo"
        (repo / "en").mkdir(parents=True)
        datasets.Dataset.from_dict(rows).cast_column(
            "audio", datasets.Audio(sampling_rate=RATE)
        ).to_parquet(repo / "en" / "train-0.parquet")
        (repo / "README.md").write_text(
            "---\nconfigs:\n- config_name: en\n  data_files:\n"
            "  - split: train\n    path: en/train-*\n---\n"
        )
        config = {
            **download_data.AUDIO_DATASET_CONFIGS["voxpopuli"],
            "path": str(repo),
        }
        patcher = mock.patch.dict(
            download_data.AUDIO_DATASET_CONFIGS, {"voxpopuli": config}
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _wav(self, index: int) -> Path:
        return self.output / "audio" / f"voxpopuli_{index:06d}.wav"

    def _pair(self, index: int, text: str) -> dict:
        return {
            "query": {"type": "audio", "value": str(self._wav(index))},
            "positive": {"type": "text", "value": text},
            "source": "voxpopuli",
        }

    def _build(self) -> list[dict]:
        return download_data.build_audio_records(
            str(self.output), "voxpopuli", 0, source_cache=str(self.cache)
        )

    def _expected(self) -> list[dict]:
        first = self._pair(0, "mono wav")
        second = self._pair(1, "stereo flac")
        return [
            {**first, "negative": second["positive"]},
            {**second, "negative": first["positive"]},
        ]

    def test_audio_becomes_16khz_mono_wavs_and_text_pairs(self) -> None:
        self._use_audio_fixture()
        self.assertEqual(self._build(), self._expected())
        for index in range(2):
            wave, rate = sf.read(self._wav(index))
            self.assertEqual(rate, RATE)
            self.assertEqual(wave.shape, (RATE,))
            # Resampling rings at the clip edges, so compare the middle.
            np.testing.assert_allclose(wave[500:-500], _tone(RATE)[500:-500], atol=1e-3)
        self.assertEqual(
            download_data.load_jsonl(self.cache),
            [self._pair(0, "mono wav"), self._pair(1, "stereo flac")],
        )

    def test_resume_keeps_existing_wavs_and_writes_the_rest(self) -> None:
        self._use_audio_fixture()
        self._wav(0).parent.mkdir(parents=True)
        self._wav(0).write_bytes(b"already materialized")
        self.assertEqual(self._build(), self._expected())
        self.assertEqual(self._wav(0).read_bytes(), b"already materialized")
        self.assertEqual(sf.info(self._wav(1)).samplerate, RATE)
        self.assertEqual(
            download_data.load_jsonl(self.cache),
            [self._pair(0, "mono wav"), self._pair(1, "stereo flac")],
        )

    def test_existing_audio_records_are_reused(self) -> None:
        existing = [self._pair(0, "from an earlier run")]
        download_data.write_jsonl(str(self.cache), existing)
        with mock.patch.object(download_data, "load_dataset") as load:
            records = download_data._audio_source_records(
                argparse.Namespace(num_audio=0), str(self.output), "voxpopuli", set()
            )
        load.assert_not_called()
        self.assertEqual(records, existing)

    def test_coco_records_come_from_the_train_and_restval_splits(self) -> None:
        images = [
            ("test", "COCO_val2014_1.jpg", ["unused"]),
            ("restval", "COCO_val2014_2.jpg", ["a cat", "a tabby"]),
            ("train", "COCO_val2014_3.jpg", ["a dog"]),
        ]
        index = [
            {"split": split, "filename": name, "sentences": [{"raw": c} for c in raw]}
            for split, name, raw in images
        ]
        captions = self.root / "captions.zip"
        with zipfile.ZipFile(captions, "w") as archive:
            archive.writestr("dataset_coco.json", json.dumps({"images": index}))
        pixel = io.BytesIO()
        Image.new("RGB", (1, 1)).save(pixel, "JPEG")
        archives = {}
        for folder in ("train2014", "val2014"):
            archives[folder] = str(self.root / f"{folder}.zip")
            with zipfile.ZipFile(archives[folder], "w") as archive:
                archive.writestr(f"{folder}/", "")
                for _, name, _ in images:
                    if folder in name:
                        archive.writestr(f"{folder}/{name}", pixel.getvalue())

        with (
            mock.patch.object(download_data, "COCO_CAPTIONS_URL", str(captions)),
            mock.patch.object(download_data, "COCO_IMAGE_URLS", archives),
        ):
            records = download_data.build_coco_records(0)

        pairs = [
            (os.path.basename(r["query"]["value"]), r["positive"]["value"])
            for r in records
        ]
        self.assertEqual(
            pairs,
            [
                ("COCO_val2014_2.jpg", "a cat"),
                ("COCO_val2014_2.jpg", "a tabby"),
                ("COCO_val2014_3.jpg", "a dog"),
            ],
        )
        self.assertTrue(all(os.path.isfile(r["query"]["value"]) for r in records))


if __name__ == "__main__":
    unittest.main()
