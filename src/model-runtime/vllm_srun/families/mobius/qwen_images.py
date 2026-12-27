"""The Qwen3.5 base's image processing for the mobius family: its own Qwen2-VL processor at its own pixel range.

An image reaches it under the request's cap already (``mobius_media``), as the extensions' training capped it, so the
range is the package's (``processor_config.json``'s ``size``) and not Decision 3's lower one. The arithmetic is
Decision 3's (``decision3/images.py``): sides rounded to a multiple of 32 pixels, uint8 bicubic resize, one FP32
subtraction and division, patches in merge order. A token is ``merge_size`` x ``merge_size`` patches.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch
from PIL import Image

from ...accel.cpu import on_device_thread
from ...errors import PackageError
from ..decision3 import images as qwen

# What the base ships; another setting changes what the tower reads.
FIXED = {
    "patch_size": 16,
    "temporal_patch_size": 2,
    "merge_size": 2,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
}


@dataclass(frozen=True)
class Zoom:
    """How small images are enlarged: to about ``pixels`` pixels, at most ``sides`` times a side. A token is 32 x 32
    pixels, so an object of a small image is otherwise one token or two."""

    pixels: int = 0
    sides: float = 2.5

    def least(self, width: int, height: int) -> int:
        """The pixels an image of this size is read at, at least."""
        return min(self.pixels, int(self.sides * self.sides * width * height))


@dataclass(frozen=True)
class QwenImageProcessor:
    settings: qwen.ProcessorSettings

    @classmethod
    def from_config(cls, processor_config: Mapping[str, Any]) -> QwenImageProcessor:
        config = processor_config.get("image_processor")
        if not isinstance(config, Mapping):
            raise PackageError("processor_config.json has no image processor")
        changed = sorted(k for k, value in FIXED.items() if config.get(k) != value)
        size = config.get("size")
        if changed or not isinstance(size, Mapping):
            raise PackageError(
                f"processor_config.json's image processor differs from the base's at {changed or ['size']}"
            )
        settings = qwen.ProcessorSettings.from_config(dict(config))
        return cls(
            replace(
                settings,
                min_pixels=int(size["shortest_edge"]),
                max_pixels=int(size["longest_edge"]),
            )
        )

    def tokens(self, grid: tuple[int, int, int]) -> int:
        """The soft tokens an image of this patch grid reads as."""
        t, h, w = grid
        return t * h * w // self.settings.merge_size**2

    def __call__(
        self, images: Sequence[Image.Image], zooms: Sequence[Zoom] = ()
    ) -> tuple[torch.Tensor, list[tuple[int, int, int]]]:
        """The patch rows (FP32) of every image, in order, and each image's ``(1, rows, columns)`` patch grid. An
        image's ``Zoom`` raises the processor's least size for it, so one resize does both.
        """
        done = []
        for image, zoom in zip(images, zooms or [Zoom()] * len(images), strict=True):
            least = max(self.settings.min_pixels, zoom.least(*image.size))
            settings = replace(self.settings, min_pixels=least)
            done.append(qwen.preprocess(image.convert("RGB"), "", settings))
        return torch.cat([one.pixel_values for one in done]), [one.grid for one in done]

    def moments(
        self, frames: Sequence[Image.Image]
    ) -> tuple[torch.Tensor, list[tuple[int, int, int]]]:
        """The patch rows (FP32) of a video's frames, two a moment, and each moment's ``(1, rows, columns)`` grid."""
        return on_device_thread(lambda: self._moments(frames))

    def _moments(
        self, frames: Sequence[Image.Image]
    ) -> tuple[torch.Tensor, list[tuple[int, int, int]]]:
        patch, merge = self.settings.patch_size, self.settings.merge_size
        pixels = torch.cat(
            [qwen._resized(frame.convert("RGB"), self.settings) for frame in frames]
        )
        pixels = qwen._normalized(pixels, self.settings)
        _, channels, height, width = pixels.shape
        rows, columns = height // patch, width // patch
        # [moments, 2, channels, ...] to the tower's rows: patches in merge order, a patch's channels over its frames.
        shaped = pixels.reshape(
            -1,
            self.settings.temporal_patch_size,
            channels,
            rows // merge,
            merge,
            patch,
            columns // merge,
            merge,
            patch,
        ).permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        grid = (1, rows, columns)
        return shaped.flatten(0, 4).flatten(1), [grid] * shaped.shape[0]
