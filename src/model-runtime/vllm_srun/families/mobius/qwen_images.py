"""The Qwen3.5 base's image processing for the mobius family: its own Qwen2-VL processor at its own pixel range.

An image reaches it under the request's cap already (``mobius_media``), as the extensions' training capped it, so the
range is the package's (``processor_config.json``'s ``size``) and not Decision 3's lower one. The arithmetic is
Decision 3's (``decision3/images.py``): sides rounded to a multiple of 32 pixels, uint8 bicubic resize, one FP32
subtraction and division, patches in merge order. The rows stay uint8 here, and the engine reads each level's FP32
value from ``levels``. A token is ``merge_size`` x ``merge_size`` patches.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any

import numpy as np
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

    def within(self, most: int | None) -> Zoom:
        """The same, but never past the size a caller asks for (``options.max_image_pixels``)."""
        return self if most is None else Zoom(min(self.pixels, most), self.sides)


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

    @cached_property
    def levels(self) -> torch.Tensor:
        """What the tower reads for each uint8 level, ``[256]`` FP32: one mean and deviation serve every channel."""
        scale = 1.0 / self.settings.rescale_factor
        mean, deviation = (
            float(torch.tensor(values[0]) * scale)
            for values in (self.settings.image_mean, self.settings.image_std)
        )
        return torch.arange(256, dtype=torch.float32).sub_(mean).div_(deviation)

    def tokens(self, grid: tuple[int, int, int]) -> int:
        """The soft tokens an image of this patch grid reads as."""
        t, h, w = grid
        return t * h * w // self.settings.merge_size**2

    def __call__(
        self, images: Sequence[Image.Image], zooms: Sequence[Zoom] = ()
    ) -> tuple[torch.Tensor, list[tuple[int, int, int]]]:
        """The patch rows (uint8, see ``levels``) of every image, in order, and each image's ``(1, rows, columns)``
        patch grid. An image's ``Zoom`` raises the processor's least size for it, so one resize does both.
        """
        return on_device_thread(lambda: self._images(images, zooms))

    def moments(
        self, frames: Sequence[Image.Image]
    ) -> tuple[torch.Tensor, list[tuple[int, int, int]]]:
        """The patch rows (uint8) of a video's frames, two a moment, and each moment's ``(1, rows, columns)`` grid."""
        return on_device_thread(lambda: self._moments(frames))

    def _images(
        self, images: Sequence[Image.Image], zooms: Sequence[Zoom]
    ) -> tuple[torch.Tensor, list[tuple[int, int, int]]]:
        # Neighbours of one size, as a video's frames are, go through together.
        runs: list[tuple[tuple[tuple[int, int], int], list[Image.Image]]] = []
        for image, zoom in zip(images, zooms or [Zoom()] * len(images), strict=True):
            key = (image.size, zoom.least(*image.size))
            if not runs or runs[-1][0] != key:
                runs.append((key, []))
            runs[-1][1].append(image)
        rows, grids = [], []
        for (_, least), run in runs:
            pixels = self._resized(run, least)
            # The tower reads an image as a moment of two equal frames.
            frames = pixels[:, None].expand(
                -1, self.settings.temporal_patch_size, -1, -1, -1
            )
            part, grid = self._patches(frames)
            rows.append(part)
            grids += [grid] * len(run)
        return rows[0] if len(rows) == 1 else torch.cat(rows), grids

    def _moments(
        self, frames: Sequence[Image.Image]
    ) -> tuple[torch.Tensor, list[tuple[int, int, int]]]:
        pixels = self._resized(frames, 0)
        pairs = pixels.reshape(-1, self.settings.temporal_patch_size, *pixels.shape[1:])
        rows, grid = self._patches(pairs)
        return rows, [grid] * pairs.shape[0]

    def _resized(self, images: Sequence[Image.Image], least: int) -> torch.Tensor:
        """Images of one size at the size the tower reads, of at least ``least`` pixels: uint8 ``[n, 3, rows,
        columns]``, each as it is resized alone."""
        pixels = torch.stack(
            [torch.as_tensor(np.array(image.convert("RGB"))) for image in images]
        ).permute(0, 3, 1, 2)
        height, width = qwen.smart_resize(
            pixels.shape[2],
            pixels.shape[3],
            self.settings.factor,
            max(self.settings.min_pixels, least),
            self.settings.max_pixels,
        )
        return qwen._resize(pixels, height, width)

    def _patches(
        self, moments: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[int, int, int]]:
        """The tower's rows of ``[moments, 2, 3, rows, columns]`` pixels, patches in merge order and a patch's channels
        over its frames, and a moment's grid."""
        patch, merge = self.settings.patch_size, self.settings.merge_size
        count, frames, channels, height, width = moments.shape
        rows, columns = height // patch, width // patch
        shaped = moments.reshape(
            count,
            frames,
            channels,
            rows // merge,
            merge,
            patch,
            columns // merge,
            merge,
            patch,
        ).permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        return shaped.flatten(0, 4).flatten(1), (1, rows, columns)
