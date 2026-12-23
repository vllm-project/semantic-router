"""Muse Glimmer 1.5's image processor for the mobius family: each image's pixel rows and patch grid.

The release reads images through Transformers' ``MuseGlimmerImageProcessor`` (its ``processor_config.json``) on the
CPU, where it processes each image alone: resized with antialiased Lanczos to the patch grid closest to its aspect
ratio under the token cap (``smart_resize``), rescaled and normalised in FP32, and cut into ``temporal_patch_size`` x 3
x ``patch_size`` x ``patch_size`` rows. This module computes the same without Transformers or torchvision. The resize
is the one torchvision 0.27 and later run for a uint8 image tensor on the CPU, ``torch.nn.functional.interpolate`` in
``lanczos`` mode, which PyTorch 2.12 added: an older PyTorch reads no images (``lanczos_available``).
"""

from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ...errors import PackageError

RESCALE = 1 / 255
MEAN = [0.5, 0.5, 0.5]
STD = [0.5, 0.5, 0.5]
# processor_config.json's image processor as the release ships it; another setting changes what the model reads.
IMAGE_PROCESSOR: dict[str, Any] = {
    "image_processor_type": "MuseGlimmerImageProcessor",
    "do_convert_rgb": True,
    "do_resize": True,
    "do_rescale": True,
    "do_normalize": True,
    "resample": 1,
    "rescale_factor": RESCALE,
    "image_mean": MEAN,
    "image_std": STD,
}


def smart_resize(
    height: int, width: int, patch_size: int, max_tokens: int
) -> tuple[int, int]:
    """The integer patch grid closest to the input aspect ratio under the token cap, as ``(height, width)`` pixels."""
    ideal_height = height / patch_size
    ideal_width = width / patch_size
    ratio = ideal_width / ideal_height if ideal_height > 0 else 1.0
    if ideal_height * ideal_width > max_tokens:
        ideal_height = (max_tokens / ratio) ** 0.5
        ideal_width = ideal_height * ratio
    candidates = list(
        set(
            itertools.product(
                [math.floor(ideal_height), math.ceil(ideal_height)],
                [math.floor(ideal_width), math.ceil(ideal_width)],
            )
        )
    )
    candidates = [
        (rows, cols)
        for rows, cols in candidates
        if rows >= 1 and cols >= 1 and rows * cols <= max_tokens
    ]
    if not candidates:
        candidates = [(max(1, round(ideal_height)), max(1, round(ideal_width)))]
    rows, cols = min(
        candidates, key=lambda grid: abs(grid[0] / grid[1] - height / width)
    )
    return rows * patch_size, cols * patch_size


@functools.cache
def lanczos_available() -> bool:
    """Whether this PyTorch resizes a uint8 image with antialiased Lanczos (2.12 and later)."""
    probe = torch.zeros((1, 3, 4, 4), dtype=torch.uint8)
    try:
        F.interpolate(
            probe, size=[2, 2], mode="lanczos", align_corners=False, antialias=True
        )
    except (ValueError, RuntimeError, NotImplementedError):
        return False
    return True


def rgb(image: Image.Image) -> Image.Image:
    """Transformers' ``convert_to_rgb``: transparency composited on white."""
    if image.mode == "RGB":
        return image
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (255, 255, 255))
    return Image.alpha_composite(background, rgba).convert("RGB")


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    """torchvision's ``pil_to_tensor``: a ``[C, H, W]`` uint8 view of the image's ``[H, W, C]`` bytes."""
    pixels = torch.as_tensor(np.array(image, copy=True))
    return pixels.view(image.size[1], image.size[0], len(image.getbands())).permute(
        (2, 0, 1)
    )


def resize(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """torchvision's ``resize_image`` for a uint8 tensor on the CPU with antialiased Lanczos."""
    shape = image.shape
    channels, old_height, old_width = shape[-3:]
    if (height, width) == (old_height, old_width):
        return image
    image = image.reshape(-1, channels, old_height, old_width)
    strides = image.stride()
    numel = image.numel()
    if (
        image.is_contiguous(memory_format=torch.channels_last)
        and image.shape[0] == 1
        and numel != strides[0]
    ):
        restrided = list(strides)
        restrided[0] = numel
        image = image.as_strided((1, channels, old_height, old_width), restrided)
    out = F.interpolate(
        image, size=[height, width], mode="lanczos", align_corners=False, antialias=True
    )
    return out.reshape((*shape[:-3], channels, height, width))


@dataclass(frozen=True)
class ImageProcessor:
    patch_size: int
    temporal_patch_size: int
    merge_size: int
    max_tokens: int

    @classmethod
    def from_config(cls, processor_config: Mapping[str, Any]) -> ImageProcessor:
        settings = processor_config.get("image_processor")
        if not isinstance(settings, Mapping):
            raise PackageError("processor_config.json has no image processor")
        changed = sorted(
            key for key, value in IMAGE_PROCESSOR.items() if settings.get(key) != value
        )
        if changed:
            raise PackageError(
                f"processor_config.json's image processor differs from the release's at {changed}"
            )
        return cls(
            int(settings["patch_size"]),
            int(settings["temporal_patch_size"]),
            int(settings["merge_size"]),
            int(settings["max_image_tokens"]),
        )

    def tokens(self, grid: tuple[int, int, int]) -> int:
        """The soft tokens an image of this patch grid reads as."""
        t, h, w = grid
        return t * h * w // self.merge_size**2

    def __call__(
        self, images: Sequence[Image.Image]
    ) -> tuple[torch.Tensor, list[tuple[int, int, int]]]:
        """The pixel rows ``[patches, temporal x 3 x patch x patch]`` (FP32) of every image, in order, and each
        image's ``(1, rows, columns)`` patch grid."""
        if not lanczos_available():
            raise RuntimeError(
                "reading images needs PyTorch 2.12 or later (antialiased Lanczos)"
            )
        # Transformers' fused rescale and normalise: (pixel - mean / scale) / (std / scale), in FP32.
        mean = (torch.tensor(MEAN) * (1.0 / RESCALE)).view(-1, 1, 1)
        std = (torch.tensor(STD) * (1.0 / RESCALE)).view(-1, 1, 1)
        patch, temporal = self.patch_size, self.temporal_patch_size
        rows: list[torch.Tensor] = []
        grids: list[tuple[int, int, int]] = []
        for image in images:
            pixels = pil_to_tensor(rgb(image)).unsqueeze(0)
            height, width = smart_resize(
                pixels.shape[-2],
                pixels.shape[-1],
                patch * self.merge_size,
                self.max_tokens,
            )
            # Transformers regroups the resized image as its own batch of one before normalising it.
            pixels = resize(pixels, height, width)[0].unsqueeze(0)
            normed = pixels.to(torch.float32).sub(mean).div(std)
            grid_h, grid_w = height // patch, width // patch
            cut = normed.view(1, 3, grid_h, patch, grid_w, patch).permute(
                0, 2, 4, 1, 3, 5
            )
            flat = (
                cut.unsqueeze(3)
                .expand(-1, -1, -1, temporal, -1, -1, -1)
                .reshape(1, grid_h * grid_w, temporal * 3 * patch * patch)
            )
            rows.append(flat[0])
            grids.append((1, grid_h, grid_w))
        return torch.cat(rows), grids
