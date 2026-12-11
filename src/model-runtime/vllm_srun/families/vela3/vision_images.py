"""vela3-fast-vision image inputs: decoding and the package's image processor at the decision edge.

Images decode through ``families.image_decode``, as Decision 3.0's do. The
processor reproduces the package's ``UltraVBertImageProcessor`` (Idefics3) as
Transformers 5.20 runs it on the CPU, at the decision task's edge instead of
the processor's generic ``size``:

1. resize the longest edge to the decision edge (the short side kept even);
2. round each side up to a multiple of the tile;
3. cut row-major tiles, then resize the whole image to one tile-sized global
   view;
4. rescale and normalize in FP32, fused as one subtraction and division.

Every resize is PyTorch's uint8 Lanczos with antialiasing, called as
torchvision calls it for ``InterpolationMode.LANCZOS``; Pillow's Lanczos
differs from it by one or two levels on some pixels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..image_decode import decode

LANCZOS_SINCE = (2, 12)


@dataclass(frozen=True)
class ImageSettings:
    """The image processor at the decision edge, from ``processor_config.json`` and the task's ``edge``."""

    edge: int
    tile: int
    image_seq_len: int
    image_mean: tuple[float, ...]
    image_std: tuple[float, ...]
    rescale_factor: float


@dataclass(frozen=True)
class LoadedImage:
    """One image as uint8 frames ``[rows * cols + 1, 3, tile, tile]``: row-major tiles, then the global view."""

    pixels: torch.Tensor
    rows: int
    cols: int
    digest: str


def has_lanczos() -> bool:
    """Whether the running PyTorch has the Lanczos interpolation the image path resizes with."""
    major, minor = torch.__version__.split(".")[:2]
    return (int(major), int(minor)) >= LANCZOS_SINCE


def require_lanczos() -> None:
    if not has_lanczos():
        raise RuntimeError(
            "vela3-fast-vision resizes images with PyTorch's Lanczos interpolation, which needs "
            f"PyTorch {LANCZOS_SINCE[0]}.{LANCZOS_SINCE[1]} or newer (this is {torch.__version__})"
        )


def rescaled_size(height: int, width: int, edge: int) -> tuple[int, int]:
    """Idefics3's size for a longest edge: the short side follows the aspect ratio, kept even and at least 1."""
    aspect = width / height
    if width >= height:
        width = edge
        height = int(width / aspect)
        height += height % 2
    else:
        height = edge
        width = int(height * aspect)
        width += width % 2
    return max(height, 1), max(width, 1)


def encoder_size(height: int, width: int, tile: int) -> tuple[int, int]:
    """Each side rounded up to a multiple of the tile, the short one from the long side's aspect ratio."""
    aspect = width / height
    if width >= height:
        width = math.ceil(width / tile) * tile
        height = math.ceil(int(width / aspect) / tile) * tile
    else:
        height = math.ceil(height / tile) * tile
        width = math.ceil(int(height * aspect) / tile) * tile
    return height, width


def lanczos(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """torchvision's ``resize_image`` on a CPU uint8 image or batch, memory layout included."""
    shape = image.shape
    numel = image.numel()
    channels, old_height, old_width = shape[-3:]
    if (height, width) == (old_height, old_width):
        return image
    image = image.reshape(-1, channels, old_height, old_width)
    strides = image.stride()
    if (
        image.is_contiguous(memory_format=torch.channels_last)
        and image.shape[0] == 1
        and numel != strides[0]
    ):
        restrided = list(strides)
        restrided[0] = numel
        image = image.as_strided((1, channels, old_height, old_width), restrided)
    image = F.interpolate(
        image, size=[height, width], mode="lanczos", align_corners=False, antialias=True
    )
    return image.reshape((*shape[:-3], channels, height, width))


def frames(picture: Any, settings: ImageSettings) -> tuple[torch.Tensor, int, int]:
    """An RGB PIL image as uint8 frames and its tile rows and columns."""
    require_lanczos()
    pixels = torch.from_numpy(np.array(picture)).permute(2, 0, 1)
    height, width = pixels.shape[-2:]
    pixels = lanczos(pixels, *rescaled_size(height, width, settings.edge))
    stacked = torch.stack([pixels])
    tile = settings.tile
    height, width = stacked.shape[-2:]
    stacked = lanczos(stacked, *encoder_size(height, width, tile))
    rows, cols = stacked.shape[-2] // tile, stacked.shape[-1] // tile
    tiles = (
        stacked.unfold(2, tile, tile)
        .unfold(3, tile, tile)
        .permute(0, 2, 3, 1, 4, 5)
        .reshape(-1, 3, tile, tile)
    )
    return torch.cat((tiles, lanczos(stacked, tile, tile))), rows, cols


def normalized(pixels: torch.Tensor, settings: ImageSettings) -> torch.Tensor:
    """uint8 frames rescaled and normalized in FP32, fused as the processor fuses them."""
    mean = torch.tensor(settings.image_mean) * (1.0 / settings.rescale_factor)
    std = torch.tensor(settings.image_std) * (1.0 / settings.rescale_factor)
    return (
        pixels.to(dtype=torch.float32).sub(mean.view(-1, 1, 1)).div_(std.view(-1, 1, 1))
    )


def load(value: Any, settings: ImageSettings) -> LoadedImage:
    """Decode one image data URL and cut it into frames; picklable, for a media worker (``vllm_srun.media``)."""
    picture, digest = decode(value)
    pixels, rows, cols = frames(picture, settings)
    return LoadedImage(pixels, rows, cols, digest)


def prompt(grids: list[tuple[int, int]], image_seq_len: int) -> str:
    """The text Idefics3's processor expands each image's ``<image>`` into, in image order."""
    image = "<image>" * image_seq_len
    fake = "<fake_token_around_image>"
    parts = []
    for rows, cols in grids:
        for row in range(1, rows + 1):
            for col in range(1, cols + 1):
                parts.append(f"{fake}<row_{row}_col_{col}>{image}")
            parts.append("\n")
        parts.append(f"\n{fake}<global-img>{image}{fake}")
    return "".join(parts)
