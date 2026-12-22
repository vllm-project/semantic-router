"""Decision 3.0 image inputs: decoding and the Qwen2-VL image processor, as the released runtime reads them.

A request's images decode through ``families.image_decode``: base64 PNG, JPEG
or WebP data URLs of at most 16 MiB and 16,000,000 pixels, converted to RGB,
nothing else. The processor is the Transformers 5.17 ``Qwen2VLImageProcessor`` torchvision backend with the
released runtime's pixel budget: ``smart_resize`` to a multiple of
``patch_size * merge_size`` with 65,536 to 1,638,400 pixels, torchvision's
uint8 bicubic antialiased resize, rescale and normalize fused into one FP32
subtraction and division, then the patch layout with the frame repeated over
the temporal patch. Each ``merge_size**2`` patches become one input token.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from ...accel.cpu import on_device_thread
from ...errors import MediaError
from ..image_decode import (
    decode as decode,  # noqa: PLC0414 - re-exported: the family calls img.decode
)

# Preprocessing runs on the CPU device thread, where CPU forwards run: PyTorch's
# OpenMP backend keeps a thread team per calling thread, and once the teams
# outnumber the cores libgomp stops spinning between parallel regions, so every
# region of the resize, the normalization and a CPU forward pays a wake-up.

MIN_PIXELS = 65_536
MAX_PIXELS = 1_638_400
MAX_ASPECT_RATIO = 200


@dataclass(frozen=True)
class ProcessorSettings:
    patch_size: int
    temporal_patch_size: int
    merge_size: int
    image_mean: tuple[float, ...]
    image_std: tuple[float, ...]
    rescale_factor: float = 1 / 255
    min_pixels: int = MIN_PIXELS
    max_pixels: int = MAX_PIXELS

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> ProcessorSettings:
        return cls(
            patch_size=config["patch_size"],
            temporal_patch_size=config["temporal_patch_size"],
            merge_size=config["merge_size"],
            image_mean=tuple(config["image_mean"]),
            image_std=tuple(config["image_std"]),
            rescale_factor=config.get("rescale_factor", 1 / 255),
        )

    @property
    def factor(self) -> int:
        return self.patch_size * self.merge_size


@dataclass(frozen=True)
class ProcessedImage:
    """One image as the vision tower reads it: FP32 patch rows, its (t, h, w) patch grid, its input tokens."""

    pixel_values: torch.Tensor
    grid: tuple[int, int, int]
    tokens: int
    digest: str


def smart_resize(
    height: int, width: int, factor: int, min_pixels: int, max_pixels: int
) -> tuple[int, int]:
    """Transformers' ``smart_resize``: both sides a multiple of ``factor``, the area within the budget."""
    if max(height, width) / min(height, width) > MAX_ASPECT_RATIO:
        raise MediaError(
            "image_aspect_ratio",
            f"absolute aspect ratio must be smaller than {MAX_ASPECT_RATIO}, got "
            f"{max(height, width) / min(height, width)}",
            MAX_ASPECT_RATIO,
        )
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def input_tokens(settings: ProcessorSettings, width: int, height: int) -> int:
    """The input tokens of one image of this size; ValueError past the aspect-ratio limit."""
    h, w = smart_resize(
        height, width, settings.factor, settings.min_pixels, settings.max_pixels
    )
    return (
        (h // settings.patch_size)
        * (w // settings.patch_size)
        // settings.merge_size**2
    )


def _resize(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """torchvision's ``resize_image`` for a CPU uint8 batch, bicubic with antialiasing."""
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
        image, size=[height, width], mode="bicubic", align_corners=False, antialias=True
    )
    return image.reshape((*shape[:-3], channels, height, width))


def preprocess(image: Any, digest: str, settings: ProcessorSettings) -> ProcessedImage:
    """One RGB PIL image through the processor (on the CPU device thread): FP32 patch rows and its grid."""
    return on_device_thread(lambda: _preprocess(image, digest, settings))


def load(value: Any, settings: ProcessorSettings) -> tuple[Any, str]:
    """``decode`` and the resize, as a media worker process runs them (``vllm_srun.media``): uint8 pixels and the digest.

    The worker returns the resized uint8 pixels as a NumPy array, an eighth of
    the FP32 patch rows they become, and ``loaded`` finishes them on the
    CPU device thread. The resize computes each output pixel alone, so the
    worker's thread count leaves the pixels bit for bit as ``preprocess``
    gives them.
    """
    picture, digest = decode(value)
    return _resized(picture, settings).numpy(), digest


def loaded(pixels: Any, digest: str, settings: ProcessorSettings) -> ProcessedImage:
    """A ``load`` result through the rest of the processor (on the CPU device thread)."""
    return on_device_thread(
        lambda: _patches(torch.from_numpy(pixels), digest, settings)
    )


def _preprocess(image: Any, digest: str, settings: ProcessorSettings) -> ProcessedImage:
    return _patches(_resized(image, settings), digest, settings)


def _resized(image: Any, settings: ProcessorSettings) -> torch.Tensor:
    """An RGB PIL image as uint8 ``[1, 3, height, width]`` at the processor's size."""
    import numpy as np

    pixels = torch.as_tensor(np.array(image, copy=True))
    pixels = pixels.view(image.size[1], image.size[0], 3).permute(2, 0, 1)
    stacked = torch.stack([pixels])
    _, _, old_height, old_width = stacked.shape
    height, width = smart_resize(
        old_height, old_width, settings.factor, settings.min_pixels, settings.max_pixels
    )
    return _resize(stacked, height, width).contiguous()


def _normalized(resized: torch.Tensor, settings: ProcessorSettings) -> torch.Tensor:
    mean = torch.tensor(settings.image_mean) * (1.0 / settings.rescale_factor)
    std = torch.tensor(settings.image_std) * (1.0 / settings.rescale_factor)
    return (
        resized.to(dtype=torch.float32)
        .sub(mean.view(-1, 1, 1))
        .div_(std.view(-1, 1, 1))
    )


def _patches(
    resized: torch.Tensor, digest: str, settings: ProcessorSettings
) -> ProcessedImage:
    """Resized uint8 pixels rescaled, normalized and laid out as the tower's FP32 patch rows."""
    return _layout(_normalized(resized, settings), digest, settings)


def _layout(
    normalized: torch.Tensor, digest: str, settings: ProcessorSettings
) -> ProcessedImage:
    height, width = normalized.shape[-2:]
    patch, merge, temporal = (
        settings.patch_size,
        settings.merge_size,
        settings.temporal_patch_size,
    )
    batch, channel = normalized.shape[:2]
    grid_h, grid_w = height // patch, width // patch
    patches = normalized.reshape(
        batch, channel, grid_h // merge, merge, patch, grid_w // merge, merge, patch
    ).permute(0, 2, 5, 3, 6, 1, 4, 7)
    rows = (
        patches.unsqueeze(6)
        .expand(-1, -1, -1, -1, -1, -1, temporal, -1, -1)
        .reshape(batch, grid_h * grid_w, channel * temporal * patch * patch)
    )
    return ProcessedImage(
        pixel_values=rows[0],
        grid=(1, grid_h, grid_w),
        tokens=grid_h * grid_w // merge**2,
        digest=digest,
    )


# A Box on a wide, short image (#7011): the vision grid's short axis is padded
# with this grey, centred, before the tower reads it.
PAD_FILL = 238


@dataclass(frozen=True)
class BoxPadding:
    """Pad an image Box's photo to ``rows`` merged rows on its short axis when it is at least ``min_aspect``:1."""

    rows: int
    min_aspect: float = 4.0


def pad_short_axis(
    image: ProcessedImage, padding: BoxPadding, settings: ProcessorSettings
) -> tuple[ProcessedImage, tuple[float, float, float, float]] | None:
    """``image`` with its short axis padded to ``padding.rows`` merged rows, and where the original sits in it
    (left, top, right, bottom, each a fraction of the padded image); None when the image does not need it or the
    padded image would be over the pixel budget.
    """
    _, grid_h, grid_w = image.grid
    patch, merge = settings.patch_size, settings.merge_size
    height, width = grid_h * patch, grid_w * patch
    short, long = min(height, width), max(height, width)
    target = padding.rows * settings.factor
    if short >= target or long < padding.min_aspect * short:
        return None
    if target * long > settings.max_pixels:
        return None
    channel = len(settings.image_mean)
    # The patch rows back to the normalized image: the first temporal copy of each patch.
    normalized = (
        image.pixel_values.view(
            grid_h // merge,
            grid_w // merge,
            merge,
            merge,
            channel,
            settings.temporal_patch_size,
            patch,
            patch,
        )[:, :, :, :, :, 0]
        .permute(4, 0, 2, 5, 1, 3, 6)
        .reshape(1, channel, height, width)
    )
    fill = _normalized(
        torch.full((1, channel, 1, 1), PAD_FILL, dtype=torch.uint8), settings
    )
    new_h, new_w = (target, width) if height < width else (height, target)
    top, left = (new_h - height) // 2, (new_w - width) // 2
    canvas = fill.expand(1, channel, new_h, new_w).clone()
    canvas[:, :, top : top + height, left : left + width] = normalized
    padded = _layout(canvas, f"{image.digest}:pad{new_h}x{new_w}", settings)
    frame = (left / new_w, top / new_h, (left + width) / new_w, (top + height) / new_h)
    return padded, frame
