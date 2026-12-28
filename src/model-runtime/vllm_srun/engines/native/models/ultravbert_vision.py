"""UltraVBERT's vision tower (vela3-fast-vision): the SigLIP trunk and the pixel-shuffle connector.

Reproduces ``ModernVBertModel.get_image_features`` as the package's modeling
code runs it: Transformers' ``SiglipVisionModel`` (patch convolution plus
learned positions, pre-norm layers, the post LayerNorm) read at its
``last_hidden_state``, then ``ModernVBertConnector`` (its pixel shuffle and a
bias-free projection) and, with ``connector_norm``, UltraBERT's RMSNorm. The
SigLIP pooling head is loaded, as the release loads it, but never run: the
model drops its output. Parameter names match the checkpoint's
(``vision_model.``, ``connector.``); the text stack that shares the file
(``text_model.``) belongs to the backbone and is never read here.

The config is the model's own (``vision_config``, ``text_config``,
``pixel_shuffle_factor``, ``connector_norm``); the tower reads the text
config's ``hidden_size`` and ``rms_norm_eps`` only.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ....accel.kernels import KernelSet
from .siglip import SiglipVisionBackbone, vision_config
from .ultrabert import UltraBertRMSNorm

MODEL_TYPE = "ultravbert_vision"


def pixel_shuffle(hidden_states: torch.Tensor, factor: int) -> torch.Tensor:
    """``ModernVBertConnector.pixel_shuffle``: ``[frames, side², dim]`` to ``[frames, side²/factor², dim·factor²]``.

    The same views, permutes and reshapes in the same order, so each output
    feature concatenates the same patches.
    """
    frames, length, dim = hidden_states.size()
    side = int(length**0.5)
    hidden_states = hidden_states.view(frames, side, side, dim)
    hidden_states = hidden_states.view(frames, side, side // factor, dim * factor)
    hidden_states = hidden_states.permute(0, 2, 1, 3)
    hidden_states = hidden_states.reshape(
        frames, side // factor, side // factor, dim * factor**2
    )
    hidden_states = hidden_states.permute(0, 2, 1, 3)
    return hidden_states.reshape(frames, length // factor**2, dim * factor**2)


class UltraVBertConnector(nn.Module):
    """Pixel shuffle, ``modality_projection`` (no bias), then ``norm`` (RMSNorm, or identity without ``connector_norm``)."""

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        vision, text = vision_config(config["vision_config"]), config["text_config"]
        self.factor = int(config["pixel_shuffle_factor"])
        self.modality_projection = nn.Linear(
            vision["hidden_size"] * self.factor**2, text["hidden_size"], bias=False
        )
        self.norm: nn.Module = (
            UltraBertRMSNorm(text["hidden_size"], text.get("rms_norm_eps", 1e-6))
            if config["connector_norm"]
            else nn.Identity()
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        projected = self.modality_projection(pixel_shuffle(hidden_states, self.factor))
        out: torch.Tensor = self.norm(projected)
        return out


class UltraVBertVisionTower(nn.Module):
    """Frames ``[F, C, S, S]`` to merged features ``[F · (S/patch)² / merge², text hidden]``, frames in order.

    Each frame is one tile or global view, its grid ``(1, S/patch, S/patch)``;
    ``merge`` is the pixel-shuffle factor, so a frame's ``(S/patch)²``
    patches become ``(S/patch)² / merge²`` features (``ImageInputs``).
    """

    model_type = MODEL_TYPE
    # The text stack shares the checkpoint file under this prefix (``weights.load_backbone``).
    unread_prefixes = ("text_model.",)

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.config = config
        self.vision_model = SiglipVisionBackbone(config["vision_config"])
        self.connector = UltraVBertConnector(config)
        self.merge = self.connector.factor
        vision = self.vision_model.config
        self.side = vision["image_size"] // vision["patch_size"]
        if self.side % self.merge:
            raise ValueError(
                f"{self.side} patches a side do not shuffle by a factor of {self.merge}"
            )
        self._kernels: KernelSet | None = None

    @property
    def kernels(self) -> KernelSet | None:
        return self._kernels

    @kernels.setter
    def kernels(self, kernels: KernelSet | None) -> None:
        """The engine binds kernels to the tower; the SigLIP trunk runs with them too."""
        self._kernels = kernels
        self.vision_model.kernels = kernels

    def forward(
        self, pixel_values: torch.Tensor, grids: list[tuple[int, int, int]]
    ) -> torch.Tensor:
        """The trunk's ``last_hidden_state`` through the connector; the pooling head never runs."""
        frame = (1, self.side, self.side)
        if len(grids) != pixel_values.shape[0] or any(grid != frame for grid in grids):
            raise ValueError(
                f"each of the {pixel_values.shape[0]} frames needs the grid {frame}, got {grids}"
            )
        features: torch.Tensor = self.connector(self.vision_model.trunk(pixel_values))
        return features.reshape(-1, features.shape[-1])
