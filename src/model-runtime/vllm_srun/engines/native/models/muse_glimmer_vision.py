"""The Muse Glimmer 1.5 vision tower, adapter, projection and norm: an image's features in the text model's width.

``muse_glimmer`` packages carry it under ``model.vision_tower.``, ``model.vision_adapter.`` and
``model.vision_projection.`` (a release keeps them in its vision pack, ``vision/model.safetensors``). Every operation
follows Transformers 5.17's ``MuseGlimmerVisionModel`` and ``MuseGlimmerVisionAdapter`` as the release's remote code
runs them (its ``features``: the tower, the adapter, the projection, then a weightless RMS norm), with the position
table resampled at the remote code's bilinear taps (``taps``, the ij layout of ``use_ij_pos_encoding``). Each window
of ``pos_emb_height`` x ``pos_emb_height`` patches, and on the full-attention layers each image, attends only to
itself: one SDPA call per segment, as the remote code runs the tower.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

from .common import rotate_half

MODEL_TYPE = "muse_glimmer_vision"
# The encoder layers' norms; ln_pre and ln_post read the config's layer_norm_eps.
LAYER_NORM_EPS = 1e-5
LAYER_TYPES = ("window_attention", "full_attention")
# The index ``windows`` pads a grid with, which no patch has.
PAD = -100


def taps(
    grid_h: int, grid_w: int, side_h: int, side_w: int, ij: bool
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]:
    """Bilinear taps of the ``side_h`` x ``side_w`` position table for one image's patch grid, patches in raster
    order: indices ``[patches, 4]`` into the flattened table and their FP32 weights (a tap outside the table weighs 0).
    ``ij=False`` reads the patch sequence as a ``grid_w`` x ``grid_h`` grid. The remote code's ``taps``, operation for
    operation."""
    if not ij:
        grid_h, grid_w = grid_w, grid_h
    h = (np.arange(grid_h, dtype=np.float32) + np.float32(0.5)) * np.float32(
        side_h / grid_h
    ) - np.float32(0.5)
    w = (np.arange(grid_w, dtype=np.float32) + np.float32(0.5)) * np.float32(
        side_w / grid_w
    ) - np.float32(0.5)
    h0, w0 = np.floor(h).astype(np.int64), np.floor(w).astype(np.int64)
    hf, wf = h - h0.astype(np.float32), w - w0.astype(np.float32)
    idx, wts = [], []
    for dh, fh in ((0, 1 - hf), (1, hf)):
        for dw, fw in ((0, 1 - wf), (1, wf)):
            hh, ww = h0 + dh, w0 + dw
            inside = ((hh >= 0) & (hh < side_h))[:, None] & ((ww >= 0) & (ww < side_w))[
                None, :
            ]
            idx.append(
                (
                    hh.clip(0, side_h - 1)[:, None] * side_w
                    + ww.clip(0, side_w - 1)[None, :]
                ).reshape(-1)
            )
            wts.append((fh[:, None] * fw[None, :] * inside).reshape(-1))
    return np.stack(idx, 1), np.stack(wts, 1)


def interpolation(
    grids: Sequence[tuple[int, int, int]], side_h: int, side_w: int, ij: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """``taps`` of every image, concatenated in patch order (one frame per image)."""
    idx, wts = [], []
    for t, h, w in grids:
        if int(t) != 1:
            raise ValueError("a Muse Glimmer image is one frame")
        index, weight = taps(int(h), int(w), side_h, side_w, ij)
        idx.append(index)
        wts.append(weight)
    return torch.from_numpy(np.concatenate(idx)), torch.from_numpy(np.concatenate(wts))


def positions(grids: Sequence[tuple[int, int, int]]) -> torch.Tensor:
    """``get_vision_position_ids`` unmerged, flipped and offset by one as the tower reads them: ``(w + 1, h + 1)``."""
    out = []
    for t, h, w in grids:
        rows, cols = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        out.append(torch.stack([rows.flatten(), cols.flatten()], dim=-1).repeat(t, 1))
    return torch.cat(out).flip(-1) + 1


def windows(
    grids: Sequence[tuple[int, int, int]], size: int
) -> tuple[torch.Tensor, list[int]]:
    """``get_vision_window_index`` unmerged: the order that lays every ``size`` x ``size`` window out contiguously,
    and the windows' cumulative bounds."""
    index: list[torch.Tensor] = []
    bounds = [0]
    offset = 0
    for t, h, w in grids:
        grid = torch.arange(t * h * w).reshape(t, h, w)
        pad_h, pad_w = size - h % size, size - w % size
        rows, cols = (h + pad_h) // size, (w + pad_w) // size
        padded = F.pad(grid, (0, pad_w, 0, pad_h), "constant", PAD)
        padded = padded.reshape(t, rows, size, cols, size).permute(0, 1, 3, 2, 4)
        padded = padded.reshape(t, rows * cols, size, size)
        lengths = (padded != PAD).sum([2, 3]).reshape(-1)
        flat = padded.reshape(-1)
        index.append(flat[flat != PAD] + offset)
        bounds.extend((lengths.cumsum(0) + bounds[-1]).tolist())
        offset += t * h * w
    unique = bounds[:1] + [b for a, b in pairwise(bounds) if b != a]
    return torch.cat(index), unique


def shuffle_index(grids: Sequence[tuple[int, int, int]], merge: int) -> torch.Tensor:
    """``get_vision_pixel_shuffle_index``: each ``merge`` x ``merge`` block's patches as consecutive rows."""
    out, offset = [], 0
    for t, h, w in grids:
        order = torch.arange(h * w).view(h // merge, merge, w // merge, merge)
        order = order.permute(0, 2, 1, 3).reshape(-1)
        if t > 1:
            order = (order[None] + (torch.arange(t) * h * w)[:, None]).reshape(-1)
        out.append(order + offset)
        offset += t * h * w
    return torch.cat(out)


def rotary(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``apply_rotary_pos_emb_vision``: rotate in FP32, return in each input's dtype."""
    qf, kf = q.float(), k.float()
    c, s = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_out = (qf * c) + (rotate_half(qf) * s)
    k_out = (kf * c) + (rotate_half(kf) * s)
    return q_out.to(q.dtype), k_out.to(k.dtype)


class Attention(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        dim = int(config["hidden_size"])
        self.heads = int(config["num_attention_heads"])
        self.head_dim = dim // self.heads
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)

    def forward(
        self,
        x: torch.Tensor,
        lengths: list[int],
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        n = x.shape[0]
        q = self.q_proj(x).reshape(1, n, -1, self.head_dim)
        k = self.k_proj(x).reshape(1, n, -1, self.head_dim)
        v = self.v_proj(x).reshape(1, n, -1, self.head_dim)
        q, k = rotary(q, k, cos, sin)
        q, k, v = q.transpose(2, 1), k.transpose(2, 1), v.transpose(2, 1)
        parts = [
            F.scaled_dot_product_attention(
                a,
                b,
                c,
                attn_mask=None,
                dropout_p=0.0,
                scale=self.scale,
                is_causal=False,
            )
            .transpose(1, 2)
            .contiguous()
            for a, b, c in zip(
                torch.split(q, lengths, dim=2),
                torch.split(k, lengths, dim=2),
                torch.split(v, lengths, dim=2),
                strict=True,
            )
        ]
        out: torch.Tensor = self.proj(
            torch.cat(parts, dim=1).reshape(n, -1).contiguous()
        )
        return out


class MLP(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        if config.get("hidden_act", "gelu") != "gelu":
            raise ValueError("the Muse Glimmer vision MLP is GELU")
        self.fc1 = nn.Linear(
            int(config["hidden_size"]), int(config["intermediate_size"])
        )
        self.fc2 = nn.Linear(
            int(config["intermediate_size"]), int(config["hidden_size"])
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.fc2(F.gelu(self.fc1(x)))
        return out


class Layer(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.norm1 = nn.LayerNorm(int(config["hidden_size"]), eps=LAYER_NORM_EPS)
        self.norm2 = nn.LayerNorm(int(config["hidden_size"]), eps=LAYER_NORM_EPS)
        self.attn = Attention(config)
        self.mlp = MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        lengths: list[int],
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), lengths, cos, sin)
        out: torch.Tensor = x + self.mlp(self.norm2(x))
        return out


class PatchEmbedder(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        size = int(config["patch_temporal"]) * 3 * int(config["patch_size"]) ** 2
        self.patch_embedding = nn.Linear(size, int(config["hidden_size"]), bias=False)
        self.position_embedding_table = nn.Embedding(
            int(config["pos_emb_height"]) * int(config["pos_emb_width"]),
            int(config["hidden_size"]),
        )


class VisionModel(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.config = config
        hidden, eps = int(config["hidden_size"]), float(config["layer_norm_eps"])
        self.patch_embedder = PatchEmbedder(config)
        self.ln_pre = nn.LayerNorm(hidden, eps=eps)
        self.layers = nn.ModuleList(
            Layer(config) for _ in range(int(config["num_hidden_layers"]))
        )
        self.ln_post = nn.LayerNorm(hidden, eps=eps)
        self.layer_types = list(config["layer_types"])
        if len(self.layer_types) != len(self.layers) or set(self.layer_types) - set(
            LAYER_TYPES
        ):
            raise ValueError(f"layer_types must name {LAYER_TYPES} for every layer")
        self.head_dim = hidden // int(config["num_attention_heads"])
        self.register_buffer(
            "inv_freq", torch.empty(self.head_dim // 4), persistent=False
        )

    def computed_buffers(self) -> None:
        """Axial RoPE inverse frequencies over half the head dim, in FP32 on the CPU, as the remote code sets them."""
        theta = float(self.config["rope_parameters"]["rope_theta"])
        spatial = self.head_dim // 2
        exponents = (
            torch.arange(0, spatial, 2, dtype=torch.float, device="cpu") / spatial
        )
        self.inv_freq = 1.0 / (theta**exponents)

    def rotary(
        self, ids: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """cos and sin of ``(w + 1, h + 1)`` positions, computed in FP32 and returned in ``dtype``."""
        with torch.autocast(device_type=ids.device.type, enabled=False):
            freqs = ids[..., None].float() * self.inv_freq.float().to(ids.device)
            cos, sin = freqs.cos() * 1.0, freqs.sin() * 1.0

        def recompose(freq: torch.Tensor) -> torch.Tensor:
            hw = torch.cat([freq[:, 0], freq[:, 1]], dim=-1)
            return torch.cat([hw, hw], dim=-1)

        return recompose(cos).to(dtype), recompose(sin).to(dtype)

    def forward(
        self, pixel_values: torch.Tensor, grids: list[tuple[int, int, int]]
    ) -> torch.Tensor:
        """Last hidden states of every image's patches, ``merge`` x ``merge`` blocks shuffled into rows."""
        device = pixel_values.device
        config = self.config
        indices, weights = interpolation(
            grids,
            int(config["pos_emb_height"]),
            int(config["pos_emb_width"]),
            bool(config.get("use_ij_pos_encoding", False)),
        )
        embedder = self.patch_embedder
        embeds = embedder.patch_embedding(
            pixel_values.to(dtype=embedder.patch_embedding.weight.dtype)
        )
        pos = (
            embedder.position_embedding_table(indices.to(device))
            * weights.to(device)[:, :, None]
        ).sum(1)
        hidden = self.ln_pre(embeds + pos.to(embeds.dtype))
        order, window_bounds = windows(grids, int(config["pos_emb_height"]))
        order = order.to(device)
        hidden = hidden[order, :]
        cos, sin = self.rotary(positions(grids).to(device)[order, :], hidden.dtype)
        full = [h * w for t, h, w in grids for _ in range(t)]
        windowed = [b - a for a, b in pairwise(window_bounds)]
        for kind, layer in zip(self.layer_types, self.layers, strict=True):
            hidden = layer(
                hidden, full if kind == "full_attention" else windowed, cos, sin
            )
        last: torch.Tensor = self.ln_post(hidden[torch.argsort(order), :])
        merge = int(config["merge_size"])
        dim = last.shape[-1]
        last = last[shuffle_index(grids, merge).to(device)]
        return (
            last.view(-1, merge * merge, dim)
            .permute(0, 2, 1)
            .reshape(-1, dim * merge * merge)
        )


class Adapter(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        if config.get("projector_hidden_act", "gelu") != "gelu":
            raise ValueError("the Muse Glimmer vision adapter is GELU")
        projector = int(config["projector_hidden_size"])
        self.fc1 = nn.Linear(int(config["out_hidden_size"]), projector, bias=False)
        self.fc2 = nn.Linear(projector, projector, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.fc2(F.gelu(self.fc1(x))))


class MuseGlimmerVisionBackbone(nn.Module):
    """The tower and the modules that bring its features to the text model's width (``mobius_mg_vision.features``).

    ``config`` is the package's ``vision_config`` plus the composite config's ``out_hidden_size``,
    ``projector_hidden_size`` and ``projector_hidden_act``, and the text model's ``hidden_size`` and ``rms_norm_eps``
    as ``text_hidden_size`` and ``text_rms_norm_eps``.
    """

    model_type = MODEL_TYPE

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.config = config
        self.merge = int(config["merge_size"])
        self.eps = float(config["text_rms_norm_eps"])
        self.vision_tower = VisionModel(config)
        self.vision_adapter = Adapter(config)
        self.vision_projection = nn.Linear(
            int(config["projector_hidden_size"]),
            int(config["text_hidden_size"]),
            bias=False,
        )
        self.kernels: Any = None

    def computed_buffers(self) -> None:
        self.vision_tower.computed_buffers()

    def forward(
        self,
        pixel_values: torch.Tensor,
        grids: list[tuple[int, int, int]],
        packed: bool = False,
    ) -> torch.Tensor:
        """Image features ``[tokens, text hidden]`` for the patch rows of every image, in order; ``packed`` changes
        nothing (each segment is its own SDPA call)."""
        grids = [(int(t), int(h), int(w)) for t, h, w in grids]
        hidden: torch.Tensor = self.vision_projection(
            self.vision_adapter(self.vision_tower(pixel_values, grids))
        )
        normed = hidden.float()
        normed = normed * torch.pow(
            normed.pow(2).mean(-1, keepdim=True) + self.eps, -0.5
        )
        return normed.type_as(hidden)
