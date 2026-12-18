from __future__ import annotations

import ctypes
import os
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ...plugins.base import ForwardBatch
from ..native.models.qwen3_5 import rope_index


class Projector:
    def __init__(self, path: Path, model: Any, metal: bool, threads: int | None):
        lib = self.lib = import_module("llama_cpp.mtmd_cpp")
        params = lib.mtmd_context_params_default()
        params.use_gpu = metal
        if threads:
            params.n_threads = threads
        self.ctx = lib.mtmd_init_from_file(os.fsencode(path), model, params)
        if not self.ctx:
            raise RuntimeError("cannot load the d3-nano vision projector")

    def close(self) -> None:
        self.lib.mtmd_free(self.ctx)

    def encode(self, patches: torch.Tensor, h: int, w: int, width: int) -> torch.Tensor:
        lib = self.lib
        pixels = (
            patches.reshape(h // 2, w // 2, 2, 2, 3, 2, 16, 16)[:, :, :, :, :, 0]
            .permute(0, 2, 5, 1, 3, 6, 4)
            .reshape(-1, 3)
        )
        data = ((pixels + 1) * 127.5).round().clamp(0, 255).byte().contiguous().numpy()
        with ExitStack() as cleanup:
            bitmap = lib.mtmd_bitmap_init(
                w * 16, h * 16, data.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            )
            if not bitmap:
                raise RuntimeError("cannot allocate the llama.cpp bitmap")
            cleanup.callback(lib.mtmd_bitmap_free, bitmap)
            chunks = lib.mtmd_input_chunks_init()
            if not chunks:
                raise RuntimeError("cannot allocate llama.cpp image chunks")
            cleanup.callback(lib.mtmd_input_chunks_free, chunks)
            part = lib.mtmd_input_part(None, bitmap)
            parts = (ctypes.POINTER(lib.mtmd_input_part) * 1)(ctypes.pointer(part))
            if lib.mtmd_tokenize_from_parts(self.ctx, chunks, parts, 1, False):
                raise RuntimeError("cannot prepare the llama.cpp image")
            for i in range(lib.mtmd_input_chunks_size(chunks)):
                chunk = lib.mtmd_input_chunks_get(chunks, i)
                if (
                    lib.mtmd_input_chunk_get_type(chunk)
                    != lib.MTMD_INPUT_CHUNK_TYPE_IMAGE
                ):
                    continue
                count = lib.mtmd_input_chunk_get_n_tokens(chunk)
                if count != h * w // 4:
                    raise ValueError(
                        f"projector produced {count} tokens for a {h} by {w} patch grid"
                    )
                if lib.mtmd_encode_chunk(self.ctx, chunk):
                    raise RuntimeError("llama.cpp image encoding failed")
                output = lib.mtmd_get_output_embd(self.ctx)
                if not output:
                    raise RuntimeError("the projector returned no features")
                return torch.from_numpy(
                    np.ctypeslib.as_array(output, shape=(count, width)).copy()
                )
        raise RuntimeError("the projector returned no image features")


def decode(lib: Any, ctx: Any, batch: ForwardBatch, out: torch.Tensor) -> None:
    images = batch.images
    if images is None or images.features is None or images.videos is not None:
        raise ValueError("llama.cpp needs projected image features")
    positions = rope_index(
        batch.input_ids, batch.attention_mask, images.grids, images.token_id, 2
    )
    features = images.features.float().contiguous().numpy()
    if features.shape != (
        int((batch.input_ids == images.token_id).sum()),
        out.shape[1],
    ):
        raise ValueError("projector output does not match image tokens")
    index = 0
    for i, length in enumerate(batch.lengths):
        lib.llama_memory_clear(lib.llama_get_memory(ctx), True)
        inputs = lib.llama_batch_ext_init(ctx)
        if not inputs:
            raise RuntimeError("cannot allocate llama.cpp image batch")
        try:
            for token, pos in zip(
                batch.input_ids[i, -length:].tolist(),
                positions[:, i, -length:].T.tolist(),
            ):
                if token == images.token_id:
                    data = features[index].ctypes.data_as(
                        ctypes.POINTER(ctypes.c_float)
                    )
                    idx = lib.llama_batch_ext_add_embd(
                        inputs, 0, lib.llama_embd(data, 1, out.shape[1])
                    )
                    index += 1
                else:
                    idx = lib.llama_batch_ext_add_token(inputs, 0, token)
                if idx < 0 or not lib.llama_batch_ext_set_pos(
                    inputs, idx, (lib.llama_pos * 4)(*pos, 0)
                ):
                    raise RuntimeError("cannot set llama.cpp image positions")
                lib.llama_batch_ext_set_output_embd(inputs, idx, True)
            status = lib.llama_process(ctx, lib.LLAMA_PROCESS_TYPE_DECODE, inputs)
            if status:
                raise RuntimeError(
                    f"llama.cpp image decode failed with status {status}"
                )
            row = lib.llama_get_embeddings_seq(ctx, 0)
            if not row:
                raise RuntimeError("no image embedding")
            out[i].numpy()[:] = np.ctypeslib.as_array(row, shape=(out.shape[1],))
        finally:
            lib.llama_batch_ext_free(inputs)
