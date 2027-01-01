# vela3-fast-vision decision preprocessing against the package's own runtime

The `vela3` family builds vela3-fast-vision's decision inputs itself: the
images through the package's image processor (`vision_images.py`) and one
sequence per question (`vision_render.py`). This record compares them with
what the package's runtime (`uvb_core.image_prefix` and `decision_example`,
through its `UltraVBertImageProcessor`) computes. No forward runs here.

- **Date:** 2026-11-30, re-recorded without package code on 2026-12-01.
- **Package:** `vllm-sr/vela3-fast-vision` at `1e13154c`, every file the
  decision task reads matching the registry pin.
- **Reference:** Transformers 5.20.2 (the release's tested version), PyTorch
  2.14.1, torchvision 0.29.2, Pillow 13.0.0, tokenizers 0.23.2, on a CPU
  (Apple M-series, macOS), with no Lanczos-to-bicubic fallback.
- **Runtime side:** PyTorch 2.14.1 and Pillow 13.0.0, the runtime's pins.
- **Tool:** `tools/vela3v_decision_cases.py` recorded
  `vllm_srun/testing/data/vela3v_decision_cases.json`: 13 images (square,
  landscape, portrait, odd and extreme aspect ratios, tiny upscaled, large,
  RGBA and palette PNGs), 3 multi-image sets and 6 questions (no image and 1
  to 3 images; string, blank, whitespace-only and JSON states; image and tile
  markers typed in the state; JSON instructions; Noul; described and
  undescribed Choice options). `tests/test_vela3v_preprocess.py` checks the
  runtime against them.
- **No package code:** the tool reads the package only as data. It sets up
  Transformers' own `Idefics3ImageProcessor`, `Idefics3Processor` and
  `GPT2Tokenizer` as `uvb_core.Proc.get` does and builds each sequence as
  `uvb_core.decision_example` does. It reproduced every value of the first
  recording, which ran the package's `uvb_core.py` and, through
  `trust_remote_code`, its image processor.

## Criterion

Exact or failing: every FP32 frame must have the same bytes (its SHA-256),
every image prompt the same text, and every question the same input IDs and
option spans.

## Results

| Check | Cases | Identical |
| --- | ---: | ---: |
| FP32 frames (tiles and global view) | 13 images, 57 frames | 57 / 57 |
| Multi-image frames, in request order | 3 sets, 31 frames | 31 / 31 |
| Image prompt text | 16 | 16 / 16 |
| Decision input IDs and option spans | 6 questions | 6 / 6 |
| Backbone tensor layout derived from `config.json` | 428 tensors | identical |
| Head tensor layout | 6 tensors | identical |

The header parameter count is 254,088,960 for the backbone and 592,897 for
the head, 254,681,857 in all.

## Findings

- **The resize is PyTorch's Lanczos, not Pillow's.** With torchvision 0.27 or
  newer on a CPU, Transformers resizes a uint8 tensor with
  `F.interpolate(mode="lanczos", antialias=True)` (PyTorch 2.12 or newer).
  Pillow's `Image.LANCZOS` differs by 1 or 2 levels on 0.18 % to 0.86 % of
  the values. On an older torchvision, Transformers falls back to bicubic, so
  the tool refuses to record such a run.
- **PyTorch older than 2.12 cannot run the image path.** The CPU (2.14.1) and
  ROCm (2.12.0) images can; the CUDA router image pins 2.10.0, where
  `vision_images.require_lanczos` raises.
- **Every image is tiled and no frame is padded.** The decision edge (1,024)
  is larger than the 512 px tile, so an image is 1 × 2, 2 × 1 or 2 × 2 tiles
  plus the global view, well inside `max_image_tiles` (27), and every pixel
  mask is all true. Verification refuses a package where either would change.
- **The package's image processor is Idefics3's plus a tile cap.**
  `UltraVBertImageProcessor` only lowers the longest edge until an image fits
  in `max_image_tiles`. At the decision edge an image has at most 4 tiles, so
  the cap never acts and Transformers' `Idefics3ImageProcessor` computes the
  same frames; the tool refuses a package where the cap could act.
- **The image prefix starts with `<|endoftext|>`**, which the tokenizer's
  template adds; a request without images is `<|endoftext|>` alone.
- **Typed added tokens read as `?`.** `uvb_core` maps IDs of 49,152 and above
  (image, tile and global markers) to `?`; `<|sep|>` typed in text stays the
  separator, as in the package.
- **The all-zero-tile guard in `uvb_core.image_prefix` cannot fire.** A
  normalized pixel is `(b - 127.5) / 127.5` for a byte `b`, never 0.
