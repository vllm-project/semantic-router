# vela3-fast-vision decisions on NVIDIA H200

The `vela3` family answers vela3-fast-vision's Choice and Noul questions on
one NVIDIA H200 (`sm_90`) with the same bits as the stock-Transformers
reference of [vela3v-parity.md](vela3v-parity.md), run on the same GPU in
FP32. Every comparison the CPU record makes is identical here too. Machine
readable: [`cuda-vela3v-parity.json`](cuda-vela3v-parity.json).

- **Date:** 2026-12-11.
- **Hardware:** NVIDIA H200 (`sm_90`, 143771 MiB), driver 580.196.11.
- **Head:** `71f256b25940b647a2044d4b9f7b74eb8134fa3f` plus this record's
  `--device` option in `tools/vela3v_parity.py`.
- **Package:** `vllm-sr/vela3-fast-vision` at `1e13154c`, every file the
  decision task reads matching the registry pin. The runtime side verified the
  snapshot as that pinned revision.
- **Versions:** PyTorch 2.14.1+cu130, Triton 3.8.0, Transformers 5.20.2 (the
  release's tested version), torchvision 0.29.1, Pillow 13.0.0, tokenizers
  0.23.2, NumPy 2.5.3, Python 3.12.16. There was no Lanczos-to-bicubic
  fallback.
- **Device:** both sides on `cuda:0` in FP32, at PyTorch's default precision
  settings.
- **Tool:** `tools/vela3v_parity.py --package DIR --device cuda:0 --threads 8
  --output cuda-vela3v-parity.json`, about 30 seconds with both loads. A
  second run in the same job gave the same output.

## Criterion

On GPUs the tool uses the bar of the [vela3](vela3-parity.md) and
[vela3_pico](vela31-pico-parity.md) tools: identical input IDs, option spans,
usage and choices, max |Δp| <= 0.02, and the same parameter count on all
three sides. This run also met the CPU bar: every logit, probability and
staged result identical.

## Cases

The 15 requests, 76 frames and 21 questions of
[vela3v-parity.md](vela3v-parity.md#cases), unchanged, with rows of up to
8,581 tokens.

## Results

| Check | Questions | Identical |
| --- | ---: | ---: |
| Input IDs and option spans | 21 | 21 / 21 |
| Logits (max \|Δ\| 0) | 21 | 21 / 21 |
| Choice or Noul, probabilities (max \|Δp\| 0) | 21 | 21 / 21 |
| `usage.input_tokens` | 15 requests | 15 / 15 |

| Stage (5 staged questions) | Identical | Max \|Δ\| |
| --- | ---: | ---: |
| FP32 frames | 5 / 5 | 0 |
| Tower features | 5 / 5 | 0 |
| Final hidden states (the engine's layout) | 5 / 5 | 0 |
| Final hidden states, native stack under the reference's masks | 5 / 5 | 0 |

The reference, the runtime and the pin all count **254,681,857**
parameters.

## Not covered

- **Golden answers.** This record does not add `cuda:sm_90` goldens to
  `registry/golden_answers_vela3.json`.
- **The package's own runtime on CUDA.** It autocasts to BF16 there. By the
  no-package-code rule, the reference is stock classes in FP32, as on the CPU.
- **Other GPUs and thread counts.** One H200 and 8 threads.

## Reproduce

With the package's requirements (Transformers 5.20.2), torchvision 0.27 or
newer and a CUDA build of PyTorch 2.12 or newer:

```bash
python3 -I tools/vela3v_parity.py --package PACKAGE_DIR --device cuda:0 \
  --threads 8 --output OUT.json
```
