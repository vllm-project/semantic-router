# Decision 3.0 parity and golden answers on NVIDIA GeForce RTX 4090

All five Decision 3.0 models that fit on one 24 GB NVIDIA GeForce RTX 4090
(`rtx_4090`, `sm_89`) — `d3-edge`, `d3-lite`, `d3-nano`, `d3.1-nano`, and
`d3-mini` — serve `/v1/systemone` in BF16 on one RTX 4090 with no HTTP errors,
NaNs, OOMs, or missing answers. Every model matches all 5/5 `cuda:sm_89`
golden answers (text and image) across two independent fresh-cache restarts
and agrees with its package's `d3_server.py` reference server on every
decision across all 19 synthetic text, image, and video requests in
`tools/decision3_parity.py` (95 requests / 340 questions total, 0 changed
decisions).

- **Date:** 2026-12-24.
- **Hardware:** one NVIDIA GeForce RTX 4090 (`rtx_4090`, `sm_89`, 24,564 MiB
  VRAM), driver 610.57.04 (CUDA 13.3).
- **Head:** `a537accd0c527aef1139cbfe49b985669dc9c3d8`.
- **Stack:** isolated Python 3.12.16 venvs inside a `vastai/pytorch` base
  container (not the published Router CUDA image), pinned to
  `Dockerfile.extproc`'s CUDA dependencies: PyTorch `2.10.0+cu128`, Triton
  `3.6.0`, `fla-core` `0.5.2`, OpenCV `5.0.0.93`, Pillow `13.0.0`,
  `tokenizers` `0.23.2`, `safetensors` `0.8.0`, `numpy` `2.5.3`. The package
  reference server (`d3_server.py`) ran in a separate venv with Transformers
  `5.17.0`, Accelerate `1.16.0`, torchvision `0.25.0+cu128`, and FastAPI, one
  process on the GPU at a time.
- **Packages:**
  - `vllm-sr/d3-edge` at `18d61df78684675463af9ae732872478845c5a79`
  - `vllm-sr/d3-lite` at `a8d25a91ef75552803f7009d25b7bd435991abd9`
  - `vllm-sr/d3-nano` at `3aeb1c22a5632aac72353c36b3d0111c40e7dbf4`
  - `vllm-sr/d3.1-nano` at `2235850e24a41221d669e87578e87f845dd3388b`
  - `vllm-sr/d3-mini` at `a475367de0d8133a3c1a2a0dc12303d89cfa2ab4`
- **Tool:** `tools/golden_answers.py --device cuda:0`,
  `tools/kernel_choices.py --device-class cuda:sm_89 --fla 0.5.2 --triton
  3.6.0`, and `tools/decision3_parity.py` (19 requests: 11 text, 5 image, 3
  video; each sent twice per process; `--systemone-schema vllm-sr/4.0` for the
  panel's `images` and `videos` fields).

## Golden answers, kernel pins, and restart repeatability

`d3-edge` kept its existing L4 `cuda:sm_89` golden reference and FLA kernel
choices untouched and matched 5/5 on both independent empty-cache restarts.
For `d3-lite`, `d3-nano`, `d3.1-nano`, and `d3-mini`, the six forward FLA
kernels were captured from the reference oracle's autotune cache under
`cuda:sm_89` (`fla 0.5.2`, `triton 3.6.0`) in
`vllm_srun/registry/kernel_choices.json`, and `cuda:sm_89` golden answers were
recorded in `vllm_srun/registry/golden_answers_decision3.json`. Two
independent `vllm-srun serve` processes per model, each started with a fresh
empty `--autotune-cache` and `--result-cache-entries 0`, then ran the full
19-request panel.

| Model | Revision | Ready VRAM | Golden `cuda:sm_89` (Start 1 & 2) | Prior refs matched (GPU tol 0.02) | Restart Start 1 vs Start 2 |
| --- | --- | ---: | ---: | --- | --- |
| `d3-edge` | `18d61df7` | 2,038 MiB | 5/5 (existing L4 pin) | 5/5 `cuda:sm_89`, 5/5 `rocm`, 4/5 `cpu` | 18/19 exact, 0 changed decisions (`long-text` 0.0146) |
| `d3-lite` | `a8d25a91` | 2,542 MiB | 5/5 | 5/5 `cpu`, 5/5 `rocm` | 19/19 exact (`max_delta = 0.0`) |
| `d3-nano` | `3aeb1c22` | 5,192 MiB | 5/5 | 5/5 `cpu`, 4/5 `rocm` | 19/19 exact (`max_delta = 0.0`) |
| `d3.1-nano` | `2235850e` | 5,204 MiB | 5/5 | 5/5 `rocm:gfx942`, 4/5 `cpu` | 19/19 exact (`max_delta = 0.0`) |
| `d3-mini` | `a475367d` | 9,874 MiB | 5/5 | 5/5 `cpu`, 4/5 `rocm`, 4/5 `npu` | 19/19 exact (`max_delta = 0.0`) |

On `d3-edge`, Start 1 and Start 2 matched identically on 18 of 19 cases; the
`long-text` case varied by at most 0.0146 with 0 changed decisions because the
existing L4 `cuda:sm_89` kernel pin was left unmodified.

## Comparison with package `d3_server.py`

Each model's published `d3_server.py` ran alone on `cuda:0` (`--verify full
--no-warmup`, `TRITON_CACHE_AUTOTUNING=1`) to collect frozen reference
responses for the 19-request panel, then stopped before `vllm-srun serve`
started (keeping VRAM within 24 GB for all sizes, including `d3-mini`).

| Model | HTTP 200 & stable | Changed decisions | Max \|dp\| (excl. `marker-text` & `.confidence`) | Largest case |
| --- | ---: | ---: | ---: | --- |
| `d3-edge` | 19/19 | 0 | 0.0104 | `multiple-images` |
| `d3-lite` | 19/19 | 0 | 0.0046 | `long-text` |
| `d3-nano` | 19/19 | 0 | 0.0128 | `long-text` |
| `d3.1-nano` | 19/19 | 0 | 0.0150 | `video` |
| `d3-mini` | 19/19 | 0 | 0.0212 | `multiple-images` (`long-text` 0.0144) |

Two expected behavioral differences separate the current runtime from the
older published `d3_server.py` snapshots:

- **Control tokens (`marker-text`):** since
  [#6997](https://github.com/vllm-project/semantic-router/pull/6997),
  `vllm-srun` reads literal control tokens (`[Q]`, `[O]`, `<|im_start|>`,
  `<|vision_start|>`) in user text as plain text rather than special tokens
  (`usage.input_tokens` differs by +18 on `d3-*` and +6 on `d3.1-nano`).
- **Confidence field (`.confidence`):** the runtime's current confidence
  formula differs from the older `d3_server.py` implementation even when the
  underlying class probabilities agree.

Across all 95 requests and 340 questions, every Choice, Noul, and Score
decision matches with zero errors, NaNs, or OOMs.

## Scope

This record covers one NVIDIA GeForce RTX 4090 (24 GB VRAM, `sm_89`) only and
makes no claim for other NVIDIA architectures or memory sizes.

## Reproduce

From `src/model-runtime` (shown for `d3-mini`; repeat for `d3-edge`,
`d3-lite`, `d3-nano`, `d3.1-nano`):

```bash
python3 tools/golden_answers.py vllm-sr/d3-mini --device cuda:0 \
  --autotune-cache "$(mktemp -d)"
vllm-srun serve vllm-sr/d3-mini --device cuda:0 --host 127.0.0.1 --port 8102 \
  --systemone-schema vllm-sr/4.0 --autotune-cache "$(mktemp -d)" \
  --result-cache-entries 0
```

Check `data[0].golden` at `http://127.0.0.1:8102/v1/models` for
`status: matched` and `reference: cuda:sm_89`, then compare two independent
fresh-cache starts with `tools/decision3_parity.py`.
