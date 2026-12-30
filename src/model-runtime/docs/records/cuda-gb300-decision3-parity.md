# Decision 3.0 parity and golden answers on NVIDIA GB300

`vllm-sr/d3-edge` serves `/v1/systemone` in BF16 on one NVIDIA GB300 (`gb300`,
`sm_103`) with no HTTP errors, NaNs, OOMs, or missing answers. It matches all
5/5 `cuda:sm_103` golden answers (text and image) across two independent
fresh-cache restarts and agrees with its package's `d3_server.py` reference
server on every decision across all 19 synthetic text, image, and video
requests in `tools/decision3_parity.py` (68 questions, 0 changed decisions).

- **Date:** 2026-12-30.
- **Hardware:** one NVIDIA GB300 (`gb300`, `sm_103`, 284,208 MiB VRAM), one GPU
  of a four-GPU compute tray (GB300 NVL4) with an Arm64 host, driver 580.196.11
  (CUDA 13.0).
- **Head:** `a542f3f918880aaf482bcf357ab59f78870dd71e`, with this record's
  kernel choices and golden answers.
- **Stack:** the Arm64 v0.5.0 Router CUDA image's Python 3.12.16 environment,
  running `vllm_srun` from the head above: PyTorch `2.10.0+cu128`, Triton
  `3.6.0`, `fla-core` `0.5.2`, OpenCV `5.0.0.93`, Pillow `13.0.0`,
  `tokenizers` `0.23.2`, `safetensors` `0.8.0`, `numpy` `2.5.3`. The package
  reference server (`d3_server.py`) ran in a separate venv over the same
  PyTorch and Triton with Transformers `5.17.0`, Accelerate `1.16.0`,
  torchvision `0.25.0+cu128`, and FastAPI, one process on the GPU at a time.
- **Package:** `vllm-sr/d3-edge` at `18d61df78684675463af9ae732872478845c5a79`.
- **Tool:** `tools/golden_answers.py --device cuda:0`,
  `tools/kernel_choices.py --device-class cuda:sm_103 --fla 0.5.2 --triton
  3.6.0`, and `tools/decision3_parity.py` (19 requests: 11 text, 5 image, 3
  video; each sent twice per process; `--systemone-schema vllm-sr/4.0` for the
  panel's `images` and `videos` fields).

## Golden answers, kernel pins, and restart repeatability

The six forward FLA kernels were captured from the reference server's autotune
cache under `cuda:sm_103` (`fla 0.5.2`, `triton 3.6.0`) in
`vllm_srun/registry/kernel_choices.json`, and `cuda:sm_103` golden answers were
recorded with them in `vllm_srun/registry/golden_answers_decision3.json`. Two
independent `vllm-srun serve` processes, each started with a fresh empty
`--autotune-cache` and `--result-cache-entries 0`, then ran the full 19-request
panel.

| Model | Revision | Ready VRAM | Golden `cuda:sm_103` (Start 1 & 2) | Prior refs matched (GPU tol 0.02) | Restart Start 1 vs Start 2 |
| --- | --- | ---: | ---: | --- | --- |
| `d3-edge` | `18d61df7` | 4,680 MiB | 5/5 | 5/5 `cuda:sm_89`, 5/5 `rocm`, 4/5 `cpu` | 19/19 exact (`max_delta = 0.0`) |

A start without the `cuda:sm_103` kernel pin also gave the same answers on all
19 requests, and recording the golden answers a second time reproduced them
exactly.

Not every start was identical. Of eight batched starts on this GPU, two
earlier ones answered the `difficulty` question of `long-text` with a score
0.0164 higher (largest probability change 0.0071, same decision) and matched
the others on the remaining 18 requests. That answer is the one the row gives
when it runs alone (`--max-num-seqs 1`), so it follows how the batcher grouped
the request's three rows.

## Comparison with package `d3_server.py`

The published `d3_server.py` ran alone on `cuda:0` (`--verify full
--no-warmup`, `TRITON_CACHE_AUTOTUNING=1`) to collect frozen reference
responses for the 19-request panel, then stopped before `vllm-srun serve`
started. Both starts gave the same differences.

| Model | HTTP 200 & stable | Changed decisions | Max \|dp\| (excl. `marker-text` & `.confidence`) | Largest case | Max score change |
| --- | ---: | ---: | ---: | --- | --- |
| `d3-edge` | 19/19 | 0 | 0.0061 | `math` | 0.0097, `math` (`long-text` 0.0037) |

Two expected behavioral differences separate the current runtime from the
older published `d3_server.py` snapshot:

- **Control tokens (`marker-text`):** since
  [#6997](https://github.com/vllm-project/semantic-router/pull/6997),
  `vllm-srun` reads literal control tokens in user text as plain text rather
  than special tokens (`usage.input_tokens` differs by +18). Probabilities on
  that request move by up to 0.1516 and its score by 0.3615, with the same
  decisions.
- **Confidence field (`.confidence`):** the runtime's current confidence
  formula differs from the older `d3_server.py` implementation even when the
  underlying class probabilities agree.

The image's NVRTC 12.8 cannot compile for `sm_103`, which Transformers' image
path needs, so the reference server alone ran with NVRTC `12.9.86` preloaded.
`vllm-srun serve` ran on the image's own libraries.

## Released v0.5.0 runtime

On the same GPU, the released v0.5.0 Router CUDA image also served the panel
through `vllm-sr serve` in two starts with empty state: 19/19 HTTP 200 and
stable each time, 0 changed decisions, and at most 4.1e-10 from the reference
outside `marker-text` and `.confidence`. The larger differences above therefore
come from runtime changes after v0.5.0, not from the GPU. v0.5.0 has no
`cuda:sm_103` reference, so its workers reported the golden status `unverified`.

## Scope

This record covers `vllm-sr/d3-edge` on one NVIDIA GB300 (`sm_103`) only and
makes no claim for other models, NVIDIA B300, or other `sm_103` hardware.

## Reproduce

From `src/model-runtime`:

```bash
python3 tools/golden_answers.py vllm-sr/d3-edge --device cuda:0 \
  --autotune-cache "$(mktemp -d)"
vllm-srun serve vllm-sr/d3-edge --device cuda:0 --host 127.0.0.1 --port 8102 \
  --systemone-schema vllm-sr/4.0 --autotune-cache "$(mktemp -d)" \
  --result-cache-entries 0
```

Check `data[0].golden` at `http://127.0.0.1:8102/v1/models` for
`status: matched` and `reference: cuda:sm_103`, then compare two independent
fresh-cache starts with `tools/decision3_parity.py`.
