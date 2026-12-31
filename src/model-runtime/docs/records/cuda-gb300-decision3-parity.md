# Decision 3.0 parity and golden answers on NVIDIA GB300

`vllm-sr/d3-edge` serves `/v1/systemone` in BF16 on one NVIDIA GB300 (`gb300`,
`sm_103`) with no HTTP errors, NaNs, OOMs, or missing answers. It matches all
5/5 `cuda:sm_103` golden answers (text and image) across two independent
fresh-cache restarts and agrees with its package's `d3_server.py` reference
server on every decision across all 19 synthetic text, image, and video
requests in `tools/decision3_parity.py` (68 questions, 0 changed decisions).
65 of the 68 questions are within the runtime's GPU tolerance of 0.02. The
other three are the `marker-text` request, which the runtime tokenizes
differently on purpose ([below](#comparison-with-package-d3_serverpy)).

Two runtimes were run on this GPU, and their results are kept apart: current
main, which the recorded references belong to, and the released v0.5.0 image
through the recipe's Engine command
([Engine run](#engine-run-on-the-released-v050-image)).

- **Date:** 2026-12-30.
- **Hardware:** one NVIDIA GB300 (`gb300`, `sm_103`, 284,208 MiB VRAM), one GPU
  of a four-GPU compute tray (GB300 NVL4) with an Arm64 host, driver 580.196.11
  (CUDA 13.0).
- **Head:** `a542f3f918880aaf482bcf357ab59f78870dd71e`, with this record's
  kernel choices and golden answers.
- **Image:** v0.5.0
  `ghcr.io/vllm-project/semantic-router/vllm-sr-cuda@sha256:c76425953ba01af2b33649bd79b304ef272ef1df385d977ca29c4bdf9df87b92`,
  whose linux/arm64 manifest is
  `sha256:285e0ef7fd88dd3cb2f3d5fb78658fe721df5d176f9d741b11e1b221ad816318`.
  The Engine run used it as published. The current-main runs used its Python
  environment with `vllm_srun` imported from the head above.
- **Stack:** Python 3.12.16, PyTorch `2.10.0+cu128`, Triton `3.6.0`, `fla-core`
  `0.5.2`, OpenCV `5.0.0.93`, Pillow `13.0.0`, `tokenizers` `0.23.2`,
  `safetensors` `0.8.0`, `numpy` `2.5.3`. The package reference server
  (`d3_server.py`) ran in a separate venv over the same PyTorch and Triton with
  Transformers `5.17.0`, Accelerate `1.16.0`, torchvision `0.25.0+cu128`, and
  FastAPI, one process on the GPU at a time.
- **Package:** `vllm-sr/d3-edge` at `18d61df78684675463af9ae732872478845c5a79`
  (model SHA-256
  `6e00d04abbdbdf6d35c9e12065769d9edaacc3bfe9404583891797718d239dc8`, manifest
  `2eb3066c44c11555eef253c7f4f3c749e4e6f88863b2dcd1268b276c7b89611c`).
- **Tool:** `tools/golden_answers.py --device cuda:0`,
  `tools/kernel_choices.py --device-class cuda:sm_103 --fla 0.5.2 --triton
  3.6.0`, and `tools/decision3_parity.py` (19 requests: 11 text, 5 image, 3
  video; each sent twice per process; `--systemone-schema vllm-sr/4.0` for the
  panel's `images` and `videos` fields).

## Golden answers, kernel pins, and restart repeatability

These are current-main results. The six forward FLA kernels were captured from
the reference server's autotune cache under `cuda:sm_103` (`fla 0.5.2`, `triton
3.6.0`) in `vllm_srun/registry/kernel_choices.json`, and `cuda:sm_103` golden
answers were recorded with them in
`vllm_srun/registry/golden_answers_decision3.json`. Two independent
`vllm-srun serve` processes, each started with a fresh empty `--autotune-cache`
and `--result-cache-entries 0`, then ran the full 19-request panel.

| Model | Revision | Ready VRAM | Golden `cuda:sm_103` (Start 1 & 2) | Prior refs matched (GPU tol 0.02) | Restart Start 1 vs Start 2 |
| --- | --- | ---: | ---: | --- | --- |
| `d3-edge` | `18d61df7` | 4,680 MiB | 5/5 | 5/5 `cuda:sm_89`, 5/5 `rocm`, 4/5 `cpu` | 19/19 exact (`max_delta = 0.0`) |

A second reference server's cache held other configurations for four of the six
kernels, but the pin does not decide the answers: a start without it gave the
same answers on all 19 requests. Recording the golden answers a second time
reproduced them exactly.

Not every start was identical. Of eight batched starts on this GPU, two
earlier ones answered the `difficulty` question of `long-text` with a score
0.0164 higher (largest probability change 0.0071, same decision) and matched
the others on the remaining 18 requests (the captures of those two were not
kept). That answer is the one the row gives when it runs alone (`--max-num-seqs
1`), so it follows how the batcher grouped the request's three rows.

## Comparison with package `d3_server.py`

The published `d3_server.py` ran alone on `cuda:0` (`--verify full
--no-warmup`, `TRITON_CACHE_AUTOTUNING=1`) to collect frozen reference
responses for the 19-request panel, then stopped before `vllm-srun serve`
started. These are current-main results, and both starts gave the same
differences. Questions are compared by the runtime's own rule
(`compare_answers`, GPU tolerance 0.02).

| Model | HTTP 200 & stable | Changed decisions | Questions within 0.02 | Max \|dp\| (excl. `marker-text` & `.confidence`) | Largest case | Max score change |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `d3-edge` | 19/19 | 0 | 65/68 (65/65 without `marker-text`) | 0.0061 | `math` | 0.0097, `math` (`long-text` 0.0037) |

Two expected behavioral differences separate the current runtime from the
older published `d3_server.py` snapshot:

- **Control tokens (`marker-text`):** all three of its questions fall outside
  the tolerance, with the same decisions. Since
  [#6997](https://github.com/vllm-project/semantic-router/pull/6997),
  `vllm-srun` reads literal control tokens in user text (here `<|im_start|>` and
  `<|vision_start|>`) as plain text rather than special tokens, so the two sides
  read different prompts (341 input tokens against 323). Probabilities move by
  up to 0.1516 and the score by 0.3615. The cause is the prompt, not the GPU: a
  package server changed to read those tokens as text matched the v0.5.0 Engine
  run on 68/68 questions and on token usage.
- **Confidence field (`.confidence`):** the runtime's current confidence
  formula differs from the older `d3_server.py` implementation even when the
  underlying class probabilities agree.

The tool's own exact comparison also requires equal `.confidence`, values and
token usage, so it passes 0/19 requests on current main and 2/19 in the Engine
run below.

The image's NVRTC 12.8 cannot compile for `sm_103`, which Transformers' image
path needs, so the reference server alone ran with NVRTC `12.9.86` preloaded.
`vllm-srun serve` ran on the image's own libraries.

## Engine run on the released v0.5.0 image

This run is separate from the current-main results above. The `vllm-sr` 0.5.0
CLI served the model with the recipe's Engine command, `vllm-sr serve
vllm-sr/d3-edge -e --platform cuda`, pinned to one GPU, the package revision and
the image above:

```bash
vllm-sr serve vllm-sr/d3-edge -e --platform cuda --device-ids 0 -dp 1 \
  --revision 18d61df78684675463af9ae732872478845c5a79 \
  --config engine.yaml --image "$IMAGE" --image-pull-policy never \
  --gateway standalone --minimal --startup-timeout 900
```

`engine.yaml` pins the same revision and adds a `vllm-sr/4.0` listener for the
panel's `images` and `videos` fields.

| Check, two starts with empty state | Result (the same in both) |
| --- | --- |
| HTTP 200 & stable | 19/19 |
| Errors, missing answers, NaNs, OOMs | 0 |
| Changed decisions against `d3_server.py` | 0 |
| Questions within 0.02 | 65/68 (65/65 without `marker-text`) |
| Largest difference (excl. `marker-text` & `.confidence`) | 4.1e-10 |
| Ready VRAM | 4,702 MiB |
| Golden status | `unverified`: v0.5.0 has no `cuda:sm_103` reference |
| Start 1 against Start 2 | 19/19 exact (`max_delta = 0.0`) |

The run was in a Kubernetes pod of the pinned image with one GPU and no Docker
daemon. The CLI was unmodified, but a stand-in `docker` command started the
container command it generated as a process in that pod. Image pulls, port
publishing, container networks and the `--gpus` and `--runtime` flags were
therefore not exercised.

Because v0.5.0 matches the reference this closely on the same GPU, the larger
differences on current main come from runtime changes after v0.5.0.

## Scope

This record covers `vllm-sr/d3-edge` on one NVIDIA GB300 only and makes no claim
for other models, hardware or memory sizes.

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
