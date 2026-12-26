# vela3_d3 family (`vela3-lite` and `vela3-mini`) parity on NVIDIA GeForce RTX 4090

Both Vela 3.0 d3-size models that fit on one 24 GB NVIDIA GeForce RTX 4090
(`rtx_4090`, `sm_89`) — `vela3-lite` and `vela3-mini` — serve `/v1/decisions`
in BF16 on one RTX 4090 with no errors, NaNs, or OOMs. Both match 4/4 of their
recorded `cuda:sm_89` golden answers and 4/4 of their ROCm (and NPU, for
`vela3-mini`) golden answers, and agree with each package's own runtime
(`modeling_vela3.py`) on every Choice, Noul, and Score decision and every
input-token count across 40 generated requests (`tools/vela3_d3_parity.py`,
`--count 40 --seed 0`).

- **Date:** 2026-12-24.
- **Hardware:** one NVIDIA GeForce RTX 4090 (`rtx_4090`, `sm_89`, 24,564 MiB
  VRAM), driver 610.57.04 (CUDA 13.3).
- **Head:** `a537accd0c527aef1139cbfe49b985669dc9c3d8`.
- **Stack:** isolated Python 3.12.16 venvs inside a `vastai/pytorch` base
  container (not the published Router CUDA image), pinned to
  `Dockerfile.extproc`'s CUDA dependencies: PyTorch `2.10.0+cu128`, Triton
  `3.6.0`, `fla-core` `0.5.2`, `tokenizers` `0.23.2`, `safetensors` `0.8.0`,
  `numpy` `2.5.3`. The package reference side ran in a separate venv with
  Transformers `5.17.0` and Accelerate `1.16.0` (one process on the GPU at a
  time).
- **Packages:**
  - `vllm-sr/vela3-lite` at `c789afd6fbeaceb3c734b95b9ca3ad9772a7f434` over
    `vllm-sr/d3-lite` at `9c10703193afc7c7d28c88201c0364bfbbf58320`
  - `vllm-sr/vela3-mini` at `bbc0206efbbbee5d41955b429e98238b5ad32252` over
    `vllm-sr/d3-mini` at `566da0ea398e27184472add700499245ed09af35`
- **Tool:** `tools/golden_answers.py --device cuda:0`, `vllm-srun serve
  <model> --device cuda:0`, and `tools/vela3_d3_parity.py` (`generate --count
  40 --seed 0`, `reference --device cuda:0`, `compare --device cuda:0`, GPU
  bar 0.02).

## Golden answers and live serving

Both models already carry `cuda:sm_89` golden answers in
`vllm_srun/registry/golden_answers_vela3_d3.json` (kept unmodified). On the
RTX 4090 with PyTorch `2.10.0+cu128`, `tools/golden_answers.py --device
cuda:0` and live `vllm-srun serve <model> --device cuda:0` both matched every
recorded reference, reported `golden.status: matched` and
`golden.reference: cuda:sm_89` at `/v1/models`, and answered live Choice and
Span requests on `/v1/decisions` with HTTP 200.

| Model | Revision | `cuda:sm_89` | `rocm` | `npu` | Live serve reload | Ready VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `vela3-lite` | `c789afd6` | 4/4 | 4/4 | — | 4/4 (`cuda:sm_89`) | 2,796 MiB |
| `vela3-mini` | `bbc0206e` | 4/4 | 4/4 | 4/4 | 4/4 (`cuda:sm_89`) | 11,626 MiB |

## Parity results (`--count 40 --seed 0`, `cuda:0`)

| Model | Questions | Input-token mismatches | Choice / Noul / Score changed | Choice max \|dp\| | Noul max \|dp\| | Score max \|dp\| | Span identical / total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vela3-lite` | 310 | 0 | 0 | 0.0240 (3 > 0.02) | 0.0093 | 0.0077 | 77 / 86 |
| `vela3-mini` | 290 | 0 | 0 | 0.0227 (2 > 0.02) | 0.0047 | 0.0055 | 71 / 79 |

Every Choice, Noul, and Score decision agrees (0 changed decisions across all
600 questions), and every request's input-token count matches. The five
decisions with probability delta slightly above 0.02 (`vela3-lite`: `domain`
0.0212, `r_harm` 0.0215, `factcheck` 0.0240; `vela3-mini`: `scenario` 0.0214,
`r_harm` 0.0227) are the same order of magnitude as the CPU record's 0.023
([`vela3-d3-parity.md`](vela3-d3-parity.md)) and change no decision.

## Span differences (intentional post-package runtime fixes)

All differing span questions reflect intentional contract fixes in the runtime
that postdate the published packages' `modeling_vela3.py`:

- **Default span target without an `answer` part
  ([#6956](https://github.com/vllm-project/semantic-router/pull/6956)):** 6 of
  9 span diffs on `vela3-lite` (requests 7, 15, 27, 31, 35) and 7 of 8 on
  `vela3-mini` (requests 3, 7, 11, 15, 19, 39) have two-part states
  `{"user", "context"}` with no `"answer"`. The older package code reads the
  last part (`"context"`), whereas the runtime intentionally reads `"user"`.
- **Whole-entity decoding under raised thresholds and evidence edge trimming
  ([#7000](https://github.com/vllm-project/semantic-router/pull/7000)):** the
  remaining 3 diffs on `vela3-lite` (request 6 `evidence` trims leading space
  `300..404` -> `301..404`; request 25 and request 28 whole-entity decoding
  under thresholds) and 1 on `vela3-mini` (request 21 under `threshold: 0.48`)
  come from the runtime's updated span decoder.

## Scope

This record covers one NVIDIA GeForce RTX 4090 (24 GB VRAM, `sm_89`) only and
makes no claim for other NVIDIA architectures or memory sizes.

## Reproduce

From `src/model-runtime` (shown for `vela3-mini`; repeat for `vela3-lite`):

```bash
python3 tools/golden_answers.py vllm-sr/vela3-mini --device cuda:0
vllm-srun serve vllm-sr/vela3-mini --device cuda:0 --host 127.0.0.1 --port 8100
python3 tools/vela3_d3_parity.py generate --package PACKAGE_DIR --count 40 --seed 0 --output req.jsonl
PACKAGE_PYTHON tools/vela3_d3_parity.py reference --package PACKAGE_DIR --base BASE_DIR \
  --requests req.jsonl --output ref.jsonl --device cuda:0
python3 tools/vela3_d3_parity.py compare --package PACKAGE_DIR --base BASE_DIR \
  --requests req.jsonl --reference ref.jsonl --output out.json --device cuda:0
```
