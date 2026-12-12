# d3.1-nano golden answers on NVIDIA H200

`registry/golden_answers_decision3.json` gains a `cuda:sm_90` reference for
`vllm-sr/d3.1-nano`, and `registry/kernel_choices.json` pins its forward FLA
kernels for `cuda:sm_90`, as d3-edge's `cuda:sm_89` reference and pins do for
NVIDIA L4 ([`d3-edge-cuda-validation.md`](d3-edge-cuda-validation.md)).

- **Date:** 2026-12-12.
- **Hardware:** NVIDIA H200 (`sm_90`, 143771 MiB), driver 580.196.11.
- **Head:** `0db1d6162ee8e77e7c94099de6629214e7b1d8e8`.
- **Stack:** a venv, not the published image: Python 3.12.16, torch
  2.10.0+cu128 (the version `Dockerfile.extproc` pins for CUDA), Triton 3.6.0,
  fla-core 0.5.2. The package side ran Transformers 5.17.0 and torchvision
  0.25.0+cu128.
- **Package:** d3.1-nano `2235850e` (the pin in `registry/tables/decision3.py`).

## Kernel choices

The package's own runtime (`d3_server.py --device cuda:0 --verify full
--no-warmup`, with `TRITON_CACHE_AUTOTUNING=1`) answered the 19 requests of
`tools/decision3_parity.py`. `tools/kernel_choices.py` read its autotune cache:
one choice for each of the six forward FLA kernels, and six tuning keys for
`chunk_local_cumsum_scalar_kernel`.

## What runs

The receipt of the loaded model after the golden requests ran three times:

- **Fused layers:** none. The fused slots (`add_rmsnorm`, `residual_add`,
  `silu_mul`, `attn_prep`, `gdn_prep`, `gated_rmsnorm`, `sigmoid_gate`) have
  only approximate kernels on CUDA
  ([`cuda-fused-approximate.md`](cuda-fused-approximate.md)), and a BF16
  Decision 3.0 package keeps exact kernels.
- **Kernels:** FLA for `chunk_gated_delta_rule` and
  `chunk_gated_delta_rule_static`; the PyTorch reference for every other slot.
- **Branch graphs:** 5 captures, 15 replays, 2 eager forwards, none failed.

## Golden answers

Before the recording, the H200 answers matched the CPU reference within the
GPU tolerance (0.02) on 4 of 5 golden questions. `image_colour` did not:
`green` is 0.2106 on the H200 and 0.2361 on CPU (0.0254), and its confidence
differs by 0.0250. Its choice (`other`) is the same. d3-edge's CUDA capture
missed its CPU reference on the same question
([`cuda-golden-answers.md`](cuda-golden-answers.md)). The next largest
difference is 0.0187 (`image_colour` `other`); every text answer differs by
less than 0.0035.

The reference is a hardware key, so other NVIDIA architectures still serve
`unverified`. A second load matches it 5 of 5:

```text
golden: {status: matched, checked: 5, matched: 5, reference: cuda:sm_90}
```

## Reproduce

With the package directory on disk:

```bash
TRITON_CACHE_DIR=REF TRITON_CACHE_AUTOTUNING=1 python3 PACKAGE_DIR/d3_server.py \
  --model PACKAGE_DIR --device cuda:0 --verify full --no-warmup --port 8101
python3 - <<'EOF'
import sys
sys.path.insert(0, "tools")
from decision3_parity import collect, panel
collect("http://127.0.0.1:8101", panel())
EOF
python3 tools/kernel_choices.py vllm-sr/d3.1-nano --autotune-cache REF \
  --device-class cuda:sm_90 --fla 0.5.2 --triton 3.6.0
python3 tools/golden_answers.py vllm-sr/d3.1-nano --device cuda:0 \
  --record vllm_srun/registry/golden_answers_decision3.json
vllm-srun serve vllm-sr/d3.1-nano --device cuda:0
```
