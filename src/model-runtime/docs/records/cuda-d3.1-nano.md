# d3.1-nano golden answers on NVIDIA H200

`registry/golden_answers_decision3.json` gains a `cuda:sm_90` reference for
`vllm-sr/d3.1-nano`, and `registry/kernel_choices.json` pins its forward FLA
kernels for `cuda:sm_90`, as d3-edge's `cuda:sm_89` reference and pins do for
NVIDIA L4 ([`d3-edge-cuda-validation.md`](d3-edge-cuda-validation.md)).

- **Date:** 2026-12-12; package parity and the recheck on 2026-12-16, both
  repeated on 2026-12-26.
- **Hardware:** NVIDIA H200 (`sm_90`, 143771 MiB), driver 580.196.11.
- **Head:** `0db1d6162ee8e77e7c94099de6629214e7b1d8e8` for the recording;
  `defe9448db20152711c694dbe56c42730fe087b3` for the package parity and the
  recheck; `342b921b41fd34383c0fea7b0d1d37bed0234b4e` for the repeat, with the
  same results.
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

## Package parity

The package's own runtime (`d3_server.py --device cuda:0 --verify full
--no-warmup`) and the native runtime answered the 19 requests of
`tools/decision3_parity.py` and the two golden requests on the same H200: 21
requests, 73 questions, each sent twice.

```text
package vs native start 1: 21/21 answered, 73/73 decisions equal, max |dp| 0.0087 on 20 requests
package vs native start 2: 21/21 answered, 73/73 decisions equal, max |dp| 0.0087 on 20 requests
native start 1 vs start 2: 21/21 exact, max_numeric_delta=0.0
```

Each native start had its own empty Triton cache and reported
`golden: {status: matched, checked: 5, matched: 5, reference: cuda:sm_90}`.

Unlike d3-edge on NVIDIA L4
([`d3-edge-cuda-validation.md`](d3-edge-cuda-validation.md)), the two runtimes
are not bit-identical, so the tool's own exact count is 0 of 21:

- **Probabilities.** No request is exact. The largest difference is 0.0087
  (`video`); the golden requests differ by at most 0.0016 (text) and 0.0015
  (image).
- **`marker-text`.** The 21st request differs by 0.3143 and reads 213 tokens
  natively against 207 in the package. Its state holds literal control tokens
  (`<|im_start|>`, `<|vision_start|>`), which the native runtime reads as text
  since #6997 and the package reads as tokens.
- **Confidence.** The native runtime writes System One's Choice and Score
  confidence (#5275); the package writes one minus the normalized entropy. The
  comparison above leaves confidence out.
- **Request form.** The package takes `images` and `videos`, so the native
  runtime ran with `--systemone-schema vllm-sr/4.0`.

On `image_colour`, `green` is 0.2095 from the package and 0.2106 natively, so
the 0.025 gap to the CPU reference (0.2361) is the device's, not the native
runtime's.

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

For the package parity, start both servers:

```bash
python3 PACKAGE_DIR/d3_server.py --model PACKAGE_DIR --device cuda:0 \
  --verify full --no-warmup --port 8101
vllm-srun serve vllm-sr/d3.1-nano --device cuda:0 --port 8102 \
  --systemone-schema vllm-sr/4.0 --result-cache-entries 0
```

Then compare the 19 requests and the two golden requests from
`src/model-runtime`:

```python
import sys

sys.path.insert(0, "tools")
from decision3_parity import collect, panel
from vllm_srun.families.decision3 import family

golden = {
    "golden-text": {"state": family.GOLDEN_STATE, "questions": family.GOLDEN_QUESTIONS},
    "golden-image": {
        "state": "Describe the attached image.",
        "questions": family.GOLDEN_IMAGE_QUESTIONS,
        "images": [family.GOLDEN_IMAGE],
    },
}
cases = panel() + [{"id": name, "body": body} for name, body in golden.items()]
package, native = (collect(f"http://127.0.0.1:{port}", cases) for port in (8101, 8102))


def values(answer):
    return {"yes": answer["noul"], "no": 1 - answer["noul"]} if answer["type"] == "noul" else answer["probabilities"]


for left, right in zip(package, native, strict=True):
    pairs = [(values(a), values(right["response"]["answers"][key])) for key, a in left["response"]["answers"].items()]
    equal = sum(max(a, key=a.get) == max(b, key=b.get) for a, b in pairs)
    delta = max(abs(a[key] - b[key]) for a, b in pairs for key in a)
    print(f"{left['id']}: {equal}/{len(pairs)} decisions equal, max |dp| {delta:.4f}")
```
