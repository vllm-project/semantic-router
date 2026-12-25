# Decision 2.0 on the vllm engine: answers against native on NVIDIA H200

The `vllm` engine's answers against the native engine's, on one GPU and the
public MMLU-Pro panel (400 prompts). Every prompt runs as one request in its
released forwards. Machine readable:
[`cuda-decision2-vllm-parity.json`](cuda-decision2-vllm-parity.json).

- **Date:** 2026-12-11.
- **Hardware:** NVIDIA H200 (`sm_90`, 143771 MiB). Driver 580.196.11.
- **Software:** Python 3.12.16, torch 2.14.0+cu130, Triton 3.8.0, vLLM
  0.35.0, fla-core 0.5.2.
- **Code:** #8484 (`ccb94d338`) plus the `--engine` option of `gpu_parity.py`.
- **Device / options:** `cuda:0`, both engines at their defaults.
- **Prompts:** the first 400 questions of MMLU-Pro's test split (MIT,
  revision `b189ec765aa7`), each with one five-way Choice question about its
  subject, as built in [`rocm-mi300x-fused.md`](rocm-mi300x-fused.md#reproduce).
  The released typed-final panel of the native records is not public.

| Model | Identical prompts | Choice changes | Max \|Δp\| | Rerun identical |
| --- | ---: | ---: | ---: | ---: |
| Kai-0.6B | 0 / 400 | 1 | 0.0177 | 400 / 400 |
| Eos-0.8B | 0 / 400 | 3 | 0.0193 | 400 / 400 |
| Sol-2B | 0 / 400 | 5 | 0.0150 | 400 / 400 |
| Nox-4B | 0 / 400 | 4 | 0.0206 | 400 / 400 |
| Lux-9B | 0 / 400 | 2 | 0.0180 | 400 / 400 |

- **Every model changes a few choices.** vLLM runs its own GEMM, attention
  and gated-delta kernels, so every probability moves by rounding and no
  prompt stays byte-identical. 1 to 5 of 400 choices change (0.25% to
  1.25%), and no probability moves more than 0.021.
- **A rerun is deterministic.** A second process returns byte-identical
  answers for all 400 prompts on every model.
- **Not measured:** batch invariance (the native engine is not batch-invariant
  either, [`decision1-parity.md`](decision1-parity.md#batch-invariance)) and
  Vega-27B.

## Reproduce

The first run has no reference, so it exits 1 after it writes `native.jsonl`.

```bash
python3 tools/gpu_parity.py --package PACKAGE_DIR --released /dev/null \
  --panel mmlu_pro:mmlu_pro_prompts.jsonl:400 --device cuda:0 --answers native.jsonl --output native.json
python3 tools/gpu_parity.py --package PACKAGE_DIR --released native.jsonl \
  --panel mmlu_pro:mmlu_pro_prompts.jsonl:400 --device cuda:0 --engine vllm --answers vllm.jsonl --output vllm.json
python3 tools/gpu_parity.py --package PACKAGE_DIR --released vllm.jsonl \
  --panel mmlu_pro:mmlu_pro_prompts.jsonl:400 --device cuda:0 --engine vllm --output rerun.json
```
