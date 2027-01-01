# Decision 3.0 CPU golden references with PyTorch 2.16.0

The CPU images move from PyTorch 2.14.1 to 2.16.0. In FP32 every built-in
model with a CPU reference still matches it. In BF16 every Decision 3.0 size
misses its reference, by up to 0.008, as it did from 2.10.0 to 2.14.1
([PyTorch 2.14 record](d3-cpu-goldens-pytorch-2.14.md)). No golden decision
changes. All of Decision 3.0's CPU references are re-recorded with 2.16.0. On
the typed-decisions TEST set the move changes 0.6% of BF16 decisions, about as
many for the better as for the worse.

- **Date:** 2026-12-23, 2026-12-28 and 2027-01-01.
- **Hosts:** an AMD EPYC 9454 (Zen 4, Genoa) recorded the references without
  zentorch; an AMD EPYC 9755 (Zen 5, Turin) recorded those with it, because
  zentorch's kernels run from Turin onwards, and checked all of them. Both have
  AVX-512 with BF16.
- **Packages:** Python 3.12, PyTorch 2.16.0+cpu and the lock; the revisions
  `registry/tables/decision3.py` pins. 32 threads, tcmalloc preloaded.
- **zentorch:** 2.16.0.0 (zentorch `0657295`, ZenDNN `b7ad86bb4`). The PyPI
  wheel recorded the references; the decisions ran on a build from the same
  source, which records identical values.

## What moves

Largest difference between the 2.14.1 and the 2.16.0 references, over the
values readiness compares:

| Model | FP32 (`cpu`) | AVX-512 BF16 | AVX-512 BF16, zentorch | AVX2 BF16 |
| --- | ---: | ---: | ---: | ---: |
| d3-edge | 1.1e-6 | 0.0039 | 0.0014 | 0.0072 |
| d3-lite | 2.9e-7 | 0.0053 | 0.0061 | 0.0025 |
| d3-nano | 2.5e-6 | 0.0068 | 0.0062 | 0.0042 |
| d3-mini | 1.2e-6 | 0.0026 | 0.0073 | 0.0024 |
| d3-flash | 6.6e-7 | 0.0027 | 0.0011 | 0.0020 |
| d3-turbo | 4.6e-7 | 0.0020 | 0.0034 | 0.0076 |
| d3 | 4.6e-7 | 0.0022 | 0.0025 | 0.0027 |
| d3-ultra | 1.8e-7 | 0.0034 | 0.0050 | 0.0016 |

The generic `cpu@bfloat16` references equal the AVX-512 BF16 ones and move
with them. d3.1-nano has an FP32 reference only, which moves by 2.2e-6. The
other built-in models compute in FP32 on a CPU, and all of those with a CPU
reference match it on 2.16.0. The GPU and NPU references are unchanged.

## Decisions

typed-decisions TEST at concurrency 8, `--dtype auto` (BF16), the same runtime
with each PyTorch: 400 cases (2,000 decisions), and the first 100 cases (500)
for d3 and d3-ultra.

| Model | Changed | Right to wrong / wrong to right | Accuracy, 2.14.1 to 2.16.0 | Mean \|Δp\| |
| --- | ---: | ---: | --- | ---: |
| d3-edge | 5 | 3 / 1 | 0.4220 to 0.4210 | 0.0038 |
| d3-lite | 18 | 9 / 5 | 0.5230 to 0.5210 | 0.0043 |
| d3-nano | 13 | 5 / 5 | 0.6205 to 0.6205 | 0.0038 |
| d3-mini | 9 | 5 / 2 | 0.7320 to 0.7305 | 0.0026 |
| d3-flash | 9 | 3 / 6 | 0.7030 to 0.7045 | 0.0025 |
| d3-turbo | 15 | 9 / 5 | 0.7275 to 0.7255 | 0.0033 |
| d3 | 1 | 0 / 0 | 0.6500 to 0.6500 | 0.0023 |
| d3-ultra | 2 | 2 / 0 | 0.6780 to 0.6740 | 0.0027 |
| **All** | **72 of 13,000** | **36 / 24** | | |

With zentorch's linear (`VLLM_SRUN_ZENTORCH=1`):

| Model | Changed | Right to wrong / wrong to right | Accuracy, 2.14.1 to 2.16.0 | Mean \|Δp\| |
| --- | ---: | ---: | --- | ---: |
| d3-edge | 8 | 2 / 5 | 0.4195 to 0.4210 | 0.0038 |
| d3-lite | 23 | 10 / 6 | 0.5225 to 0.5205 | 0.0042 |
| d3-nano | 14 | 7 / 6 | 0.6210 to 0.6205 | 0.0039 |
| d3-mini | 5 | 0 / 4 | 0.7285 to 0.7305 | 0.0026 |
| d3-flash | 8 | 6 / 2 | 0.7045 to 0.7025 | 0.0024 |
| d3-turbo | 18 | 9 / 7 | 0.7295 to 0.7285 | 0.0031 |
| d3 | 3 | 0 / 1 | 0.6500 to 0.6520 | 0.0024 |
| d3-ultra | 2 | 1 / 1 | 0.6820 to 0.6820 | 0.0029 |
| **All** | **81 of 13,000** | **35 / 32** | | |

No accuracy difference is significant (McNemar p at least 0.12 per model). The
zentorch rows also change the zentorch build, from 2.14.1.2 to 2.16.0.0,
because each build serves one PyTorch minor version.

## Checks

On the EPYC 9755, each size in a process of its own, against the new
references:

| Served as | Reference | Result |
| --- | --- | --- |
| BF16 | `cpu:x86_64:avx512:bf16_native:amd@bfloat16` | 8 of 8 sizes, 5 of 5 answers, exact |
| BF16, zentorch | `cpu:x86_64:avx512:bf16_native:amd:zentorch@bfloat16` | 8 of 8 sizes, 5 of 5 answers, exact |
| FP32 | `cpu` | 8 of 8 sizes, 5 of 5 answers, exact |
| FP32, zentorch | `cpu` | 8 of 8 sizes, 5 of 5 answers, within 1e-5 |

- Both zentorch rows hold for the PyPI wheel and for the source build.
- A second zentorch build (zentorch `43cf48a`, ZenDNN `e0169d77b`) matches the
  zentorch references exactly at all 8 sizes.
- On the EPYC 9454 with `ATEN_CPU_CAPABILITY=avx2 ONEDNN_MAX_CPU_ISA=AVX2`, all
  8 sizes match the `cpu:x86_64:avx2:bf16_emulated@bfloat16` references exactly
  at `--dtype bfloat16`.

## Not covered

- Intel hosts with AVX-512 BF16 or AMX, and Arm.
- The cause of the BF16 differences was not traced to an operation, as it was
  for 2.14.1.
- The Vela 3.0 d3 sizes record no golden references and load `unverified`.

## Reproduce

In an environment with the images' PyTorch and the lock, from
`src/model-runtime`, natively first:

```bash
record() {
  python tools/golden_answers.py --family decision3 --device cpu "$@" \
    --record vllm_srun/registry/golden_answers_decision3.json
}
record --dtype bfloat16
ATEN_CPU_CAPABILITY=avx2 ONEDNN_MAX_CPU_ISA=AVX2 record --dtype bfloat16
record --dtype float32
# AMD EPYC Turin or later, with a zentorch built for this PyTorch:
VLLM_SRUN_ZENTORCH=1 record --dtype auto --cpu-bf16
```

The recorder names the AVX2 key with the CPU vendor and adds BF16 keys to
d3.1-nano; this change keeps the existing AVX2 key name and leaves d3.1-nano
with its FP32 reference.
