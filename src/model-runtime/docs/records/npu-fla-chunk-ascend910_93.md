# The fla-npu Ascend C chunk on Ascend 910B3-class (ascend910_93)

Precedents: `npu-fla-chunk-ascend950dt.md` (the slot's first SoC round and the
consent verdict), `npu-fla-chunk-ascend910b1.md` (the a2 wheel's first round).

## What was measured

The `chunk_gated_delta_rule` slot of the d3 decision models on a two-chip
Ascend 910 card whose chip reports `Ascend910_9362` and whose CANN
soc_version is `ascend910_93` (20 cube / 40 vector cores, 168 MB L2, 64 GB
HBM per chip; openEuler 22.03 aarch64, CANN 9.1.0, driver 26.1.1,
torch 2.10.0, torch_npu 2.10.0.post4, fla-npu a2 wheel 26.9.1 whose custom
OPP reports compiler 9.1.0).

| T | reference (`kernels.chunk_gated_delta_rule_ref`) | fla-npu Ascend C | speedup | max \|fla − ref\| |
| --- | --- | --- | --- | --- |
| 256 | 27.54 ms | 0.433 ms | 64× | 9.8e-4 |
| 1343 | 140.12 ms | 1.035 ms | 135× | 9.8e-4 |
| 3900 | 376.24 ms | 2.154 ms | 175× | 9.8e-4 |

The reference path matches the 910B1 round within 6% at the same shapes
(27.5 vs 28.9 ms at T=256; 140.1 vs 147.6 ms at T=1343), and the kernel's
time stays flat enough in T that the win grows with row length, as there.
Every divergence sits at 9.8e-4, under the 3.9e-3 BF16 GDN rounding floor
(arXiv:2609.04098) the earlier rounds reported.

## Serving impact

`vllm-sr/vela3-mini` (BF16, d3-mini base) on the image's serve path, the
59-request agent-trajectory corpus (37 django + 22 sympy requests, two
questions each), reference serve and fla serve back-to-back on the same chip:

| metric | reference kernels | fla-npu Ascend C |
| --- | --- | --- |
| django median / p95 | 18.609 / 19.472 s | **0.624 / 0.711 s** |
| sympy median / p95 | 21.797 / 25.108 s | **0.805 / 0.954 s** |
| calibrated `max_num_batched_tokens` | 256 | **4,096** |
| calibration probe (2048 tokens) | 4,998.9 ms | **150.7 ms** |

The batching recovery is the same cascade the 910B1 round recorded: at
~2.4 ms per metered token the calibration's 0.3 s forward cap pins the token
budget at 256, so every forward carries one row; with the chunk at
~0.07 ms/token the same calibration lands at 4,096 tokens. Measured
384–5,610 metered tokens per request: 13.86 s → 0.45 s at the same input.

## Numerics

The serve-level comparison over the 59 requests' answers (118 answers: the
paired choice and score difficulty readouts):

- **0 choice flips**; max |Δp| / |Δscore| 0.0125 (django) and 0.0095 (sympy)
  against the reference serve's recorded outputs.
- Kernel level, random inputs at the served shape: max |Δ| 9.8e-4, at the
  BF16 GDN rounding floor.
- Not covered by this round: the per-layer injection and FP64 audit probes
  the 910B1 round ran, and the 60-leaf label-diff corpus (this round used the
  trajectory corpus above). The quantized d3 combination remains unmeasured
  here, as on the other SoCs.

## Registration

The slot registers on this SoC through four gates, all required: the
soc_version recorded here (`ascend910_93`, `accel/npu_soc.py`), the device's
measured set (`accel/npu_fla.py`), the family's approximate consent scoped to
the npu (`DtypePolicy.approximate_kernels` with
`approximate_accelerators={"npu"}`), and the explicit `FLA_NPU_APPROXIMATE`
opt-in. A registration self-test runs the slot once on a small shape and keeps
the reference when it cannot launch.

## Environment caveats

The a2 wheel ships its kernels under `ascend910b`; CANN resolves this chip to
`ascend910_93`, so the run mirrored the wheel's AI-core kernel directories
(the `kernel` and `kernel/config` subtrees for `ascend910b`, under its
`op_impl`) to `ascend910_93` inside a container-local overlay. The tables
above are that arrangement's numbers, validated against the reference; a wheel
built for `ascend910_93` is required before this SoC is expected to run
without the overlay. The self-test above is what keeps a wheel without those
kernels on the reference instead of failing requests.

The packaged example wrapper imports `fla_npu.ops.triton`, and the triton
build available for this stack is CPython 3.11-only while the image runs
3.12. The run therefore called the composite Ascend C op
(`npu_chunk_gated_delta_rule_fwd`) directly, with the q/k l2norm applied in
torch outside the kernel — the same placement as the example, whose l2norm
runs through a triton kernel. The kernel and its arguments are otherwise the
example's.
