# Record: the fused attention slot on Ascend 910B1 and Ascend 910_9362

Status: **measured on a scratch checkout, kernel gated off by default** — op-level and
end-to-end numbers below on two SoCs; the package's `npu` golden answers are not yet
re-recorded, so `MEASURED_APPROXIMATE` stays empty.

## End-to-end (121, Ascend 910B1, vela3-mini, one question, serial, P50)

The slot on, `VLLM_SRUN_FUSED_ATTN=1`, `FLA_NPU_APPROXIMATE=1`, golden reference
temporarily removed so the load gate could run:

| prompt tokens | reference (masked math path) | fused slot | change |
|---|---|---|---|
| 4,157 | 0.280 s | 0.253 s | −10% |
| 8,205 | 0.636 s | 0.541 s | −15% |
| 16,302 | 1.855 s | 1.241 s | −33% |
| 32,500 | `413 request_too_large` (80 GiB ask) | **2.93 s** | unblocked |

The answers stayed put at the lengths that ran on both arms (4k `other`, 8k
`other`, 16k `medical`), so the divergence the load gate reports is inside the
probability values, not the decisions.

## End-to-end (199, Ascend 910_9362, vela3-mini, one question, serial, P50)

Same arms and flags (CANN 9.1.0, soc_version `ascend910_93`); the fused arm's
input token counts are 4,082 / 8,174 / 16,366 / 32,749:

| prompt tokens | reference (masked math path) | fused slot | change |
|---|---|---|---|
| 4,082 | 0.327 s | 0.307 s | −6% |
| 8,174 | 0.774 s | 0.673 s | −13% |
| 16,366 | 2.165 s | 1.511 s | −30% |
| 32,749 | `413 request_too_large` (58.99 GiB ask) | **3.75 s** | unblocked |

The answers stayed put here too (4k `other`, 8k `other`, 16k `medical`).

## What changed

`accel/npu_fused.py` gains an approximate `sdpa` wrapper over
`torch_npu.npu_fusion_attention`, registered by `accel/npu.py` only when both
hold:

- the SoC's CANN soc_version is listed in `npu_fused.MEASURED_APPROXIMATE`
  (currently **empty**), and
- the deployment sets `VLLM_SRUN_FUSED_ATTN=1`.

The SoCs measured here are `ascend910b` (Ascend 910B1) and `ascend910_93`
(Ascend 910_9362), the keys `accel/npu_soc.py` resolves those names to. Neither
key is listed yet, so this PR registers the slot on no SoC and the environment
variable alone changes nothing. The wrapper takes only the mask-free,
non-causal shape; a causal call or any real mask stays on `kernels.sdpa_ref`.

## Why

Measured on 121 (Ascend 910B1, CANN 8.5.1, torch_npu 2.10.0.post4, vela3-mini
weights, 16 heads / 4 KV heads / head_dim 256 / BF16, non-causal):

| input | 32k latency | peak HBM |
|---|---|---|
| `F.scaled_dot_product_attention`, no mask | 0.124 s | **1.12 GiB** (fused) |
| `F.scaled_dot_product_attention`, `[1,1,1,32768]` all-True mask | — | **OOM, 80.0 GiB asked** (math) |
| `npu_fusion_attention`, no mask | 0.121 s | 1.12 GiB |

The decisions forward passes `noncausal_masks()`'s `[B,1,1,L]` mask, which is
always given even when nothing is padded, and that shape is what takes the
eager op off its fused path: the score matrix `[16, 32500, 32500]` in FP32 is
63 GiB. The runtime turns the resulting `OutOfMemoryError` into
`413 request_too_large` (`scheduler/scheduler.py:_out_of_memory`).

Sequence alignment is not the trigger: 32496 / 32500 / 32640 / 32768 behave the
same. `tools/npu_fused_attn_parity.py` reproduces these op-level rows (the
reference under the broadcast mask, no mask and an explicit `[S,S]` mask, then
the slot) at the lengths in `--lengths` (4k / 8k / 16k / 32k by default).

## Numerics: the gate rejects it today

With the wrapper on and the package's recorded `npu` golden answers present,
the readiness check fails at load:

```text
loading vela3-mini failed: golden answers differ from the reference
```

`supervision/readiness.py` compares the answers to the recorded reference, and
the fused op's accumulation order differs from the math path's. On the bare op
the BF16 difference is at the floor (max|Δ| 4.9e-4 against an explicit-mask
call), but the package gate compares answer probabilities exactly.

## What a record needs before this turns on

1. Re-record the package's `npu` golden answers on the fused path (the registry
   already carries an `npu` block for `vllm-sr/vela3-mini`, so the format
   exists), and state the max|Δ| against the math path per question.
2. Add the two measured keys, `ascend910b` and `ascend910_93`, to
   `npu_fused.MEASURED_APPROXIMATE` once step 1 lands. Until then the slot
   registers on no SoC and `VLLM_SRUN_FUSED_ATTN=1` alone changes nothing.

## Measurements on file

- `/dataset/home/jinghaoyu/sr-npu/attn-fusion/data/FINDINGS.md` (op-level, gate, baselines)
- `op_probe_v2.json`, `sdpa_mask_v4.json`, `sdpa_align_v5.json` (raw rows)
- `baseline_121.json` (ref arm and fla arm, 2k → 32k)
- `/home/j00987262/sr-npu/fused-attn-199/results/sr_results.json` (910_9362, fused arm)
- `/home/j00987262/sr-npu/bench/sr_results.json` (910_9362, reference arm)
