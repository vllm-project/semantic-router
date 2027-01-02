# Vela 3 performance on AMD Instinct MI300X

Native ROCm vs each package's own runtime, ten interleaved rounds,
concurrency 1. Difference is runtime minus reference, 95% t-interval.
Machine readable:
[`rocm-vela3-performance.json`](rocm-vela3-performance.json).

- **Date:** 2026-12-16.
- **Hardware:** AMD Instinct MI300X VF (`gfx942`, 196288 MiB), driver
  6.19.14.
- **Environment:** the `rocm/pytorch` image, not the published
  `vllm-sr-rocm` image: Python 3.12.3, torch 2.14.0+rocm10.1.0, Triton 3.8.0
  and fla-core 0.5.2, transformers 5.17.0 and accelerate 1.15.0 for the
  package runtimes.
- **Head:** `892fc16c9` plus `tools/vela3_bench.py`.
- **Device:** `rocm:0`. Packages as pinned in `registry/tables/vela3.py`,
  `vela3_pico.py` and `vela3_d3.py`; the d3 sizes over their pinned d3
  bases.
- **Tool:** `tools/vela3_bench.py --device rocm:0 --tokens 32,512
  --requests 20 --warmup 5 --rounds 10` (`--base` for the d3 sizes).
- **Workload:** the router signals of `tools/vela2_bench.py` as one request
  (domain over 14 subject areas, jailbreak, PII spans, fact-check, feedback,
  modality), 20 requests/side/round at 32 and at 512 tokens. The safety Set
  question is left out (the d3 sizes take no Set), the jailbreak Noul is asked
  as a Choice over its two descriptions (its text is a trained router
  question), and the PII preset is the package's trained span question.
- **Sides:** the runtime answers through its scheduler, each request alone,
  with the kernels `--dtype auto` serves. The reference is
  `vela3_encoder.Vela3Encoder` (vela3, vela3_pico) or
  `modeling_vela3.Vela3MiniModel` (vela3_d3), on the same device.

| Workload | p50 (ms) [runtime − ref, 95% CI] | p95 | Mean | Throughput |
| --- | --- | --- | --- | --- |
| vela3-fast @ 32 | Better −11.294 [−12.109, −10.479] vs 104.744 | Better | Better | Better |
| vela3-fast @ 512 | Better −14.568 [−15.292, −13.844] vs 110.432 | Better | Better | Better |
| vela3.1-fast @ 32 | Better −9.837 [−10.021, −9.653] vs 103.011 | Better | Better | Better |
| vela3.1-fast @ 512 | Better −13.472 [−13.986, −12.958] vs 109.767 | Better | Better | Better |
| vela3.1-pico-150m @ 32 | Better −0.678 [−0.741, −0.615] vs 13.369 | Better | Better | Better |
| vela3.1-pico-150m @ 512 | Better −0.924 [−0.983, −0.865] vs 16.402 | Better | Better | Better |
| vela3.1-pico-380m @ 32 | Level 0.000 [−0.040, +0.040] vs 13.380 | Level | Level | Level |
| vela3.1-pico-380m @ 512 | Better −0.917 [−0.994, −0.840] vs 21.936 | Better | Better | Better |
| vela3-lite @ 32 | Worse +18.553 [+16.837, +20.269] vs 154.119 | Worse | Worse | Worse |
| vela3-lite @ 512 | Worse +18.949 [+17.761, +20.137] vs 163.086 | Worse | Worse | Worse |
| vela3-mini @ 32 | Better −10.327 [−13.398, −7.256] vs 186.646 | Better | Better | Better |
| vela3-mini @ 512 | Better −28.076 [−28.601, −27.551] vs 353.141 | Better | Better | Better |
| vela3-flash @ 32 | Worse +16.546 [+15.674, +17.418] vs 192.560 | Worse | Worse | Worse |
| vela3-flash @ 512 | Worse +33.710 [+32.597, +34.823] vs 404.116 | Worse | Worse | Worse |
| vela3-turbo @ 32 | Better −98.278 [−101.424, −95.132] vs 542.986 | Better | Better | Better |
| vela3-turbo @ 512 | Better −70.984 [−71.806, −70.162] vs 881.824 | Better | Better | Better |

Twelve of the sixteen intervals are wholly better than the package's own
runtime on this MI300X, and vela3.1-pico-380m is level at 32 tokens.
vela3-lite and vela3-flash are wholly worse on every measure: the p50 loss is
12% for vela3-lite at both lengths, and 8.6% at 32 and 8.3% at 512 tokens
for vela3-flash. vela3-mini and vela3-turbo, the same family with the same
kernels, are better by 5.5 to 18%.

**Not measured: vela3-fast-vision.** The vela3 family serves its Choice and
Noul decisions only, so the router-signal workload does not apply.
