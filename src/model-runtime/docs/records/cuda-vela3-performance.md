# Vela 3 performance on NVIDIA H200

Native CUDA vs each package's own runtime, ten interleaved rounds,
concurrency 1. Difference is runtime minus reference, 95% t-interval.
Machine readable:
[`cuda-vela3-performance.json`](cuda-vela3-performance.json).

- **Date:** 2026-12-11.
- **Hardware:** NVIDIA H200 (`sm_90`, 143771 MiB), driver 580.196.11.
- **Environment:** a venv, not the published `vllm-sr-cuda` image: Python
  3.12.16, torch 2.10.0+cu128, Triton 3.6.0 and fla-core 0.5.2 (the CUDA
  image's pins), transformers 5.17.0 and accelerate 1.16.0 for the package
  runtimes.
- **Head:** `71f256b25940b647a2044d4b9f7b74eb8134fa3f` plus
  `tools/vela3_bench.py`.
- **Device:** `cuda:0`. Packages as pinned in `registry/tables/vela3.py`,
  `vela3_pico.py` and `vela3_d3.py`; the d3 sizes over their pinned d3
  bases.
- **Tool:** `tools/vela3_bench.py --device cuda:0 --tokens 32,512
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
| vela3-fast @ 32 | Better −12.175 [−12.380, −11.970] vs 94.359 | Better | Better | Better |
| vela3-fast @ 512 | Better −5.560 [−6.273, −4.847] vs 118.119 | Better | Better | Better |
| vela3.1-fast @ 32 | Better −12.065 [−12.277, −11.853] vs 92.840 | Better | Better | Better |
| vela3.1-fast @ 512 | Better −5.405 [−6.150, −4.660] vs 126.702 | Better | Better | Better |
| vela3.1-pico-150m @ 32 | Better −1.200 [−1.242, −1.158] vs 13.446 | Better | Better | Better |
| vela3.1-pico-150m @ 512 | Better −1.580 [−1.604, −1.556] vs 20.579 | Better | Better | Better |
| vela3.1-pico-380m @ 32 | Better −0.273 [−0.316, −0.230] vs 18.621 | Better | Better | Better |
| vela3.1-pico-380m @ 512 | Better −1.762 [−1.799, −1.725] vs 35.261 | Better | Better | Better |
| vela3-lite @ 32 | Better −12.045 [−15.809, −8.281] vs 184.912 | Better | Better | Better |
| vela3-lite @ 512 | Better −5.360 [−6.197, −4.523] vs 212.549 | Better | Better | Better |
| vela3-mini @ 32 | Better −16.307 [−19.927, −12.687] vs 194.970 | Better | Better | Better |
| vela3-mini @ 512 | Better −8.719 [−9.694, −7.744] vs 371.245 | Better | Better | Better |
| vela3-flash @ 32 | Better −6.145 [−6.817, −5.473] vs 211.602 | Better | Better | Better |
| vela3-flash @ 512 | Better −7.366 [−8.484, −6.248] vs 476.342 | Better | Better | Better |
| vela3-turbo @ 32 | Better −86.884 [−88.622, −85.146] vs 520.986 | Better | Better | Better |
| vela3-turbo @ 512 | Better −54.242 [−55.547, −52.937] vs 790.551 | Better | Better | Better |

Every interval is wholly better than the package's own runtime on this H200.
The p50 gain is 1.5 to 8% at 512 tokens and 1.5 to 17% at 32 tokens
(vela3-turbo the most).

**Not measured: vela3-fast-vision.** The vela3 family serves its Choice and
Noul decisions only, so the router-signal workload does not apply.
