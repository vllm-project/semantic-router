# Vela Fast and Pico on NVIDIA DGX Spark (GB10)

On 2026-12-25, four models matched the NVIDIA H200 reference on one
DGX Spark (`dgx_spark_gb10`, `sm_121`). Both Engine requests for each
model returned HTTP 200 and reproduced its offline answers exactly.
All Choice labels agreed. The largest absolute probability difference
was 3.63e-7 for `urgent` on Vela3-fast, below the GPU tolerance of 0.02.

| Model | Offline | Engine 1 | Engine 2 | Largest difference | Answer |
| --- | ---: | ---: | ---: | ---: | --- |
| `vllm-sr/vela3-fast` | 8/8 | 8/8 | 8/8 | 3.63e-07 | `urgent` |
| `vllm-sr/vela3.1-fast` | 8/8 | 8/8 | 8/8 | 2.96e-07 | `topic` |
| `vllm-sr/vela3.1-pico-150m` | 41/41 | 41/41 | 41/41 | 1.47e-07 | `domain` |
| `vllm-sr/vela3.1-pico-380m` | 41/41 | 41/41 | 41/41 | 3.54e-07 | `topic` |

Each panel has eight questions. Pico expands the hazard set into
individual Noul scores, giving 41 answer IDs. The comparison covers
the built-in text panels and their numeric answers only. It does not
measure span boundaries, throughput or long-context accuracy.

## Environment

- One NVIDIA GB10, Linux arm64, driver 580.178.04, one replica on
  `cuda:0`, default precision (FP32).
- PyTorch 2.10.0+cu128, CUDA 12.8. PyTorch warned that its listed
  compute capability range ends at 12.0.
- Image `ghcr.io/vllm-project/semantic-router/vllm-sr-cuda:1f9089f70a3a738f8bb8c9c9a16b8de3ec648317`.
- Arm64 manifest `sha256:03ff8387042c3aa32a0e6d1373c9948723e1a5a6d1eb22882fe56074c4707f5f`.
- The local CLI kept Docker's GPU request and omitted
  `--runtime nvidia` on a host without that named runtime (#10026).

## Package pins

All 39 files matched the SHA-256 digests in the runtime registry.

### vela3-fast

- Revision `7cbefd4b92b57234bd0ffb9872451e81abcdac79`.
- Model SHA-256 `5b6858010269f2ce83ee59fdb94b920fac550741970dc045b4b479b86bb6cf92`.

### vela3.1-fast

- Revision `0ed6ed301fbbf0c312f11a13ad17e3a6f8887262`.
- Model SHA-256 `6d3114afbabc23cd6889aea9dc97649de30464a1105416cccdca3cdae8bfd87a`.

### vela3.1-pico-150m

- Revision `dad77ad7a83c884b3e608a58c13cf25beba00803`.
- Model SHA-256 `d3421c0e7d3510bb438179369402a6e1c6ada6bdab7aa217e630e4dee380c268`.

### vela3.1-pico-380m

- Revision `a79cbf66ee09245ef8f40f66afa9bcbd57ccf5a5`.
- Model SHA-256 `82af9e582c58c2bc63fe5d3c556adf9b390ffc0224e50830c6693abab02577bc`.

## Procedure

Run the offline check with the Python runtime extracted from the CUDA
image. Serve each model separately with the same image. Set `MODEL`
to the full ID above. In `engine.yaml`, use a System One listener,
disable routing and bind the decision model to a single `model_runtime`
deployment with the revision above on `cuda:0`.

```bash
python src/model-runtime/tools/golden_answers.py "$MODEL" \
  --device cuda:0 --offline --cache-dir "$PWD/models/model-runtime"
vllm-sr serve "$MODEL" -e --config engine.yaml --platform cuda \
  --device-ids 0 --image-pull-policy never --verbose
```

After the model appeared in `GET /v1/systemone/models`, send two
sequential requests to `POST /v1/systemone`. Use `GOLDEN_STATE` and
`GOLDEN_QUESTIONS` from the model's `vela3` or `vela3_pico` family.
For System One v5, set `type` to `span` on the `pii` and `halu` presets
and include `"roles": {"request":"user","source":"context","answer":"answer"}`
to preserve the roles implicit in the offline panel.

Automatic readiness reported `unverified` with no selected reference
on GB10. Compare the complete answer ID set against the pinned
`cuda:sm_90` entry for each model using the runtime's `compare_answers`
and `GPU_TOLERANCE`. Check Choice labels separately. All eight Engine
responses contained finite values with no missing answers. The runs
completed without inference errors or out-of-memory failures.
