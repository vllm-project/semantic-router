# d3.1-nano golden answers on CPU

On 2026-12-24, `vllm-sr/d3.1-nano` at revision `2235850e` served on one
Intel Xeon CPU host and matched all five golden answers against the `cpu`
reference, in three fresh processes. Across two of those processes, the 19
requests in `tools/decision3_parity.py` gave identical answers and usage.

- **Package:** `vllm-sr/d3.1-nano` `2235850e24a41221d669e87578e87f845dd3388b`
  (`model_sha256` `9d8d0491…23656`, `manifest_sha256`
  `e32817a1…3b8b`). The native runtime verified all ten package files.
- **Host:** two Intel Xeon Gold 6530 sockets (Emerald Rapids, 32 cores each,
  AVX-512 with native BF16 and AMX), 1 TiB of host memory, Ubuntu 22.04,
  Linux 5.15. No GPU was used (`--device cpu`, `CUDA_VISIBLE_DEVICES=`).
  The host was shared with other jobs. The model ran with `--threads 16`.
- **Software:** the runtime at `6d5b2661`, installed from
  `src/model-runtime` with `requirements-lock.txt` into Python 3.12.16, with
  PyTorch 2.14.1+cpu (MKL 2024.2, oneDNN 3.12.0). NumPy 2.5.3,
  tokenizers 0.23.2, safetensors 0.8.0, OpenCV 5.0.0.93 and Pillow 13.0.0
  came from the lock. The account on this host could not use a container
  runtime, so the run used no image and has no image digest.
  `src/model-runtime/Dockerfile` installs the same PyTorch and lock. There
  is no driver on CPU.
- **Precision:** `--dtype auto`, which computes Decision 3.0 in FP32 on a CPU
  ([record](d3-cpu-fp32.md)).

## Golden answers

```bash
vllm-srun serve vllm-sr/d3.1-nano --device cpu --threads 16
```

The runtime looked up `cpu:x86_64:avx512:bf16_native:intel` and
`cpu:x86_64:avx512:bf16_native`. Neither key has a d3.1-nano reference, so
readiness used the generic `cpu` reference, recorded with PyTorch
2.14.1+cpu. Each process reported this at `/v1/models`:

```json
{"status": "matched", "checked": 5, "matched": 5, "reference": "cpu"}
```

Two processes ran with `--systemone-schema vllm-sr/4.0` and one without it.
`tools/golden_answers.py vllm-sr/d3.1-nano --device cpu` prints this host's
answers without comparing them. Its `previous` field showed 5 of 5 against
`cpu`. The 16 compared numbers (probabilities and Noul values) are at most
6.6e-7 from the reference, under the CPU tolerance of 1e-3. The largest
difference is on `image_colour`. No choice changed. No value was missing or
non-finite.

## Repeatability

Two processes ran with `--systemone-schema vllm-sr/4.0`, which the panel's
`images` and `videos` fields need. Requests went one at a time. The second
process was compared with the first process's saved panel:

```bash
python3 tools/decision3_parity.py --runtime-url http://127.0.0.1:8100 \
  --reference-file first.json --output second.json
```

All 19 requests returned HTTP 200: 11 text, 5 image and 3 video requests,
68 questions. All 19 were identical across the restart, including answers
and usage. The largest numeric difference was 0.

## Against the package server

The package's own `d3_server.py` ran on the same host and PyTorch, with
Transformers 5.17.0, torchvision 0.29.2+cpu and Accelerate 1.16.0, using
`--device cpu --no-warmup`. FLA and `causal_conv1d` were not installed, so
Transformers fell back to its PyTorch reference for the gated delta rule and
the convolution. That server was compared with the runtime at
`--dtype bfloat16`, because the package runs a BF16 backbone. All 19
requests returned 200 on both sides. None was identical:

- `confidence` fields differ by up to 0.49.
- Excluding `confidence`, most requests are within 0.0063.
- `marker-text`'s Score probabilities differ by up to 0.31.
- `image-and-video` chooses `right` on the package and `still` on the
  runtime.

The readiness check does not compare these, and this record does not
explain the differences. It claims only the golden check and the restart
above.

## Not measured

- An image built from `src/model-runtime/Dockerfile` (`vllm-sr serve
  --engine --platform cpu`): this host could not run a container.
- Other CPU hosts: Arm64, AMD, and AVX2-only.
- Throughput or latency figures, since the host was shared.
