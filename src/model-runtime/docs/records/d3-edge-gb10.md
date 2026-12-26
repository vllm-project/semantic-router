# D3-edge on one NVIDIA DGX Spark (GB10)

On 2026-12-25, one NVIDIA GB10 (`dgx_spark_gb10`, `sm_121`) answered all
five questions in the Decision 3.0 text and image requests for
`vllm-sr/d3-edge`. Both passes matched the [NVIDIA L4 reference](d3-edge-cuda-validation.md)
under the runtime's GPU tolerance of 0.02. Repeated requests gave identical
answer objects.

## Environment

- Linux aarch64, driver 580.178.04, one GB10, CUDA device 0.
- Model revision `18d61df78684675463af9ae732872478845c5a79`,
  model SHA-256 `6e00d04abbdbdf6d35c9e12065769d9edaacc3bfe9404583891797718d239dc8`.
- CUDA image `ghcr.io/vllm-project/semantic-router/vllm-sr-cuda:1f9089f70a3a738f8bb8c9c9a16b8de3ec648317`,
  Linux arm64 manifest `sha256:03ff8387042c3aa32a0e6d1373c9948723e1a5a6d1eb22882fe56074c4707f5f`.
- Python 3.12.16, vllm-srun 0.2.0, PyTorch 2.10.0+cu128 (CUDA 12.8),
  Triton 3.6.0, fla-core 0.5.2. PyTorch warned that its listed capability
  range ends at 12.0. The worker reported CUDA, BF16 with FP32 readout.

## Native worker

With the image's Python runtime extracted on the host and all 11 package
files cached, run from `src/model-runtime` in separate processes:

```sh
python tools/golden_answers.py vllm-sr/d3-edge --device cuda:0 --offline --cache-dir "$CACHE"
python -m vllm_srun serve vllm-sr/d3-edge --device cuda:0 --offline --cache-dir "$CACHE" --host 127.0.0.1 --port 8100
```

The first command reported 5 checked and 5 matched against `cuda:sm_89`
under `previous`. Once `GET /v1/models` reported the worker ready, send
each request from `Decision3Family.golden` twice to `POST /v1/decisions`
with model ID `d3-edge`. Compare each returned answer with its matching
`cuda:sm_89` entry using `compare_answers` and `GPU_TOLERANCE`.

| Question | Matches | Maximum absolute probability or Noul difference |
| --- | ---: | ---: |
| domain | 2/2 | 0.000742 |
| reasoning | 2/2 | 0.000363 |
| difficulty | 2/2 | 0.001574 |
| image_colour | 2/2 | 0.001785 |
| image_photo | 2/2 | 0.001605 |

All ten answers equaled the corresponding offline GB10 answers. The four
requests completed with no missing questions, errors, nonfinite values or
out-of-memory failures. The worker's automatic golden status was
`unverified` because this revision has only a hardware-specific L4 CUDA
reference. The comparison above used that reference explicitly.

## Docker and Engine mode

Docker 29.6.2 with `--gpus all` and networking disabled produced the same
offline golden JSON as the host run. Mount `golden_answers.py` as a file
so the media worker can reopen it when Python spawns a process.

The stock CLI (0.6.0.dev20261224065048) requested `--runtime nvidia`,
which this daemon rejected because it has no runtime registered under
that name. For this run a local copy of the CLI omitted that argument
in `append_nvidia_gpu_passthrough` and kept `--gpus all`. The CUDA image
and model package were unchanged.

With the image loaded locally, the model cache mounted at
`/app/models/model-runtime` and a standalone listener granting
`apis.systemone.models: [vllm-sr/d3-edge]`, start the managed Router:

```sh
vllm-sr serve vllm-sr/d3-edge -e --config engine-gb10.yaml \
  --platform cuda --device-ids 0 --image-pull-policy never --verbose
```

The Router reported ready after 46 seconds. `GET /v1/systemone/models`
listed `vllm-sr/d3-edge` with API version 5.0. Send the same two requests
twice to `POST /v1/systemone` with that full model name. Version 5 rejects
the worker's `images` field with HTTP 400. Use the following representation
for the image request, keeping the image and text in separate state
segments and preserving the original questions:

```python
from vllm_srun.families.decision3 import family

body = {
    "model": "vllm-sr/d3-edge",
    "state": ["<p>", "Describe the attached image."],
    "assets": {
        "<p>": {"type": "image", "data_base64": family.GOLDEN_IMAGE.split(",", 1)[1]}
    },
    "questions": family.GOLDEN_IMAGE_QUESTIONS,
}
```

All four v5 requests returned HTTP 200. The ten answer objects matched
the native worker exactly and passed the same L4 comparison (5/5 per
pass). This run covers text and one PNG on a single GB10.
