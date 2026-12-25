# Vela3-lite on one NVIDIA DGX Spark (GB10)

On 2026-12-25, `vllm-sr/vela3-lite` matched all four NVIDIA L4
(`cuda:sm_89`) reference answers on one GB10 (`dgx_spark_gb10`,
`sm_121`). The largest absolute difference was 0.003432, within the
runtime's GPU tolerance of 0.02. This run covers the built-in text
panel only.

## Environment

- Linux aarch64, NVIDIA driver 580.178.04, device `cuda:0`.
- Model revision `c789afd6fbeaceb3c734b95b9ca3ad9772a7f434`,
  model SHA-256 `c0f959071e733c0642ca966c170cce8d228dce8ad58b546ff0f9c72302a61600`.
- Base `vllm-sr/d3-lite` at `9c10703193afc7c7d28c88201c0364bfbbf58320`.
- Image `ghcr.io/vllm-project/semantic-router/vllm-sr-cuda:1f9089f70a3a738f8bb8c9c9a16b8de3ec648317`,
  Linux arm64 manifest `sha256:03ff8387042c3aa32a0e6d1373c9948723e1a5a6d1eb22882fe56074c4707f5f`.
- PyTorch 2.10.0+cu128, CUDA 12.8, runtime dtype setting `auto`.
  PyTorch warned that its listed capability range ends at 12.0.

## Golden answers

Run the repository's `src/model-runtime/tools/golden_answers.py` in the
CUDA image with a persistent model cache mounted at `/repo`. Run once
to populate the cache, then repeat with Docker networking disabled.

```sh
python /tmp/golden_answers.py vllm-sr/vela3-lite --device cuda:0 --cache-dir /repo
python /tmp/golden_answers.py vllm-sr/vela3-lite --device cuda:0 --cache-dir /repo --offline
```

Both runs produced identical JSON. Automatic readiness reported
`unverified` with no selected reference. The explicit comparison in
`previous["cuda:sm_89"]` checked four answers and matched all four.

## Engine mode

The local CLI copy omitted `--runtime nvidia` and retained `--gpus all`
for Docker (see [#10026](https://github.com/vllm-project/semantic-router/issues/10026)).
The standalone config pinned the model revision above to one replica
on `cuda:0` and allowed `vllm-sr/vela3-lite` in `apis.systemone.models`.

```sh
vllm-sr serve vllm-sr/vela3-lite -e --config engine-vela.yaml \
  --platform cuda --device-ids 0 --image-pull-policy never --verbose
```

The Router became ready after 44 seconds. `GET /v1/systemone/models`
listed the model with API version 5.0. Send the following JSON body twice
to `POST /v1/systemone`, keeping the original state and question wording.

```python
from vllm_srun.families.vela3_d3.family import GOLDEN_QUESTIONS, GOLDEN_STATE

body = {"model": "vllm-sr/vela3-lite", "state": GOLDEN_STATE, "questions": GOLDEN_QUESTIONS}
```

Both requests returned HTTP 200 with identical answers. Each response
contained all four questions, with finite values and no errors. Both
passed `compare_answers` against the same L4 reference using
`GPU_TOLERANCE`. All choice labels agreed.

| Question | Offline absolute difference vs L4 | Max Engine absolute difference vs L4 |
| --- | ---: | ---: |
| topic | 0.002940 | 0.002940 |
| attack | 0.003432 | 0.003432 |
| domain | 0.000143 | 0.000143 |
| contact | 0.000022 | 0.000715 |

Values are the largest absolute probability or Noul differences per
question, rounded to six decimals. Only the `contact` Noul differed
between offline and Engine runs (0.987768 and 0.987032 respectively).
