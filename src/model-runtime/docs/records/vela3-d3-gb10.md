# Vela3-lite, Vela3-mini and Vela3-flash on NVIDIA DGX Spark (GB10)

On 2026-12-25, each model matched all four NVIDIA L4 reference answers
on one GB10 (`dgx_spark_gb10`, `sm_121`) in two golden checks and two
System One requests. The largest absolute difference was 0.00873408
for Vela3-mini's `contact` answer in Engine mode. The GPU tolerance was
0.02. These runs cover the built-in text panel only.

| Model | Online | Offline | Engine pass 1 | Engine pass 2 |
| --- | ---: | ---: | ---: | ---: |
| `vllm-sr/vela3-lite` | 4/4 | 4/4 | 4/4 | 4/4 |
| `vllm-sr/vela3-mini` | 4/4 | 4/4 | 4/4 | 4/4 |
| `vllm-sr/vela3-flash` | 4/4 | 4/4 | 4/4 | 4/4 |

## Differences from the L4 reference

Each cell gives the largest absolute probability difference for a Choice
answer or the absolute Noul difference for `contact`, rounded to eight
decimals. The online and offline answers were identical for each model.
Both Engine passes also returned identical answers.

| Model | Mode | topic | attack | domain | contact |
| --- | --- | ---: | ---: | ---: | ---: |
| vela3-lite | Golden | 0.00293981 | 0.00343151 | 0.00014258 | 0.00002155 |
| vela3-lite | Engine | 0.00089221 | 0.00062457 | 0.00010767 | 0.00062862 |
| vela3-mini | Golden | 0.00002174 | 0.00042004 | 0.00007807 | 0.00080972 |
| vela3-mini | Engine | 0.00002174 | 0.00042004 | 0.00007807 | 0.00873408 |
| vela3-flash | Golden | 0.00022008 | 0.00247844 | 0.00004179 | 0.00008853 |
| vela3-flash | Engine | 0.00022008 | 0.00247844 | 0.00004179 | 0.00053052 |

All Choice labels agreed. Comparing the two modes directly, Lite differed
on all four questions. Mini and Flash differed only on `contact`. All six
HTTP requests returned 200 with complete, finite answers. The successful
runs had no inference errors or out-of-memory failures.

## Environment and packages

- Linux aarch64, driver 580.178.04, one replica on `cuda:0`.
- PyTorch 2.10.0+cu128, CUDA 12.8, dtype setting `auto`. PyTorch warned
  that its listed capability range ends at 12.0.
- Image `ghcr.io/vllm-project/semantic-router/vllm-sr-cuda:1f9089f70a3a738f8bb8c9c9a16b8de3ec648317`.
- Linux arm64 manifest `sha256:03ff8387042c3aa32a0e6d1373c9948723e1a5a6d1eb22882fe56074c4707f5f`.

### vela3-lite

- Revision `c789afd6fbeaceb3c734b95b9ca3ad9772a7f434`.
- Base `vllm-sr/d3-lite` at `9c10703193afc7c7d28c88201c0364bfbbf58320`.
- Model SHA-256 `c0f959071e733c0642ca966c170cce8d228dce8ad58b546ff0f9c72302a61600`.

### vela3-mini

- Revision `bbc0206efbbbee5d41955b429e98238b5ad32252`.
- Base `vllm-sr/d3-mini` at `566da0ea398e27184472add700499245ed09af35`.
- Model SHA-256 `dc5ddf7939e712b477a6075b61f84c4f23bcb932084c1ed8abe5b853f3411532`.

### vela3-flash

- Revision `af48828de3f9769795d8fc5c42d6cc337a1816b0`.
- Base `vllm-sr/d3-flash` at `8b35c853b90e777595ec36bacae820fe08ea077a`.
- Model SHA-256 `40fa0f040587d3df3159f30ea41755d7bf236551bed4371eb55b0db5bebfa7e2`.

## Reproduction

For each model, export `MODEL` to its full ID from the first table. Mount
`src/model-runtime/tools/golden_answers.py` at `/tmp/golden_answers.py` in
the CUDA image and a persistent model cache at `/repo`. Run the first
command with networking enabled and the second with Docker networking
disabled.

```sh
python /tmp/golden_answers.py "$MODEL" --device cuda:0 --cache-dir /repo
python /tmp/golden_answers.py "$MODEL" --device cuda:0 --cache-dir /repo --offline
```

After the initial Flash download stalled, the retry completed two adapter
files with HTTP range requests and verified their SHA-256 digests against
the registry. The Flash retry used `HF_HUB_DISABLE_XET=1`. The 40 files
pinned by the three Vela package entries matched the registry hashes.

Automatic readiness reported `unverified` with no selected reference.
For each run, inspect `previous["cuda:sm_89"]` in the golden output.
Compare Engine answers explicitly with the same model's
[L4 reference](../../vllm_srun/registry/golden_answers_vela3_d3.json)
using `compare_answers` and `GPU_TOLERANCE`. Require the complete set
of four question IDs and matching Choice labels.

For Engine mode, use a standalone config with one replica, the model
revision above and its ID allowed in `apis.systemone.models`. The local
CLI copy kept `--gpus all` and omitted `--runtime nvidia` because the
daemon lacked that named runtime (see [#10026](https://github.com/vllm-project/semantic-router/issues/10026)).

```sh
vllm-sr serve "$MODEL" -e --config engine.yaml --platform cuda \
  --device-ids 0 --image-pull-policy never --verbose
```

Once `GET /v1/systemone/models` lists the model with API version 5.0,
send the following body twice to `POST /v1/systemone` for that model.

```python
import os

from vllm_srun.families.vela3_d3.family import GOLDEN_QUESTIONS, GOLDEN_STATE

body = {
    "model": os.environ["MODEL"],
    "state": GOLDEN_STATE,
    "questions": GOLDEN_QUESTIONS,
}
```
