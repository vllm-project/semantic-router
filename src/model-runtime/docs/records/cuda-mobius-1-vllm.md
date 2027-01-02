# MOBIUS-1 with `vllm serve` on an NVIDIA GB10

The package's vLLM plugin (`vllm_srun/vllm_plugin`) serves `vllm-sr/mobius-1` in
BF16 on vLLM's own `/v1/systemone` and `/v1/decisions`. Against the model
runtime in BF16 on the same GPU, 5 of 4,248 benchmark questions changed, each
with the runtime's two best options less than 0.05 apart. These five
are in [`cuda-mobius-1-vllm.json`](cuda-mobius-1-vllm.json).

- **Date:** vLLM on 2026-12-28 and 2026-12-29, the runtime on
  2026-12-24 (benchmarks), 2026-12-28 and 2026-12-29.
- **Hardware:** one NVIDIA GB10, the same for both engines.
- **vLLM:** 0.36.0, Python 3.12, PyTorch 2.14.0+cu130, Transformers 5.27.1.
  Attention ran on `TRITON_ATTN`, vLLM's own choice. Served with
  `--max-model-len 32768 --kv-cache-memory-bytes 8G --max-num-seqs 64`.
- **Runtime:** the `native` engine with
  [#9974](https://github.com/vllm-project/semantic-router/pull/9974). Without that
  fix its sliding window is off by one on CUDA, and only 55% of its choices are
  vLLM's.
- **Package:** `mobius-1` at `e17c4ecd996d`.
- **Questions:** 870 requests of the public Decision Index benchmarks, 4,248
  `choice` and `noul` questions. Four have a prompt over 8,192 tokens; the longest
  has 19,812.

## Answers

A question's difference is the largest one over its options' probabilities.

| Questions | Failed | Changed | median | 99th percentile | largest |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,248 | 0 | 5 (0.12%) | 0.0003 | 0.013 | 0.051 |

- Against the published answers, 8 of the 4,248 changed.
- 100 requests, 8 at a time, gave the choices of one at a time, and no probability
  moved by more than 0.000001.
- `score` questions and requests of up to 4,096 questions were checked with 8,316
  generic questions. None of the 4,096 in one request changed, nearly all answered no.
  Of the other 4,220, 33 changed (0.78%), and the largest difference was 0.068.
- Prompts of up to 65,500 tokens were answered with `--max-model-len 65536`. That
  shows that the length works, not how well the answers agree there.
- These runs used earlier builds, with a prompt encoder of their own. The plugin now
  uses the runtime's. The first 30 benchmark requests, run again with it, gave the same
  choices.
- On one MI300X, with the `vllm/vllm-openai-rocm:v0.36.0` image, 294 of the first 30
  requests' 295 choices were the runtime's on the GB10.

`confidence` follows vLLM's rule for its other decision models: it is the chosen
option's probability. The runtime rescales it so that an even split is 0.

## Speed

The 870 requests, one at a time, one run each. vLLM was asked over HTTP, the runtime in
its own process.

| | Runtime | vLLM |
| --- | ---: | ---: |
| Median | 648 ms | 513 ms |
| 90th percentile | 6,116 ms | 4,524 ms |
| All 870 | 29.4 min | 22.7 min |

The weights take 49.8 GiB. A request of 4,096 questions took 256 s.

## Not run

FP8 and INT4, which the plugin refuses for this model, images, videos, the
extension types, more than one GPU, and other GPUs. On some NVIDIA GPUs vLLM
chooses FlashAttention or FlashInfer for this model instead of Triton.

## Reproduce

```bash
pip install ./src/model-runtime  # beside vLLM 0.36.0
vllm serve vllm-sr/mobius-1 --max-model-len 32768
```
