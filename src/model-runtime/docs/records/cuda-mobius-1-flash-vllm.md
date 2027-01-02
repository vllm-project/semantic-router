# MOBIUS-1 Flash with `vllm serve` on an NVIDIA GB10

In BF16, vLLM with the package's plugin (`vllm_srun/vllm_plugin`) gave the model
runtime's choice on all 854 benchmark questions. In FP8 it did on 81 of 82. INT4 did not
start, because vLLM's own INT4 kernel does not run on this GPU and driver.

- **Date:** 2026-12-29 and 2026-12-30.
- **Hardware:** one NVIDIA GB10 (sm_121, driver 580.173.02), the same for both
  engines.
- **vLLM:** 0.36.0, Python 3.12, PyTorch 2.14.0+cu130. Attention ran on
  `TRITON_ATTN`, vLLM's own choice. Served with `--max-model-len 16384
  --kv-cache-memory-bytes 4G --max-num-seqs 16`.
- **Runtime:** the `native` engine, in the same format as vLLM.
- **Packages:** `mobius-1-flash` at `4b60ab29d4ad`, `mobius-1-flash-FP8` at
  `1605cd405eba`, `mobius-1-flash-INT4` at `b361f50b757a`.
- **Questions:** 183 requests of the public Decision Index benchmarks, 854 questions.
  FP8 read the first 40 requests.

## Answers

A question's difference is the largest one over its options' probabilities.

| Format | Questions | Changed | median | 99th percentile | largest |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 854 | 0 | 0.0006 | 0.013 | 0.026 |
| FP8 | 82 | 1 | 0.0015 | 0.160 | 0.160 |

- FP8's changed answer is a GSM8K question with ten options. The runtime gives
  `option_7` 0.37 and `option_9` 0.16, vLLM 0.25 and 0.32. The
  [MI300X record](rocm-mobius-1-flash-vllm.md) has FP8 differences up to 0.35.
- `score` questions and requests of up to 4,096 questions were checked in BF16 with
  5,963 generic questions: one changed, a near tie. The request of 4,096,
  behind a state of 7,317 tokens, took 610 s with vLLM's prefix cache on, and `/health`
  answered within 0.11 s all the while. On one MI300X, without a prefix cache, vLLM
  answered 2.2 to 2.4 questions a second before the request was stopped.
- All but the request of 4,096 were read with an earlier build of the plugin. Later
  changes touch neither a prompt of these lengths nor how it is read.
- On one MI300X, the first 40 requests gave this runtime's choice on all 82 questions,
  in BF16 and in INT4.

## INT4

The server stops while it loads the package, with "the provided PTX was compiled
with an unsupported toolchain". A call of vLLM's `gptq_marlin_repack` without the
plugin or the package fails the same way, so INT4 was not checked here.
