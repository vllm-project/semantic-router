---
title: Engine arguments
sidebar_position: 5
description: Tune batching, precision, shared context and a Decision model's input limit with vLLM-style engine arguments.
---

# Engine arguments

The model runtime batches by default, like vLLM: rows of concurrent requests
share forward passes, so a busy deployment answers more requests per second.
Engine arguments tune that batching, the precision the model computes in,
shared context and a Decision model's input limit. Every argument you leave out
keeps the runtime's default.

```yaml title="config.yaml"
global:
  model_catalog:
    deployments:
      decision-edge:
        provider: model_runtime
        artifact: vllm-sr/d3-edge
        device: rocm:0
        max_num_seqs: 256
        batch_window_ms: 1.0
```

| Argument | Deployment field | Default | Meaning |
| --- | --- | --- | --- |
| `--max-num-seqs` | `max_num_seqs` | by device ([below](#batch-limits-by-device)) | Most rows one forward holds, across requests. `1` runs every row alone. |
| `--max-num-batched-tokens` | `max_num_batched_tokens` | by device, calibrated at startup | Tokens one forward may hold: the sum of its rows for a model that packs merged rows, else its rows times its longest row. |
| `--batch-window-ms` | `batch_window_ms` | `2.0` | How long the scheduler waits after the first request to collect more. |
| `--dtype` | `dtype` | `auto` | Precision the model computes in: `auto`, `float32`, `bfloat16` or `float16`. |
| `--enable-shared-context`, `--no-enable-shared-context` | `enable_shared_context` | the model family's | Compute the shared state of a multi-question decision request once. |
| `--max-model-len` | `max_model_len` | the package's limit | Most input tokens one question of a Decision model may have; lowers the package's limit ([below](#input-limit)). |
| `--layer-yield-tokens` | not yet | `0` (off) | Lets a long forward pause between its layers so waiting short requests run first ([below](#layer-yields)). |
| `--batch-invariant`, `--no-batch-invariant` | `batch_invariant` | off | Answer every row the same alone or in any batch: the kernels' invariant variants where the device has them, else each row alone. Needs `--dtype auto` and no shared context. |

## Batching

Every row of every queued request is planned together: a decision request takes
one row per question (a request with 10 questions takes 10 rows), a classify,
embeddings or rerank request one per input or window. A forward holds at most
`--max-num-seqs` rows and `--max-num-batched-tokens` tokens; a row longer than
the token budget runs alone. The runtime's models answer a row in one forward,
so a forward's rows are the unit of batching.

- **`--max-num-seqs`** counts rows, as vLLM's `--max-num-seqs` counts the
  sequences of one step. Lower it to keep forwards small; `1` runs every row in
  a forward of its own.
- **`--max-num-batched-tokens`** counts the tokens a forward computes. Rows are
  padded to the forward's longest row, so a padded forward counts its rows
  times its longest row, rounded up to a multiple of 8. A model that lays the
  rows of a merged forward back to back without padding (Decision 3.0 on GPUs
  with variable-length kernels) counts the sum of its rows, each rounded up to
  8, and fills the forward in arrival order. The Vela 1.0 task models also pack
  their rows but count padded tokens. Some families keep forwards shorter on
  their own: Decision 3.0 sizes a merged forward to about 0.3 s of device time
  at the measured cost per token, and Vela 2.0 0.3B and the Decision 1.0
  encoder sizes stay within 2,048 and 1,024 padded tokens on a CPU.
- **Lanes.** A model can sort its rows into lanes that never share a forward
  and keep their own cost per token: Decision 3.0 puts rows that read images or
  videos in one lane and text rows in another. A text row is then never padded
  to the width of an image row, an image forward's time never makes text
  forwards look slow, and the batches of both lanes that one planning round
  makes run in one turn, the cheaper first, each answered as soon as it ran.
- **`--batch-window-ms`** is how long the scheduler waits after the first
  request arrives before it plans the queue. vLLM has no such setting: a
  generation request runs one decode step after another, and every step is a
  point where new requests join the running batch. Here a request is one
  forward, so without a window the first request of a burst would run alone
  while the rest queue behind it. A lone request pays the window; `0` plans at
  once and still merges the requests that queue while a forward runs.

### Does batching change answers?

A model whose rows answer the same alone or in any batch, such as a Vela 1.0
task model or embedder on a CPU with oneDNN, merges the requests already queued
without waiting for the window, and keeps those forwards within 512 padded
tokens so a short request never waits behind a long one. Its answers never
change.

For every other model, the rows beside a row change its padding and GEMM
shapes, so an answer can move by rounding and a near-tie can flip. The records
measure this against the noise the model's own batches already have:

- Decision 2.0 on ROCm: merged rows changed as many decisions as asking the
  same questions alone instead of together does (for example 16 against 18 of
  2,000 for Kai-0.6B), and the Decision Index delta's 95% interval contains 0,
  though Eos-0.8B's estimate leans negative
  ([record](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/rocm-mi325x-batching.md)).
- Decision 3.0: 99.69% of d3-edge decisions agree with one request per forward,
  and gold accuracy moved from 75.17% to 75.18%; sending a request's questions
  one by one instead of together changes as many
  ([record](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/decision3-batching.md)).

On accelerators, Vela 3.0 lite, mini, flash and turbo batch span windows
across questions and requests. As load changes, different windows may run
together. Rounding near a threshold or a tie can change whether a span
appears, its boundaries or its label. For reproducible span results, use
`vllm-srun serve --batch-invariant` to run each window separately.

:::tip
Responses that ask for `meta` (`"options": {"return_meta": true}`) carry
`numerics`: `exact` for a model whose answers never depend on batching,
`approximate` otherwise. `GET /v1/models` reports each model's `engine_args`
and `numerics`.
:::

### Batch limits by device

A deployment that leaves `max_num_seqs` or `max_num_batched_tokens` unset gets
the limits of its device's memory class:

| Device memory | `max_num_batched_tokens` | `max_num_seqs` |
| --- | ---: | ---: |
| 160 GB and more (MI300X, MI325X, B200) | 32,768 | 256 |
| 64 to 160 GB | 16,384 | 128 |
| 32 to 64 GB | 8,192 | 64 |
| under 32 GB | 4,096 | 32 |
| CPU, or a device that reports no memory (MPS, a plugin's accelerator) | 65,536 | 8,192 |

On a GPU the runtime then calibrates the token budget once the model passed its
readiness check, in a few seconds:

- It times merged forwards from an eighth of the class's budget (at least 1,024
  tokens) up to all of it and keeps the largest budget whose cost per token is
  within 2% of the cheapest it timed (the efficiency knee). On a GPU that shares
  the host's memory it always starts at 1,024 tokens, because that memory says
  nothing about the GPU's speed.
- It never keeps more than one forward does in about 0.3 s, nor than what fits
  the device's free memory with 15% to spare. On an MI325X that is 32,768
  tokens for d3-edge, about 19,000 for d3-mini (its 0.3 s cap) and 3,328 for
  d3.
- The worker logs the values it chose and where they came from, and
  `GET /v1/models` reports them in `engine_args`. A value you set is never
  changed.

### Media decoding

`vllm-srun serve --media-workers N` decodes and resizes request images and
videos in `N` worker processes, off the threads that plan requests next to the
device worker. The default is one worker per 16 CPUs the process may use (its
container's CPU quota), at most 4, started when a model that reads media loads;
`0` decodes in the request threads. The decoded pixels are the same either way.

## Precision

`--dtype auto` runs a model in the precision it was published in, which is the
precision its readiness check was recorded at, except Decision 3.0 on a CPU:

| Models | `auto` on a GPU | `auto` on a CPU |
| --- | --- | --- |
| Decision 3.0 | BF16 | BF16 on an AMD CPU with AVX-512 BF16, FP32 on other CPUs |
| The Vela 3.0 sizes on Decision 3.0 (vela3-lite and up) | BF16 | FP32 |
| Decision 2.0; Decision 1.0 and Vela 2.0 on Qwen3.5 | BF16 | FP32 |
| Vela 1.0 task models, embedders and rerankers, Vela 1.0 Omni, Vela 2.0 0.3B, Decision 1.0 Kai, Lex and Route | FP32 | FP32 |

Decision 3.0 was published in BF16, but on a CPU its BF16 answers depend on
the CPU's kernels: an Intel Xeon with AMX and an AMD EPYC with AVX-512 BF16
answer up to 0.003 apart, an AVX2 CPU up to 0.027, beyond the readiness check's
CPU tolerance of 0.001. Its FP32 answers agree on every CPU class to within a
few millionths, so a CPU computes it in FP32 and one reference checks it
everywhere. FP32 holds twice the bytes of BF16. On a CPU that computes BF16
natively (AVX-512 BF16 or AMX) a request takes 1.2 to 3.5 times as long, the
larger sizes the most; on one that emulates BF16 (AVX2) FP32 is three to six
times faster than BF16
([record](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/d3-cpu-fp32.md)).
`--dtype bfloat16` runs the published BF16 on a CPU instead; its readiness
check then compares the BF16 references recorded for that CPU class.

Where a CPU class computes BF16 natively and has its own BF16 reference for a
model, `--dtype auto` runs BF16 there and checks that reference: today an AMD
CPU with AVX-512 BF16, for the Decision 3.0 sizes. BF16 and FP32 answer the same
decisions there
([record](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/d3-cpu-bf16-native.md)).
A CPU without its own reference, such as an Intel Xeon with AMX until one is
recorded, keeps FP32. `--dtype float32` keeps FP32 on every CPU. With
`VLLM_SRUN_ZENTORCH` set on AMD EPYC Turin onwards, Decision 3.0's BF16 runs
zentorch's linear, 1.04 to 1.16 times faster than without it, and checks references recorded
with it
([record](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/cpu-zentorch-d3-bf16.md)). If a CPU's
BF16 answers fail its golden check there (they differ from its class's
reference, or two runs differ), `auto` loads the model again in FP32, and the
model card's `reason` says which. FP32 weights take about twice the memory of
the BF16 ones. Where they don't fit the free memory or `--memory-budget`, the
runtime keeps the BF16 weights and widens them as it computes: the same
answers, a little slower
([record](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/cpu-bf16-held-fp32.md)).

Another value holds every weight of the backbone in that dtype and computes in
it, with the reference kernels. A value that names the `auto` precision is the
same as `auto`.

:::note
The runtime still checks at startup that the model answers its recorded
requests the same way twice, but only references recorded at that dtype apply
(Decision 3.0's BF16 on a CPU), so otherwise the model's `golden.status` is
`unverified`. `float16` runs on GPUs only, and the ONNX Runtime engine runs
only `auto`.
:::

To hold a Decision 3.0 model in fewer bits, serve one of its
[quantized packages](../quantization/overview.md) instead: a quantized package
is its own model, with its own answers.

## Shared context

When a decision request asks many questions about one input, shared context
runs the input once and every question from it, as one packed tree: up to 3.4×
faster for 128 questions about one input on Vega-27B. A request shares only
when the tokens it saves outweigh the extra launches on its backbone, so a
request with one or two short questions runs as usual.

Like vLLM's `--enable-prefix-caching`, it is on by default where it is
accuracy-neutral and a switch elsewhere:

| Family | Default | Why |
| --- | --- | --- |
| Decision 2.0 | On | The trees answer exactly as the released runtime's own shared-context switch, whose accuracy on every panel stayed within its 95% interval of 0 ([record](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/rocm-mi325x-batching.md)) |
| Decision 1.0 and Vela 2.0 decoder sizes | Off | Their records show decisions and span sets changing, so `--enable-shared-context` is an explicit choice there |
| State-once Decision models | Always branched | See below |
| Encoders | None | They read a request whole and have no shared-context path |

A Decision 3.0 package whose `attention_mode` is `prefix_bidir`,
`prefix_causal` or `causal` lets no state token see a question. Every request
reads its state once, images and videos included, and branches each question
from it, whatever the setting; on, whole requests also share forwards. Branched
answers equal those of each question run alone up to rounding
([record](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/state-once.md)),
and `usage.input_tokens` counts the state once.

## Input limit

A Decision model reads a question's whole prompt, and its package declares how
long that prompt may be. A GPU with less memory than that length needs can run
out partway through a forward. `max_model_len` lowers the limit to what the
deployment's hardware holds:

```yaml title="config.yaml"
global:
  model_catalog:
    deployments:
      decision-lux:
        provider: model_runtime
        artifact: vllm-sr/Decision-2.0-Lux-9B
        device: rocm:0
        max_model_len: 32768
```

- **The card reports it.** `limits.max_input_tokens` is the lowered limit, and
  `engine_args.max_model_len` the setting (`null` when unset).
- **A longer question fails before any forward.** It fails with
  `max_length_exceeded`, a question error rather than HTTP 413; System One
  answers 400 `question_failed`. A prompt exactly at the limit is read.
- **Decision models only.** It applies to Decision 1.0, 2.0 and 3.0. Startup
  refuses a value above the package's own limit, and the model reports
  `failed` at once without a retry. Startup also refuses the argument for
  every other model, Vela 2.0 included. The Router refuses it on a deployment
  with an attached `endpoint` or `replicas`; pass `--max-model-len` to an
  attached runtime yourself.
- **The golden check reads the model's own questions.** A limit below them
  fails that check at startup, and the reason names `max_model_len`.
- **A prompt within the limit can still run out of memory.** That forward fails
  as out of memory, as it does without the argument.

## Layer yields

The scheduler already lets a short request overtake a long one between
forwards. A long Decision 3.0 state, though, is one forward: a request that
arrives just after it starts waits for all of it. `--layer-yield-tokens` lets
that forward pause between its layers:

```bash
vllm-srun serve vllm-sr/d3-ultra-NVFP4 --device cuda:0 --layer-yield-tokens 1024
```

It is a `vllm-srun serve` flag and a `--models` entry field. The Router's
deployments do not take it yet, so a Router-managed runtime runs without it.

- **Which forwards pause.** A batch of more tokens than the setting may pause
  after each of its layers. It then runs the waiting batches whose requests are
  expected to finish before it, and continues. Work queued after its expected
  finish waits for it.
- **The long requests pay for it.** On a GB10 serving d3-ultra-NVFP4 at 0.95
  requests a second, 90% one-question requests (266 tokens) and 10% 3.7K-token
  states, `--layer-yield-tokens 1024` took the short requests' p50 from 1,783
  to 440 ms and p90 from 4,007 to 2,769 ms, and the long requests' p50 from
  4,192 to 6,131 ms. Short p99 stayed near 5.1 s: those requests arrive behind
  a second long forward, which they may not overtake. Device time is unchanged.
- **Set it above the size of the requests that should go first.** A batch of
  more tokens than the setting never runs inside a pause. The setting counts
  tokens, not time, so the same value holds on every device: a one-question
  Decision 3.0 Ultra request is about 270 tokens.
- **Answers are unchanged.** Every layer still runs once on the same inputs; a
  paused forward answers bit for bit as one that never paused.
- **A forward that may pause runs without a CUDA graph**, since a replay
  cannot stop. Smaller batches keep their graphs. Where NVFP4 graphs take
  FlashInfer's product, which rounds otherwise than the eager one, a forward
  within the graphs' token limit keeps its graph and does not pause.
- **One level only.** The work a paused forward runs never pauses itself. A
  batch that runs out of device memory beside a paused forward answers
  `overloaded` (HTTP 429), and that forward runs to its end without pausing again.
- **Its own time.** The forward's `forward` phase (`Server-Timing`) and the
  costs per token the scheduler and Decision 3.0's batch budget learn exclude
  the work it ran while paused;
  that time counts as the request's `queue`. In a JSON answer's `meta`,
  `queue_ms` ends when the request reaches the scheduler and `compute_ms` runs
  from there to its answer, so it includes the work a paused forward ran.
  `vllm_srun_layer_yields` counts the pauses.
- **Decision 3.0's state-once forwards pause**, with or without images and
  readouts. Other models and forwards run as before.
- **CUDA only for now.** Any other device refuses a nonzero setting at
  startup until a run of its own passes.

## Faster kernels at the published precision

Where a model's records show that no decision changed, it runs faster kernels
by default, at its published precision:

- **NVIDIA GPUs from Ampere on, with Triton:** Decision 2.0 runs fused
  element-wise kernels, 11% to 48% faster with no decision changed in its
  [record](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/cuda-fused-approximate.md).
  Vela 2.0 keeps the reference kernels, because they change some of its span
  answers.
- **x86 CPUs with oneDNN:** Vela 2.0 0.3B and Decision 1.0 Kai, Lex and Route
  run merged forwards on pre-packed FP32 copies of their linear layers,
  1.5–1.7× faster with no decision changed. The copy sits next to the weights
  the readiness check runs: 1.32 GB for the three layer stacks of one Decision
  1.0 encoder.

## Set them

For a Router-managed model, set the fields on the deployment, as in the example
at the top of this page. `vllm-sr serve` sets them on its default deployment,
and `vllm-srun serve` takes them as flags for every model it serves (a
[models file](../reference/commands.md#models-file) entry can set its own):

```bash
vllm-sr serve vllm-sr/d3-edge -e --platform rocm --device-ids 0 --max-num-seqs 256
vllm-srun serve vllm-sr/Vela-2.0-0.3B --device cpu --batch-window-ms 0
```

A configuration that still names a removed setting is refused with the command
that rewrites it; see [Migrate](./migrate.md#engine-arguments).

## Reproduce published results

The runtime is built for throughput. Reproducing a model's published numbers is
the job of the model's own repository, which ships the reference code the
numbers were measured with. `--max-num-seqs 1` removes the effect of other
requests, but runs every row alone, which is not how the released runtimes
batched a request's questions. To keep answers consistent across batches,
use `--batch-invariant` with `--dtype auto` and shared context disabled.

## Performance without changing answers

These never trade correctness for speed:

- compatible work for the same model and routing stage can share a bundled
  call; one bundle may still require several forwards;
- independent workers can execute in parallel when hardware capacity allows;
  placing multiple workers on one GPU does not add compute capacity;
- cacheable repeated work can reuse recent results while they remain in the
  worker's bounded result cache (`--result-cache-entries`); replicas have
  independent worker caches;
- Decision 3.0 models decode and preprocess a repeated image or video once;
- long inputs are split into windows only when you ask for windowing.
