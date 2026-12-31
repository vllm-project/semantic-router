# MOBIUS-1 Flash with `vllm serve` on AMD Instinct MI300X

The package's vLLM plugin (`vllm_srun/vllm_plugin`) serves
`vllm-sr/mobius-1-flash` on vLLM's own `/v1/systemone`, and its answers are the
model runtime's. In BF16, against the runtime in FP32, at most 1 of 481 labelled
questions and 4 of 484 harder ones changed in any pass. Each was a near tie: the
two options' probabilities were less than 0.01 apart. Every changed answer of
the table is in
[`rocm-mobius-1-flash-vllm.json`](rocm-mobius-1-flash-vllm.json).

- **Date:** 2026-12-29.
- **Hardware:** one AMD Instinct MI300X (gfx942, virtual function).
- **vLLM:** 0.36.0 from the `vllm/vllm-openai-rocm:v0.36.0` image, Python
  3.14.10, PyTorch 2.14.0+rocm10.1.0, AITER 0.1.31.post1. Attention ran on
  `TRITON_ATTN` and the gated delta layers on vLLM's Triton/FLA kernel, both
  vLLM's own choice.
- **Runtime:** Python 3.12.16, PyTorch 2.13.0+rocm10.0.0, FLA 0.5.2, in process.
  FP32 reads with `TRITON_F32_DEFAULT=ieee`.
- **Packages:** `mobius-1-flash` at `975affaee21d`, `mobius-1-flash-FP8` at
  `f5cdb6f45165`, `mobius-1-flash-INT4` at `b80dd0a0c411`.
- **Set 1:** 290 requests from the test split of
  `tasksource/tasksource-jev-typed-decisions`, 347 `choice` and 134 `noul`
  questions, 479 of them with a label.
- **Set 2:** 59 requests on the same texts, 484 questions: `score` questions,
  lists of up to 255 options, 64 questions in a request, states of 2,000 to
  9,000 words, control tokens in the text, and an object state.

## Answers

Against the runtime in FP32. A question's difference is the largest one over
its options' probabilities. vLLM answered with one client and then with 16.
Its answers move a little between passes: over 13 passes of set 1 in BF16, 0 or
1 changed, and over 6 of set 2, 2 to 4.

| Read | Set 1: changed | mean | largest | Set 2: changed | mean | largest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16, vLLM, 1 client | 1 | 0.0013 | 0.026 | 2 | 0.0021 | 0.010 |
| BF16, vLLM, 16 clients | 0 | 0.0013 | 0.026 | 3 | 0.0021 | 0.010 |
| BF16, runtime | 2 | 0.0015 | 0.024 | 9 | 0.0028 | 0.026 |
| FP8, vLLM, 1 client | 8 | 0.0110 | 0.327 | 37 | 0.0156 | 0.097 |
| FP8, vLLM, 16 clients | 5 | 0.0107 | 0.352 | 28 | 0.0161 | 0.129 |
| FP8, runtime | 7 | 0.0100 | 0.199 | 22 | 0.0154 | 0.100 |
| INT4, vLLM, 1 client | 8 | 0.0205 | 0.344 | 53 | 0.0329 | 0.143 |
| INT4, vLLM, 16 clients | 9 | 0.0204 | 0.331 | 53 | 0.0329 | 0.142 |
| INT4, runtime | 8 | 0.0203 | 0.345 | 48 | 0.0325 | 0.145 |

The FP8 and INT4 packages move as far from FP32 on vLLM as they do on the
runtime. Most of set 2's changes are in its requests of 64 questions, whose
`choice` options are topic numbers that no text favours, so the two best are
often nearly tied.

Labels of set 1 answered right, of 479: 407 by the runtime in FP32 and by vLLM
in BF16, 408 to 410 by the other reads.

`confidence` follows vLLM's rule for its other decision models: it is the
chosen option's probability. The runtime rescales it so that an even split is 0.

The runtime's own FP8 read ran without its self-check. Its reference answers
were recorded on PyTorch 2.12.0, and on 2.13.0 the check refused the package.

## Speed

Set 1 in BF16, the seconds for all 290 requests over HTTP, the third pass of
three. Each server ran alone on the GPU with its defaults.

| Clients | Runtime | vLLM |
| ---: | ---: | ---: |
| 1 | 9.6 | 16.1 |
| 16 | 6.1 | 8.5 |

vLLM turns prefix caching off for this model with its Triton gated delta
kernel, which is what an AMD GPU has, so every question reads the state again.
The runtime reads it once a request. It refuses the two requests with an empty
state, so it answered 288.

## Checks

- `Qwen/Qwen3.5-0.8B` loads and answers as before with the plugin installed.
- The runtime's own `vllm` engine gives the same bytes with and without it, on
  60 requests to Decision 2.0 Eos-0.8B.
- Not run: an NVIDIA GPU, images, videos and the extension types.

## Reproduce

```bash
pip install ./src/model-runtime  # beside vLLM 0.36 or later
vllm serve vllm-sr/mobius-1-flash
```
