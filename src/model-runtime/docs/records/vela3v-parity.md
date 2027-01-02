# vela3-fast-vision decisions against a stock-Transformers reference

The `vela3` family answers vela3-fast-vision's Choice and Noul questions with
the native engine: the UltraBERT text stack, the `ultravbert_vision` tower
(the SigLIP trunk and the pixel-shuffle connector) and the package's decision
head (`families/vela3/vision_model.py`). This record compares its answers on
real weights with a reference built from Transformers' own classes, question
by question, on a CPU in FP32.

- **Date:** 2026-12-02.
- **Package:** `vllm-sr/vela3-fast-vision` at `1e13154c`, every file the
  decision task reads matching the registry pin. The runtime side verified the
  snapshot as that pinned revision.
- **Machine:** Apple M3 Pro (arm64), macOS 26.6.2, CPU, FP32, 8 threads on
  both sides.
- **Versions:** PyTorch 2.14.1, Transformers 5.20.2 (the release's tested
  version), torchvision 0.29.2, Pillow 13.0.0, tokenizers 0.23.2, NumPy 2.5.4,
  Python 3.13.12. There was no Lanczos-to-bicubic fallback.
- **Tool:** `tools/vela3v_parity.py --package DIR --threads 8 --output
  vela3v-parity.json`, about 90 seconds. Its output is
  [`vela3v-parity.json`](vela3v-parity.json).

## Reference

The reference never imports or runs the package's Python, as the
[preprocessing record](vela3v-preprocessing.md) does not:

- **Inputs:** Transformers' `Idefics3ImageProcessor`, `Idefics3Processor` and
  `GPT2Tokenizer`, set up as `uvb_core.Proc.get` sets them up at the decision
  edge. Sequences are built as `uvb_core.decision_example` builds them
  (`tools/vela3v_decision_cases.py`).
- **Forward:** `SiglipVisionModel`, `ModernVBertConnector` followed by
  `UltrabertRMSNorm` (the package's `connector_norm`), and `UltrabertModel` over
  the merged embeddings. They run through `ModernVBertModel`'s own
  `get_image_features` and `inputs_merger`, as the package's
  `modeling_ultravbert.py` composes them. All of them are loaded strictly from
  `backbone_h2.safetensors`, SDPA attention. The SigLIP pooling head runs and
  its output is dropped, as in the release.
- **Readout:** `uvb_core`'s head (`Linear`, `GELU`, `LayerNorm`, `Linear`)
  over each option's mean final hidden state, then `vela3v_encoder.decision`'s
  float32 softmax. Each question runs alone, unpadded, as the release runs it.

The runtime side loads the package through `Vela3Family` on the native engine
and answers each request through `plan_surface`, the model's exact split (one
question per forward) and `finish_surface`.

## Criterion

On a CPU in FP32, identical choices and Nouls and max |Δp| = 0, the bar
[vela3_pico](vela31-pico-parity.md) set. The tool also requires identical input
IDs and option spans, logits, usage and staged results, and the same parameter
count on all three sides; otherwise it exits with status 1.

## Cases

15 requests with 76 frames, and 21 questions:

- no image, with short, 600-token and blank states;
- one image each: square (2 × 2 tiles), wide (1 × 2), tall (2 × 1),
  landscape, portrait, tiny (7 × 5, upscaled), and markers typed in the state;
- two images: extreme aspect ratios (1,200 × 40 and 30 × 1,000), RGBA and
  palette PNGs with a blank state, and two plain images under an 8,000-token
  state;
- three images in one request;
- several questions per request, in order: up to four, with a JSON state and
  JSON instructions;
- Noul, described Choice and undescribed Choice. The package's list criteria
  (`["red", ...]`) are sent to the runtime as null-described criteria, which
  render the same;
- long rows of 2,737 and 8,581 tokens.

## Results

| Check | Questions | Identical |
| --- | ---: | ---: |
| Input IDs and option spans | 21 | 21 / 21 |
| Logits (max \|Δ\| 0) | 21 | 21 / 21 |
| Choice or Noul, probabilities (max \|Δp\| 0) | 21 | 21 / 21 |
| `usage.input_tokens` | 15 requests | 15 / 15 |

Three requests (5 questions, the 361- to 8,581-token rows with 5, 11 and 8
frames) were also compared stage by stage:

| Stage | Identical |
| --- | ---: |
| FP32 frames | 5 / 5 |
| Tower features | 5 / 5 |
| Final hidden states (the engine's padded layout) | 5 / 5 |
| Final hidden states, native stack under the reference's masks | 5 / 5 |

The reference, the runtime (the engine's count plus the head) and the pin
all count **254,681,857** parameters. That includes the SigLIP pooling head's
7,087,104: the runtime loads it, as the release does, and never runs it
(`tests/test_vela3v_family.py` checks this with a hook).

The CPU golden answers in `registry/golden_answers_vela3.json` were recorded
on the same machine. A second load of the pinned model matches all 4 of them.

## x86_64

On 2026-12-03 the tool ran again on a GitHub-hosted x86_64 runner, with the
same versions and 8 threads. Its output is
[`vela3v-parity-x86_64.json`](vela3v-parity-x86_64.json).

- **Machine:** Intel Xeon 6975P-C (PyTorch's AVX512 capability), 4 vCPUs,
  Linux, the CPU build of PyTorch 2.14.1 that CI installs, Python 3.13.18.
- **Result:** the same as on arm64. All 21 questions and 15 requests are
  identical, the 5 staged questions match at every stage, nothing fails, and
  all three sides count 254,681,857 parameters.
- **Golden answers:** `tools/golden_answers.py` loaded the pinned model as
  `vllm-srun serve` does. It answers all 4 golden requests with the recorded
  choices, and its probabilities are at most 1.1e-6 from the arm64 ones. The
  startup check, which compares against the `cpu` reference within 1e-3,
  passes on this machine.

## Findings

- **Today's padded CPU layout reproduces the reference's masks.** The
  reference runs full layers without a mask, and sliding layers without one
  below 128 tokens and with a dense boolean band `|i - j| <= 128` from 128 on.
  The engine passes an additive key mask on every layer and runs local layers
  in query chunks. Both give the same bits, up to the 8,581-token row with its
  8 query chunks. No new layout is needed, and the engine never builds the
  dense band, which is 1 GiB at 32,768 tokens.
- **The sliding window is `sliding_window` itself.** Under SDPA, Transformers'
  band reads `config.sliding_window` (128); the `+ 1` in `UltrabertAttention`
  reaches only flash attention. The family translates `layer_types`,
  `sliding_window` and `rope_parameters` into per-layer windows (128 or none)
  and rotary bases (10,000 on sliding layers, 2,560,000 on full ones), and
  verification refuses a config it couldn't translate.
- **One tower pass per request changes nothing.** Every question of a request
  sends the same frames in the same order, so the engine computes the features
  once and every question reads them.
- **Request spelling.** The package reads an empty option description as
  none. The runtime's System One validation refuses one
  (`question_malformed`), so the tool's cases spell it null.
- **More than three images fail the request.** The runtime answers a fourth
  image, counting the state's assets, with 400 `image_count` and `limit: 3`
  before decoding anything. The package answers each question with
  `invalid_question` instead. The runtime rejects images at request level for
  every other media reason too.

## Not covered

- **GPUs.** The runtime computes in FP32 there too, while the package
  autocasts to BF16 on CUDA. [cuda-vela3v-parity.md](cuda-vela3v-parity.md)
  records an H200 run.
- **Thread counts other than 8.** Both sides used the same count.
- **Rows at the 32,768-token limit.** The longest row run is 8,581 tokens.
- **The package's own runtime.** By the no-package-code rule, the reference is
  stock classes. The preprocessing record checked the inputs against the
  package's runtime.
