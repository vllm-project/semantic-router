---
title: Vela 3.0
sidebar_label: Vela 3.0
description: The Router's own decision models, trained for the built-in questions with spans, and vela3-fast-vision for questions about images; vela3-fast is the default.
---

# Vela 3.0

Vela 3.0 is the Router's own family of decision models. Every size but
vela3-fast-vision answers the built-in routing questions on trained adapters
and returns spans for PII and hallucination checks. **vela3-fast** is the
default decision model and runs on a CPU; the larger sizes run a Decision 3.0
package with gated adapters on a GPU. **vela3-fast-vision** answers choice and
noul questions about a state and up to three images, on a CPU.

```yaml title="The default, which you can leave out"
global:
  model_catalog:
    system:
      decision_model: {deployment: primary}  # vllm-sr/vela3-fast on the CPU
```

## Sizes

<!-- BEGIN GENERATED MODEL TABLE -->

| Model | Parameters | Answers | Spans | Reads | Device memory |
| --- | --- | --- | --- | --- | --- |
| [vela3-fast-vision](model-runtime/supported-models/vela-3/vela3-fast-vision.md) | 0.255B | choice, noul | — | text, image | 6 GiB |
| [vela3-fast](model-runtime/supported-models/vela-3/vela3-fast.md) | 1.52B | choice, noul, span | router | text | 12 GiB |
| [vela3.1-fast](model-runtime/supported-models/vela-3/vela3-1-fast.md) | 1.93B | choice, noul, span | router | text | 15 GiB |
| [vela3-lite](model-runtime/supported-models/vela-3/vela3-lite.md) | 0.903B | choice, noul, score, span | router | text, image, video | 4 GiB |
| [vela3-mini](model-runtime/supported-models/vela-3/vela3-mini.md) | 4.79B | choice, noul, score, span | router | text, image, video | 16 GiB |
| [vela3-flash](model-runtime/supported-models/vela-3/vela3-flash.md) | 8.83B | choice, noul, score, span | router | text, image, video | 32 GiB |
| [vela3-turbo](model-runtime/supported-models/vela-3/vela3-turbo.md) | 27.6B | choice, noul, score, span | router | text, image, video | 72 GiB |
| [vela3.1-pico-150m](model-runtime/supported-models/vela-3/vela3-1-pico-150m.md) | 0.153B | choice, noul, span | router | text | 2 GiB |
| [vela3.1-pico-380m](model-runtime/supported-models/vela-3/vela3-1-pico-380m.md) | 0.381B | choice, noul, span | router | text | 3 GiB |

<!-- END GENERATED MODEL TABLE -->

Models are in the
[Vela 3.0 collection](https://huggingface.co/collections/vllm-sr/vela-30-6ad1c430eb1718eb4754edcd).

## vela3-fast

`vllm-sr/vela3-fast` is a 380M UltraBERT encoder, 0.4B with the adapter a
question runs on. Its ten adapters carry their own top layers and heads, so the
deployment loads 1.5B parameters.

- **Trained adapters** answer the Router's built-in questions; `choice` and
  `noul` questions of your own run on its decision backbone.
- **Spans** run on span adapters routed by label set and wording: personal
  data, unsupported claims, evidence, relations and entities, with the `pii`
  and `halu` presets.
- **It answers no `score` questions.** A `noul` question is read by its
  instructions alone, so one that describes `false` or `true` is invalid. A
  `set` question takes one of its trained router texts.
- **Precision and memory:** FP32 on every device, about 7 GB once loaded; give
  the Router 12 GiB.
- Its answers match the package's own runtime bit for bit on a CPU
  ([parity record](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/vela3-parity.md)).

[Choose a model](../../get-started/choose-a-model.md#built-in-signals) has its
measured accuracy on the built-in signals and its calibrated thresholds.

## vela3-fast-vision

`vllm-sr/vela3-fast-vision` reads images: a SigLIP vision encoder in front of
an UltraBERT text encoder (UltraVBERT), 0.25B parameters with its decision
head. It answers `choice` and `noul` questions of your own about a state and
the images in front of it.

- **At most three images a request.** The request's `images` and the images
  its state places (`assets`) count together; a fourth fails the request with
  400 `invalid_request`, reason `image_count` ("more than 3 images"). Every
  question reads them in front of the state. An image in a question's
  instructions or options fails that question with
  `question_images_unsupported`.
- **Images:** PNG, JPEG or WebP, each of at most 16 MiB and 16,000,000 pixels.
  Each is resized to a 1,024-pixel longest edge and read as 512-pixel tiles
  plus one 512-pixel view of the whole image. It reads no videos.
- **Nothing is truncated.** A question, with the images and the state it
  reads, takes at most 32,768 tokens; a longer one fails with reason
  `question_tokens`.
- **It answers no `score`, `span`, `box` or `track` questions**, has no
  adapters or presets, and has no calibrated thresholds.
- **Precision and memory:** FP32 on every device; give the Router 6 GiB.
- **It needs PyTorch 2.12 or newer**, for the Lanczos resize its image
  preprocessing uses. Each start checks its 1 GB backbone against the pinned
  hash.
- Its image preprocessing matches the package's bit for bit, and its answers
  match the package's own classes on a CPU
  ([preprocessing](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/vela3v-preprocessing.md)
  and [parity](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/vela3v-parity.md)
  records).

To ask it about the images in a routed request, give it a deployment and bind
a rule that reads them to it; the default decision model keeps the built-in
questions. Give the rule a `timeout_ms`: without one the Router waits 1 s, less
than the model takes to read an image on a CPU.

```yaml title="config.yaml"
recipes:
  - name: default
    signals:
      systemone:
        - name: chart_request
          deployment: vision
          timeout_ms: 30000
          question:
            type: noul
            instructions: Does the attached image show a chart or a table to read?
          input:
            image: true
global:
  model_catalog:
    deployments:
      vision:
        provider: model_runtime
        artifact: vllm-sr/vela3-fast-vision
        device: cpu
```

The rule reads every image of the conversation, and this deployment gets the
newest three: its card's `limits.max_images`. An older image is unread input, as
an image no decision model decodes is: a `coverage: full` rule resolves it as
`on_unscanned` says, and any other rule reads the newest three.

A rule with `input.video` or a `score` or `span` question fails to load on
this deployment (`input_modality_unsupported`, `question_type_unsupported`,
`span_required`).

## The larger sizes

`vllm-sr/vela3-lite`, `-mini`, `-flash` and `-turbo` run a pinned Decision 3.0
package (d3-lite, d3-mini, d3-flash and d3-turbo, at the revisions their
adapters were trained on) with gated LoRA adapters over it:

- The Router asks its built-in questions under the IDs these packages were
  trained on, so they run on trained adapters. Harm categories are asked as one
  `hazard:` noul per category, which only vela3-lite's hazard adapter answers.
- Every other `choice`, `noul` and `score` question answers as that d3 package
  does.
- They answer `span` questions, routed by label set and wording as
  vela3-fast's are. A span question reads a target of up to 32,768 tokens in
  windows; a longer target fails that question with `scan_budget_exceeded`.
- vela3-turbo answers each request on d3-turbo's state-once path first, then
  the router questions again with their adapter on.
- Requests with images run with every adapter off and refuse span questions.
- vela3-mini and vela3-flash run open span labels without a description by
  name, where their packages write a definition with the base first
  ([parity record](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/vela3-d3-parity.md)).

:::note
Only vela3-fast and the Vela 2.0 sizes have calibrated thresholds. The larger
Vela 3.0 sizes use 0.5 for a built-in question without a `predicate`, with an
`uncalibrated_preset` warning.
:::
