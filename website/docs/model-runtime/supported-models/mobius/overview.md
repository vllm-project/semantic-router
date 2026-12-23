---
title: MOBIUS
sidebar_label: MOBIUS
description: MOBIUS-1 (30B), one decision model for text, images, PDFs and video that reads a request once, with extension packages for verify, extract, relation, span, box and track.
---

# MOBIUS

MOBIUS-1 (30B) answers your own `choice`, `noul`, `score` and `set`
questions about text, images, PDFs and video. It reads a request's input once
and branches every question from that reading, so many questions about one
input cost little more than one, and its probabilities are calibrated. Six
extension packages ship in the same repository and answer `verify`,
`extract`, `relation`, `span`, `box` and `track` questions on the System One
API. The family runs on a GPU.

```bash title="Serve it on an AMD GPU"
vllm-sr serve vllm-sr/mobius-1 -e --platform rocm
```

## Packages

<!-- BEGIN GENERATED MODEL TABLE -->

| Model | Parameters | Answers | Spans | Reads | Device memory |
| --- | --- | --- | --- | --- | --- |
| [MOBIUS-1 (30B)](./mobius-1) | 28.4B | choice, noul, score, set | — | text, image, video | 72 GiB |
| [MOBIUS-1 (30B) in FP8](./mobius-1-fp8) | 28.4B | choice, noul, score, set | — | text, image, video | 48 GiB |

<!-- END GENERATED MODEL TABLE -->

- **mobius-1** holds BF16 weights and an FP32 readout.
- **mobius-1-FP8** holds FP8 projections and runs on a GPU with FP8 matrix
  units; its weights take about half the memory.

Both are built in: the runtime pins each revision and the SHA-256 of every
file it loads, including the vision pack and the extension packages, and
checks its answers against reference answers recorded for AMD Instinct MI300X
and MI325X (gfx942) at every load. The runtime agrees with the model's own
code as closely as that code agrees with itself across its kernel settings
and batch sizes
([parity record](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/rocm-mobius-1-parity.md)).

:::note Spans in routing rules
MOBIUS-1 answers `span` questions with labels on the System One API, but it has
no `router` or `broad` span head, so the Router's `pii` and `hallucination`
rules cannot use it. Bind them to a span-capable deployment, such as
vela3-fast; each model page shows the configuration.
:::

## Serving

Requests stay whole in the batcher: a forward packs whole requests up to
`--max-num-batched-tokens`, and no forward reads a state twice. 16,384-token
forwards answer about 3.4 requests a second on one MI300X at one request in
flight, and FP8 about 4.8
([throughput record](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/rocm-mobius-1-throughput.md)).

```bash title="FP8, 16,384-token forwards"
vllm-sr serve vllm-sr/mobius-1-FP8 -e --platform rocm --max-num-batched-tokens 16384 --max-num-seqs 64
```

## Requests: the `mobius/1.0` extension

MOBIUS-1 takes System One's standard request, with vLLM-SR's 5.0 extensions
(`roles`, `over`, `threshold`, `at`, `rate`, the `set`, `span` and `track`
types, video assets and the batch endpoint), and adds the `mobius/1.0`
extension. Every standard request is answered unchanged.

### Inputs

Images, PDF pages and video frames are read in front of the state, in the
order of their placeholders. In the state text an image's placeholder reads
`[image k]`, a video's reads its line
(`Video: images i to j are its frames in order, 2 per second, from 00:00.00.`)
and a PDF's reads its text layer.

- **Images** (PNG, JPEG, WebP, GIF, BMP) are turned upright by their EXIF
  orientation and capped at 1,638,400 pixels. `options.max_image_pixels`
  lowers the cap for a request, down to 3,136 pixels (one image token).
- **Videos** (MP4, WebM, MOV, MKV, MPEG-TS, up to 600 s) are read as frames at
  2 a second, at most 32, each capped at 200,704 pixels.
- **PDFs** are a new asset type:

  ```json
  {"type": "pdf", "data_base64": "...", "pages": [1, 3], "read": "both"}
  ```

  `pages` selects 1-based pages (default every page) and `read` is `both`
  (default), `images` or `text`. Each selected page is rendered and read like
  an image, and its text layer replaces the placeholder, one block a page
  headed `[Page p of n]`. There is no OCR: a scan is read as page images.

### Question types

| Type | Fields | Answer |
| --- | --- | --- |
| `extract` | `instructions` (the field to find), `value` (`text`, `number` or `date`), `locale`, `over` | `found` (P(the value is stated)), `value` (normalized), `text`, `start`, `end`, and `unit` or `ambiguous` where they apply |
| `verify` | `threshold` | `noul`: P(the `answer` part is supported by the `context` part); the unsupported spans under `spans` |
| `relation` | `head`, `tail`: a mention's text, or `{text, start, end, key}`; `over` | `relation` (one of the package's relation types, or `none`), `confidence`, `probabilities` |

A `span` or `extract` answer on a PDF's text names where it is: `asset`,
`page`, offsets into that page's text and the `box` its characters cover on
the rendered page. On an object state it names its `key`.

`preset`, `decision_adapter`, `overflow` and a `head` on any type but
`relation` fail their question. A type whose package the load does not hold
fails alone (`type_unsupported`, `box_unsupported` or `track_unsupported`),
and every other question is still answered.

### Limits

| Limit | Value |
| --- | --- |
| Questions per request | 1 to 128 |
| Options, labels | 1 to 255; score levels 1 to 10 |
| Positions: the state and its longest question | 65,536 tokens |
| Images in front of the state (images, PDF pages and video frames) | 64 |
| PDF pages per request | 50 |
| One asset | 32 MiB |

A request over a limit is refused with its reason; nothing is truncated. The
reasons `mobius/1.0` adds: `control_token`, `pdf_format`, `pdf_encrypted`,
`pdf_pages` and `pages_invalid` on a request, and `parts_required` and
`no_text` on a question.
