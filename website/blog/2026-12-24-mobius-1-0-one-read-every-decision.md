---
slug: mobius-1-0-one-read-every-decision
title: "MOBIUS 1.0: one read, every decision"
description: "Open foundation decision models. Ask anything about a text, an image, a video or a PDF: MOBIUS reads it once and answers every question together, each answer with its probability, without generating a word."
authors: [Xunzhuo]
tags: [mobius, decision-models, multimodal, extraction, vision, semantic-router]
image: /img/blog/mobius-1/social.jpg
featured: true
layout: launch
hide_table_of_contents: true
dek: "Open foundation decision models: one read of a text, an image, a video or a PDF, and every question answered together."
launch_actions:
  - label: Try it in the Space
    href: https://huggingface.co/spaces/vllm-sr/mobius-1
    primary: true
  - label: Free API
    href: https://app.vllm-sr.ai
  - label: Model card
    href: https://huggingface.co/vllm-sr/mobius-1
---

import { ArticleFigure, ArticleMetrics } from '@site/src/components/ArticleMedia';

<ArticleFigure
  src="/img/blog/mobius-1/hero.jpg"
  width={2400} height={1350}
  alt="MOBIUS-1: One read. Every decision."
/>

**One read. Every decision.**

Ask anything about a text, an image, a video or a PDF. MOBIUS reads it once and answers all your questions together, every answer with its probability, without generating a word. Pick an option, say yes or no, give a score, pull out a field, mark every name, check an answer against its source, find the thing you describe in a picture, follow it through a video. It's all in one call, from one read.

It's built for systems that decide: routers, agents, guardrails and pipelines that need many answers about the same input, fast, and in a shape code can use. MOBIUS 1.0 is open under Apache-2.0, in BF16, FP8 and INT4.

[**Try it in the Space →**](https://huggingface.co/spaces/vllm-sr/mobius-1) · [**Free API →**](https://app.vllm-sr.ai) · [**How to serve with vLLM-SR →**](https://recipes.vllm-sr.ai/e/mobius-1/) · [**The collection →**](https://huggingface.co/collections/vllm-sr/mobius-10-6b29e646abb22c91a84a0556)

<!-- truncate -->

## Highlights

<ArticleMetrics items={[
  { label: 'Eight questions, one read', value: '333 ms', before: '299 ms', baseline: 'one question', measure: 'median, 2,000-token text · BF16, one AMD Instinct MI325X', source: 'https://huggingface.co/vllm-sr/mobius-1' },
  { label: '128 questions, one read', value: '1.5 s', before: '299 ms', baseline: 'one question', measure: 'median, 2,000-token text · BF16, one AMD Instinct MI325X', source: 'https://huggingface.co/vllm-sr/mobius-1' },
]} />

- **One read, every decision.** Ask 1 to 128 questions about one input. Eight cost barely more than one, because the input is read only once.
- **Nine question types.** Choice, yes/no, score, extract, span, verify, relation, box and track.
- **Any input.** Text or JSON, images, video and PDFs, with each PDF page read as an image together with its text layer.
- **Calibrated.** An expected calibration error of 0.03, so a 0.9 means about nine times in ten.
- **Extensible.** Six extensions plug into a frozen core, and the core's own answers stay exactly the same.
- **Plain words.** Describe the options, labels or fields in your own words, with no fine-tuning, no prompt templates and no output parsing.

<ArticleFigure
  src="/img/blog/mobius-1/one-read-light.jpg"
  width={1920} height={1008}
  alt="One read: text, images, video and PDF, each read once; every answer comes out with its probability."
>
  Text, images, video and PDF: each is read once, and every answer comes out with its probability.
</ArticleFigure>

## What it can do

<div style={{display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '1.25rem', margin: '1.5rem 0'}}>
  <figure style={{margin: 0}}>
    <img src="/img/blog/mobius-1/card-decisions-light.jpg" width="1920" height="1200" loading="lazy" alt="Decisions: choice, yes/no and score questions answered together, each with its probability." />
    <figcaption>**Decide.** Choices, yes/no and scores, all answered together.</figcaption>
  </figure>
  <figure style={{margin: 0}}>
    <img src="/img/blog/mobius-1/card-extract-light.jpg" width="1920" height="1200" loading="lazy" alt="Extract: a field's value, normalized, with where it was found." />
    <figcaption>**Extract.** A field's value, normalized, with where it was found.</figcaption>
  </figure>
  <figure style={{margin: 0}}>
    <img src="/img/blog/mobius-1/card-span-light.jpg" width="1920" height="1200" loading="lazy" alt="Span: every mention of the labels you name, marked in the text." />
    <figcaption>**Span.** Every mention of the labels you name.</figcaption>
  </figure>
  <figure style={{margin: 0}}>
    <img src="/img/blog/mobius-1/card-verify-light.jpg" width="1920" height="1200" loading="lazy" alt="Verify: an answer checked against its source, with the unsupported words marked." />
    <figcaption>**Verify.** An answer checked against its source.</figcaption>
  </figure>
  <figure style={{margin: 0}}>
    <img src="/img/blog/mobius-1/card-relation-light.jpg" width="1920" height="1200" loading="lazy" alt="Relation: the relation between two entities, one of 96 types." />
    <figcaption>**Relation.** How two entities relate, one of 96 types.</figcaption>
  </figure>
  <figure style={{margin: 0}}>
    <img src="/img/blog/mobius-1/card-box-track-light.jpg" width="1920" height="1200" loading="lazy" alt="Box and track: the thing you describe, boxed in an image and followed through a video." />
    <figcaption>**Box and track.** The thing you describe, in a picture or through a video.</figcaption>
  </figure>
</div>

## How it works

<ArticleFigure
  src="/img/blog/mobius-1/architecture-light.jpg"
  width={2176} height={1340}
  alt="The MOBIUS architecture: a request (text, image, video, PDF and questions) goes through the tokenizer and vision encoder into the frozen decision core. The core reads the input once, in both directions, and reads each question at its readout position through one readout matrix into a typed answer. Extensions branch off the frozen core with their own adapters and heads"
  diagram
/>

MOBIUS reads the whole input once, attending in both directions over it, and reads each core decision at its own readout position through one readout matrix.

<ArticleFigure
  src="/img/blog/mobius-1/architecture-one-read-light.jpg"
  width={1920} height={1200}
  alt="One read, many questions: input tokens read each other in both directions; each question block reads the whole input and itself, never another block; a block's last token is its readout position"
  diagram
/>

Each question block reads the whole input and itself, never another block. So one read answers every core question, and a core question adds a few tokens, not another pass.

<ArticleFigure
  src="/img/blog/mobius-1/architecture-extensions-light.jpg"
  width={1920} height={1120}
  alt="Extensions on a frozen core: every row gets the frozen W x, and the extension's own question rows add B A x. Span and extract, which each replay the whole input in a pass of their own, add B A x on the input rows too; the other four leave the input rows frozen"
  diagram
/>

The extensions are branches on the frozen core, each with its own adapter and heads. An adapter acts on its extension's question rows, and span's and extract's on the input's rows too. Their questions are read in a second pass, after the core's, so the core's answers stay exactly the same.

<ArticleFigure
  src="/img/blog/mobius-1/architecture-heads-light.jpg"
  width={1920} height={1120}
  alt="Pointer and box heads, schematic: the pointer head scores each input feature against the adapted question to find values and spans, the frozen features for verify and their own adapted features for span and extract; the box head reads each of four edges over 128 ordinal bins"
  diagram
/>

Extract, span and verify point into the input: a pointer head scores the input features against the adapted question. A box is four edge markers, each read as 128 ordinal bins, and a track is a box per moment of the video.

## See it in action

A taste of what one read can answer. Try your own in the [Space](https://huggingface.co/spaces/vllm-sr/mobius-1) or with the [free API](https://app.vllm-sr.ai).

<ArticleFigure
  src="/img/blog/mobius-1/action-decide.jpg"
  width={1920} height={1080}
  alt="Three climbers below a steep snow face, with three questions about it: is the line safe to ski (yes, 0.97), which way down (the north couloir, 0.91), and the avalanche risk (2 of 5). The skier on the face is boxed."
>
  **Decide.** A yes/no, a choice and a score about one scene, from one read.
</ArticleFigure>

<div style={{display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '1.25rem', margin: '1.5rem 0'}}>
  <figure style={{margin: 0}}>
    <img src="/img/blog/mobius-1/action-extract.jpg" width="1920" height="1080" loading="lazy" alt="An invoice on a desk: the total due, 42.50, and the due date, 2026-12-31, read from 31 Dec 2026, with the total boxed on the page." />
    <figcaption>**Extract.** A value, normalized, with where it was found.</figcaption>
  </figure>
  <figure style={{margin: 0}}>
    <img src="/img/blog/mobius-1/action-span.jpg" width="1920" height="1080" loading="lazy" alt="An order over a container port at night, with the product, the place, the date and the order number each marked in the text." />
    <figcaption>**Span.** Every product, place, date and order number, marked.</figcaption>
  </figure>
  <figure style={{margin: 0}}>
    <img src="/img/blog/mobius-1/action-verify.jpg" width="1920" height="1080" loading="lazy" alt="An answer about Apollo 11 checked against its source: not supported, with the words “all three” marked as the unsupported part." />
    <figcaption>**Verify.** An answer checked against its source.</figcaption>
  </figure>
  <figure style={{margin: 0}}>
    <img src="/img/blog/mobius-1/action-relation.jpg" width="1920" height="1080" loading="lazy" alt="How Aurora X2 relates to Northwind Audio: manufacturer, one of 96 relation types, or none when nothing links them." />
    <figcaption>**Relation.** How two names relate, one of 96 types.</figcaption>
  </figure>
  <figure style={{margin: 0}}>
    <img src="/img/blog/mobius-1/action-box.jpg" width="1920" height="1080" loading="lazy" alt="A rocket engine on a test stand: the engine bell and the shock diamonds in its exhaust, each boxed with its own confidence." />
    <figcaption>**Box.** The things you describe, each boxed with its confidence.</figcaption>
  </figure>
  <figure style={{margin: 0}}>
    <img src="/img/blog/mobius-1/action-track.jpg" width="1920" height="1080" loading="lazy" alt="A car on a winding mountain road at dusk, followed through a video with a box at every moment." />
    <figcaption>**Track.** The thing you describe, followed through a video.</figcaption>
  </figure>
</div>

## Where it fits

<ArticleFigure
  src="/img/blog/mobius-1/scenarios-light.jpg"
  width={1920} height={572}
  alt="Where MOBIUS fits: model routing, agents and tool use, computer use, guardrails, evaluation and reward signals, grounding for RAG, document intelligence, knowledge graphs, privacy and compliance, vision and video, search and ranking, data curation."
/>

MOBIUS fits wherever a system has to decide quickly. It can route a request to the right model, check an agent's next step, guard a conversation, score an answer, ground a RAG reply, file a document, or mark personal data before it leaves. On [app.vllm-sr.ai](https://app.vllm-sr.ai), our voice agent Möbi already routes every turn with one MOBIUS read.

## Get started

Get a free key at [app.vllm-sr.ai](https://app.vllm-sr.ai) and ask your first questions:

```bash
curl https://app.vllm-sr.ai/v1/systemone \
  -H "Authorization: Bearer $VLLM_SR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "vllm-sr/mobius-1",
       "state": "I was charged twice for order A-58213 and need the duplicate refunded today.",
       "questions": {
         "team":  {"type": "choice", "instructions": "Which team should handle this ticket?",
                   "criteria": {"billing": "Payments and refunds", "tech": "Bugs and outages"}},
         "order": {"type": "extract", "instructions": "The order number"}}}'
```

- **How to serve with vLLM-SR:** [recipes.vllm-sr.ai/e/mobius-1](https://recipes.vllm-sr.ai/e/mobius-1/).
- **The models:** [vllm-sr/mobius-1](https://huggingface.co/vllm-sr/mobius-1) (BF16), [vllm-sr/mobius-1-FP8](https://huggingface.co/vllm-sr/mobius-1-FP8) and [vllm-sr/mobius-1-INT4](https://huggingface.co/vllm-sr/mobius-1-INT4), all in the [MOBIUS 1.0 collection](https://huggingface.co/collections/vllm-sr/mobius-10-6b29e646abb22c91a84a0556).
- **Try every question type** in the [Space](https://huggingface.co/spaces/vllm-sr/mobius-1), with no key needed.
- **Results and details** are on the [model card](https://huggingface.co/vllm-sr/mobius-1#results).
