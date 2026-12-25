---
slug: mobius-1-0-one-read-every-decision
title: "MOBIUS 1.0: one read, every decision"
description: "Meet MOBIUS-1, an open 30B decision model. Six extensions add new skills without changing a single decision the frozen core makes."
authors: [Xunzhuo]
tags: [mobius, decision-models, multimodal, extraction, vision, semantic-router]
image: /img/blog/mobius-1/social.jpg
featured: true
layout: launch
hide_table_of_contents: true
dek: "Meet MOBIUS-1, an open 30B decision model built to extend."
launch_actions:
  - label: HF Space
    href: https://huggingface.co/spaces/vllm-sr/mobius-1
    primary: true
    icon: /img/blog/mobius-1/logos/huggingface.png
  - label: Model Card
    href: https://huggingface.co/vllm-sr/mobius-1
    icon: /img/blog/mobius-1/logos/huggingface.png
---

import { ArticleFigure } from '@site/src/components/ArticleMedia';
import { CodeTabs, Explorer, FeatureGrid, Gallery, LaunchHero, LaunchNumbers, LinkCards, QuestionMatrix, Stepper, TrainedOnAmd } from '@site/src/components/LaunchMedia';
import { FIRST_CALL, MATRIX_EXTENSIONS, QUESTION_MATRIX, TRAINING_LOOP } from '@site/src/data/mobiusLaunch';

<LaunchHero
  poster="/img/blog/mobius-1/hero.jpg"
  webm="/videos/mobius-1/hero-loop.webm"
  mp4="/videos/mobius-1/hero-loop.mp4"
  width={2400} height={1350}
  alt="MOBIUS-1: One read. Every decision."
/>

MOBIUS-1 is not just another open decision model.

- **Strong.** First of 62 on Decision Bench at 95.14%, ahead of Microsoft-Decision-1.1 and Gemini Decision 2.
- **Different.** Six extensions add new skills without changing a single answer from the frozen core.
- **Efficient.** One read scales to **4,096 questions**. A single AMD Instinct GPU delivers 1,024 answers in 2.7 seconds with FP8.

The [weights](https://huggingface.co/collections/vllm-sr/mobius-10) are open under **Apache-2.0** in BF16, FP8 and INT4. Try the [live demo](https://huggingface.co/spaces/vllm-sr/mobius-1) or the [free API](https://app.vllm-sr.ai).

<!-- truncate -->

<LaunchNumbers
  stats={[
    { value: '95.14%', label: 'First of 62 on Decision Bench', note: '1,019 of 1,071 on bench-v4', headline: true },
    { value: '4,096', label: 'Questions in one read' },
    { value: '542 ms', label: '128 questions, one read' },
    { value: '2.7 s', label: '1,024 questions, one read' },
    { value: '0.03', label: 'Expected calibration error' },
  ]}
  chartTitle="Median latency per request"
  bars={[
    { label: 'One question', value: 107, display: '107 ms' },
    { label: 'Eight questions', value: 132, display: '132 ms' },
    { label: '128 questions', value: 542, display: '542 ms' },
    { label: '1,024 questions', value: 2700, display: '2.7 s' },
  ]}
  ticks={[
    { value: 0, label: '0' },
    { value: 1000, label: '1 s' },
    { value: 2000, label: '2 s' },
    { value: 3000, label: '3 s' },
  ]}
  note="A 2,000-token text, FP8 on one AMD Instinct MI325X."
/>

## Highlights

<FeatureGrid items={[
  { icon: 'read', title: 'One read, every decision', text: 'One read scales to 4,096 questions a request. Each question adds a few tokens, not another pass over the input.' },
  { icon: 'types', title: 'Nine question types', text: 'Choice, yes/no, score, extract, span, verify, relation, box and track.' },
  { icon: 'inputs', title: 'Any input', text: 'Text or JSON, images, video and PDFs, with each PDF page read as an image together with its text layer.' },
  { icon: 'calibrated', title: 'Calibrated', text: 'An expected calibration error of 0.03, so a 0.9 means about nine times in ten.' },
  { icon: 'extensible', title: 'Extensible', text: "Six extensions plug into a frozen core, and the core's own answers stay exactly the same." },
  { icon: 'words', title: 'Plain words', text: 'Describe the options, labels or fields in your own words, with no fine-tuning, no prompt templates and no output parsing.' },
]} />

<ArticleFigure
  src="/img/blog/mobius-1/one-read-light.jpg"
  width={1920} height={1008}
  alt="One read: text, images, video and PDF, each read once; every answer comes out with its probability."
>
  Text, images, video and PDF: each is read once, and every answer comes out with its probability.
</ArticleFigure>

## Results

**First of 62 on Decision Bench.** MOBIUS-1 scores 95.14% (1,019 of 1,071) on bench-v4, measured with Decision Bench's own harness through our public API. The API serves the BF16 build, and three full runs gave identical answers.

<ArticleFigure
  src="/img/blog/mobius-1/decision-bench-rank-light.png"
  darkSrc="/img/blog/mobius-1/decision-bench-rank-dark.png"
  width={2176} height={1508}
  alt="A bar chart of the top 10 of 62 runs on Decision Bench bench-v4 by accuracy, on an axis starting at 94%: MOBIUS-1 (30B) first at 95.14%, then Microsoft-Decision-1.1 at 94.96%, Amos 1 large and REAX 1.5 at 94.86%."
>
  Decision Bench bench-v4, the board on 24 Dec 2026.
</ArticleFigure>

<ArticleFigure
  src="/img/blog/mobius-1/decision-bench-pareto-light.png"
  darkSrc="/img/blog/mobius-1/decision-bench-pareto-dark.png"
  width={2176} height={1520}
  alt="Accuracy against median latency for the runs above 92% on Decision Bench bench-v4, with the frontier: MOBIUS-1 at 95.14% and 208 ms sits in the top-left corner, ahead of Gemini Decision 2, Amos 1 large, REAX 1.5 and Microsoft-Decision-1.1."
>
  Accuracy against median latency, the board's runs above 92%.
</ArticleFigure>

## How it compares

MOBIUS is the only model here that answers **all six extension types** (extract, span, verify, relation, box and track) as types of their own, on top of the core's choice, yes/no and score. Its weights are open.

<QuestionMatrix
  rows={QUESTION_MATRIX}
  extensions={MATRIX_EXTENSIONS}
  note="Which question types each model answers as a type of its own, and whether its weights are open. From each vendor's own docs, 24 Dec 2026."
/>

## What it can do

Nine question types, each in one picture. Click a picture to open it larger.

<Gallery
  label="What it can do"
  items={[
    { src: '/img/blog/mobius-1/what-decide.jpg', width: 1920, height: 1080, title: 'Decide.', text: 'Choices, yes/no and scores, all answered together.', alt: 'Decide: three climbers below a steep snow face, with a yes/no, a choice and a score answered together, each with its probability.' },
    { src: '/img/blog/mobius-1/what-extract.jpg', width: 1920, height: 1080, title: 'Extract.', text: "A field's value, normalized, with where it was found.", alt: 'Extract: an invoice, with its total due, 42.50, and its due date, 2026-12-31, read from the page.' },
    { src: '/img/blog/mobius-1/what-span.jpg', width: 1920, height: 1080, title: 'Span.', text: 'Every mention of the labels you name.', alt: 'Span: an order over a container port at night, with the product, place, date and order number marked in the text.' },
    { src: '/img/blog/mobius-1/what-verify.jpg', width: 1920, height: 1080, title: 'Verify.', text: 'An answer checked against its source.', alt: 'Verify: an answer about Apollo 11 checked against its source, not supported, with the words all three marked.' },
    { src: '/img/blog/mobius-1/what-relation.jpg', width: 1920, height: 1080, title: 'Relation.', text: 'How two entities relate, one of 96 types.', alt: 'Relation: how Aurora X2 relates to Northwind Audio, manufacturer, one of 96 relation types.' },
    { src: '/img/blog/mobius-1/what-box.jpg', width: 1920, height: 1080, title: 'Box.', text: 'The thing you describe, boxed in a picture.', alt: 'Box: a rocket engine on a test stand, with the engine bell and the shock diamonds each boxed with its own confidence.' },
    { src: '/img/blog/mobius-1/what-track.jpg', width: 1920, height: 1080, title: 'Track.', text: 'The thing you describe, followed through a video.', alt: 'Track: a car on a winding mountain road at dusk, followed through a video with a box at every moment.' },
  ]}
/>

## How it works

<Stepper
  label="How it works"
  steps={[
    { title: 'The architecture', src: '/img/blog/mobius-1/architecture-light.jpg', width: 2176, height: 1340, alt: 'The MOBIUS architecture: a request (text, image, video, PDF and questions) goes through the tokenizer and vision encoder into the frozen decision core. The core reads the input once, in both directions, and reads each question at its readout position through one readout matrix into a typed answer. Extensions branch off the frozen core with their own adapters and heads', text: 'MOBIUS reads the whole input once, attending in both directions over it, and reads each core decision at its own readout position through one readout matrix.' },
    { title: 'One read, many questions', src: '/img/blog/mobius-1/architecture-one-read-light.jpg', width: 1920, height: 1200, alt: "One read, many questions: input tokens read each other in both directions; each question block reads the whole input and itself, never another block; a block's last token is its readout position", text: 'Each question block reads the whole input and itself, never another block. So one read answers every core question, and a core question adds a few tokens, not another pass.' },
    { title: 'Extensions on a frozen core', src: '/img/blog/mobius-1/architecture-extensions-light.jpg', width: 1920, height: 1120, alt: "Extensions on a frozen core: every row gets the frozen W x, and the extension's own question rows add B A x. Span and extract, which each replay the whole input in a pass of their own, add B A x on the input rows too; the other four leave the input rows frozen", text: "The extensions are branches on the frozen core, each with its own adapter and heads. An adapter acts on its extension's question rows, and span's and extract's on the input's rows too. Their questions are read in a second pass, after the core's, so the core's answers stay exactly the same." },
    { title: 'Pointer and box heads', src: '/img/blog/mobius-1/architecture-heads-light.jpg', width: 1920, height: 1120, alt: 'Pointer and box heads, schematic: the pointer head scores each input feature against the adapted question to find values and spans, the frozen features for verify and their own adapted features for span and extract; the box head reads each of four edges over 128 ordinal bins', text: 'Extract, span and verify point into the input: a pointer head scores the input features against the adapted question. A box is four edge markers, each read as 128 ordinal bins, and a track is a box per moment of the video.' },
    { title: 'Fugue Attention', src: '/img/blog/mobius-1/architecture-fugue-light.jpg', width: 1920, height: 1240, alt: "Fugue Attention: before, a copy of the input's keys sat in front of every question. Now the input's keys and values are kept in one run, the question blocks follow it, and each tile of up to 128 queries names the same run of input keys and its own, so one launch of attention per layer reads the input in place", text: "A fugue states a subject once and every voice enters on it. Here the input is encoded once and its keys and values are kept. Each question is a short block after it, and a work list tells every tile of queries where to read: the same run of input keys, in place, and its own. One launch of attention per layer runs every tile, so no key is copied per question and one request holds up to 4,096 questions." },
  ]}
/>

### The Fugue Attention algorithm

```text
for each request (one input, N questions):
  tokenize the input once, and each question alone
  encode the input in one forward; keep its keys and values
  for each forward, within the token budget:
    pack the next question blocks, each branching from the kept input
    list the tiles: up to 128 queries, the input's key run, their own
    for each layer, in one launch:
      each tile reads the input's keys in place, 32 at a time, then its own
  read each question at its readout position
```

Each question block reads the input and itself, never another block. Planning a 1,024-question ask took 8.9 s on the CPU before the input was tokenized once; it now takes 0.03 s (one AMD Instinct MI300X, BF16).

## See it in action

A taste of what one read can answer, in seven scenes. Try your own in the [Space](https://huggingface.co/spaces/vllm-sr/mobius-1) or with the [free API](https://app.vllm-sr.ai).

<Explorer
  label="Scenes"
  note="The scenes and their answers are illustrative."
  scenes={[
    { id: 'decide', label: 'Decide', kind: 'Image', src: '/img/blog/mobius-1/action-decide.jpg', alt: 'Three climbers below a steep snow face, with three questions about it: is the line safe to ski (yes, 0.97), which way down (the north couloir, 0.91), and the avalanche risk (2 of 5). The skier on the face is boxed.', input: [{ text: 'Three climbers below a steep snow face, with a skier on it.' }], answers: [
      { ask: 'Is the line safe to ski?', type: 'yes/no', value: 'yes', p: 0.97 },
      { ask: 'Which way down?', type: 'choice', value: 'north couloir', p: 0.91 },
      { ask: 'Avalanche risk', type: 'score', value: '2 of 5', note: 'expected 1.8' },
    ] },
    { id: 'extract', label: 'Extract', kind: 'PDF', src: '/img/blog/mobius-1/action-extract.jpg', alt: 'An invoice on a desk: the total due, 42.50, and the due date, 2026-12-31, read from 31 Dec 2026, with the total boxed on the page.', input: [{ text: 'An invoice.' }], answers: [
      { ask: 'What is the total due?', type: 'extract · number', value: '42.50', p: 1, note: 'normalized, with where it was found' },
      { ask: 'When is it due?', type: 'extract · date', value: '2026-12-31', note: 'read from "31 Dec 2026"' },
    ] },
    { id: 'span', label: 'Span', kind: 'Text', src: '/img/blog/mobius-1/action-span.jpg', alt: 'An order over a container port at night, with the product, the place, the date and the order number each marked in the text.', input: [{ text: 'Ship two Aurora X2 headphones to the Lisbon warehouse by 14 March, order 55-0193.' }], question: 'Find every product, place, date and order number.', answers: [
      { ask: 'product', type: 'span', value: 'Aurora X2 headphones', p: 0.94 },
      { ask: 'location', type: 'span', value: 'Lisbon', p: 0.91 },
      { ask: 'date', type: 'span', value: '14 March', p: 0.98 },
      { ask: 'order', type: 'span', value: '55-0193', p: 0.99 },
    ] },
    { id: 'verify', label: 'Verify', kind: 'Text', src: '/img/blog/mobius-1/action-verify.jpg', alt: 'An answer about Apollo 11 checked against its source: not supported, with the words “all three” marked as the unsupported part.', input: [
      { label: 'Source', text: 'Apollo 11 launched on 16 July 1969. Neil Armstrong and Buzz Aldrin landed in the lunar module Eagle on 20 July, while Michael Collins stayed in lunar orbit aboard the command module Columbia.' },
      { label: 'Answer', text: 'Apollo 11 landed in 1969, and all three astronauts walked on the Moon.' },
    ], answers: [
      { ask: 'Is the answer backed by its source?', type: 'verify', value: 'not supported', p: 0.99, note: 'unsupported: "all three"' },
    ] },
    { id: 'relation', label: 'Relation', kind: 'Text', src: '/img/blog/mobius-1/action-relation.jpg', alt: 'How Aurora X2 relates to Northwind Audio: manufacturer, one of 96 relation types, or none when nothing links them.', input: [{ text: 'Northwind Audio, based in Lisbon, makes the Aurora X2 headphones.' }], answers: [
      { ask: 'How is Aurora X2 related to Northwind Audio?', type: 'relation', value: 'manufacturer', p: 0.99, note: 'one of 96 types, or none when nothing links them' },
    ] },
    { id: 'box', label: 'Box', kind: 'Image', src: '/img/blog/mobius-1/action-box.jpg', alt: 'A rocket engine on a test stand: the engine bell and the shock diamonds in its exhaust, each boxed with its own confidence.', input: [{ text: 'A rocket engine firing on a test stand.' }], answers: [
      { ask: 'Find the engine bell', type: 'box', value: 'boxed', p: 0.99 },
      { ask: 'Find the shock diamonds', type: 'box', value: 'boxed', p: 0.97 },
    ] },
    { id: 'track', label: 'Track', kind: 'Video', src: '/img/blog/mobius-1/action-track.jpg', alt: 'A car on a winding mountain road at dusk, followed through a video with a box at every moment.', input: [{ text: 'A car on a winding mountain road at dusk.' }], answers: [
      { ask: 'Follow the car', type: 'track', value: 'a box at every moment', p: 0.98, note: 'twice a second; 0.98 at 12.5 s' },
    ] },
  ]}
/>

## Where it fits

<ArticleFigure
  src="/img/blog/mobius-1/scenarios-light.jpg"
  width={1920} height={572}
  alt="Where MOBIUS fits: model routing, agents and tool use, computer use, guardrails, evaluation and reward signals, grounding for RAG, document intelligence, knowledge graphs, privacy and compliance, vision and video, search and ranking, data curation."
/>

MOBIUS fits wherever a system has to decide quickly. It can route a request to the right model, check an agent's next step, guard a conversation, score an answer, ground a RAG reply, file a document, or mark personal data before it leaves. On [app.vllm-sr.ai](https://app.vllm-sr.ai), our voice agent Möbi already routes every turn with one MOBIUS read.

## How we trained it

MOBIUS 1.0 was trained and served on **AMD Instinct™ GPUs**, with multi-agent autoresearch.

<TrainedOnAmd loop={TRAINING_LOOP} />

## Get started

Get a free key at [app.vllm-sr.ai](https://app.vllm-sr.ai) and ask your first questions:

<CodeTabs {...FIRST_CALL} />

<LinkCards items={[
  { icon: 'space', title: 'Try it in the Space', text: 'Every question type, no key', href: 'https://huggingface.co/spaces/vllm-sr/mobius-1' },
  { icon: 'weights', title: 'Get the weights', text: 'Three formats, Apache-2.0', href: 'https://huggingface.co/collections/vllm-sr/mobius-10' },
  { icon: 'serve', title: 'Serve with vLLM-SR', text: 'The recipe for your cluster', href: 'https://recipes.vllm-sr.ai/e/mobius-1/' },
  { icon: 'card', title: 'Read the model card', text: 'Results and every detail', href: 'https://huggingface.co/vllm-sr/mobius-1' },
]} />

## Citation

```bibtex
@misc{mobius1_2026,
  title        = {{MOBIUS 1.0}: Open Foundation Decision Models},
  author       = {{The MOBIUS Team}},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/vllm-sr/mobius-1}}
}
```
