---
slug: mobius-1-flash
title: "MOBIUS-1 Flash: the Loop Transformer that decides"
description: "Thinks twice. Decides in 70 ms. An open 9B looped decision model. Give it a text, an image, a video or a PDF. It gives you an answer, and how sure it is."
authors: [Xunzhuo]
tags: [mobius, decision-models, loop-transformer, multimodal, semantic-router]
image: /img/blog/mobius-1-flash/social.jpg
featured: true
layout: launch
hide_table_of_contents: true
dek: "Thinks twice. Decides in 70 ms."
launch_actions:
  - label: Model card
    href: https://huggingface.co/vllm-sr/mobius-1-flash
    primary: true
    icon: /img/blog/mobius-1/logos/huggingface.png
  - label: Play with it
    href: https://huggingface.co/spaces/vllm-sr/mobius-1-flash
    icon: /img/blog/mobius-1/logos/huggingface.png
---

import { ArticleFigure, ArticleVideo } from '@site/src/components/ArticleMedia';
import { FeatureGrid, Gallery, LaunchNumbers, LinkCards } from '@site/src/components/LaunchMedia';

<ArticleFigure src="/img/blog/mobius-1-flash/social.webp" darkSrc="/img/blog/mobius-1-flash/social.webp" width={2400} height={1350} alt="MOBIUS-1 Flash, the Looped Decision Model. Thinks twice. Decides in 70 ms. Rodin's Thinker in white plaster, chin on his fist; a band of light with half a twist runs round him twice." />

**This is the winter of the loop.** Within a few days in November, GLM-5.4 and Inkling 2 Mini showed what happens when a model runs its middle layers more than once: it thinks like a deeper network without growing.

They loop to reason. **We loop to decide.**

Because most of what software asks a model does not need an essay. Is this spam? Which team should take it? Is the agent done? Is that the button? MOBIUS-1 Flash goes over the question twice inside the network, and then it simply decides, in 70 milliseconds, and says how sure it is.

<ArticleVideo landscape showcase
  src="/videos/mobius-1-flash/decided.mp4"
  poster="/img/blog/mobius-1-flash/decided-cover.webp"
  title="The film of MOBIUS-1 Flash"
>
  The film. The questions were picked for it; every answer is the model's own. 64 questions about one picture: 264 ms. About a text of 2,000 tokens: 222 ms. FP8 on one AMD Instinct MI325X, medians.
</ArticleVideo>

**You go first. Then it thinks twice.** Seven questions with a trap in each: your answer, its first thought, its second. [Play a round](https://huggingface.co/spaces/vllm-sr/mobius-1-flash).

Give it a text, an image, a video or a PDF, and ask everything you want to know at once. 9B, 6.4 GiB in INT4, open under Apache-2.0.

<!-- truncate -->

<LaunchNumbers
  label="MOBIUS-1 Flash in numbers"
  stats={[
    { value: '93.1%', label: 'Decision Bench', note: '997 of 1,071, BF16, our own run', headline: true },
    { value: '6.4 GiB', label: 'The INT4 build' },
    { value: '222 ms', label: '64 questions, one read' },
    { value: '4,096', label: 'questions, one request', note: 'All answered in 8.3 s' },
    { value: '0.02', label: 'Expected calibration error', note: 'On Decision Bench' },
  ]}
  chartTitle="Median latency per request"
  bars={[
    { label: 'One question', value: 70, display: '70 ms' },
    { label: 'Eight questions', value: 92, display: '92 ms' },
    { label: '64 questions', value: 222, display: '222 ms' },
    { label: '256 questions', value: 556, display: '556 ms' },
    { label: '1,024 questions', value: 2090, display: '2.1 s' },
  ]}
  ticks={[{ value: 0, label: '0' }, { value: 1000, label: '1 s' }, { value: 2000, label: '2 s' }, { value: 3000, label: '3 s' }]}
  note="A 2,000-token text, FP8 on one AMD Instinct MI325X."
/>

## Highlights

<FeatureGrid items={[
  { icon: 'read', title: 'Deeper, not bigger', text: 'The middle of the network runs twice before it answers: 44 layers of depth in a 32-layer model.' },
  { icon: 'types', title: 'It reads, it looks, it points', text: 'Nine kinds of question, from a plain yes or no to a box around the thing you mean, about text, images, video and PDF.' },
  { icon: 'calibrated', title: "It tells you when it isn't sure", text: 'On Decision Bench it says 92% and is right 93% of the time.' },
  { icon: 'extensible', title: 'One core, six more senses', text: "The extensions plug into a frozen core, and the core's own answers stay exactly the same." },
  { icon: 'inputs', title: 'Runs on the card you have', text: 'A 12 GB graphics card holds the model with all six extensions on.' },
  { icon: 'words', title: 'Plain words', text: 'Describe the options, labels or fields as you would to a colleague, with no fine-tuning and no prompt templates.' },
]} />

## How it loops

<ArticleFigure src="/img/blog/mobius-1-flash/architecture-wide-light.webp" darkSrc="/img/blog/mobius-1-flash/architecture-wide.webp" width={2000} height={1080} phone={{ src: '/img/blog/mobius-1-flash/architecture-light.webp', darkSrc: '/img/blog/mobius-1-flash/architecture.webp', width: 2000, height: 2103 }} alt="The architecture of MOBIUS-1 Flash: a prelude of four layers, three loops of four layers each that run twice, a coda of sixteen; one loop in full with its two passes and the half step; one read of the state and a branch for every question; six extensions on the frozen core." />

Read a contract once, and you know what each clause says. Read it again, and you see what clause nine does to clause two. The words are the same. You are not.

That is the idea of the loop. Twelve of the 32 layers, the ones in the middle, stand in three groups of four, and each group runs twice with the same weights. The first pass goes half of the way. The second starts from what the first has understood.

So your question goes 44 layers deep into a model that stores 32. Nothing more to download, nothing more to keep in memory.

## Punches above its weights

<ArticleFigure src="/img/blog/mobius-1-flash/benchmarks-wide-light.webp" darkSrc="/img/blog/mobius-1-flash/benchmarks-wide.webp" width={2000} height={1125} phone={{ src: '/img/blog/mobius-1-flash/benchmarks-light.webp', darkSrc: '/img/blog/mobius-1-flash/benchmarks.webp', width: 2000, height: 2070 }} alt="Two public boards, a selection, highest score first. The Jev Decision Index: MOBIUS-1 30B, Bespoke Nimble 27B, GLiDE 27B, MOBIUS-1 Flash 9B, Strands Decider 31B, H2O Lightning 27B, Nemotron 8B, Meteor 9B, z3-flash 9B, Jina Decision 26B, Perplexity Decider 27B, Piccolo 27B, Jev 1.16, NTele-Hybrid 27B. Decision Bench: MOBIUS-1 30B, Microsoft Decision 1.1, Gemini Decision 2, MOBIUS-1 Flash 9B, DeepSeek V4.1 Flash 552B, Claude Sonnet 5, Clef 2 57B, GPT-5.6 Luna, GLM-5.3 Flash 320B, Meteor 9B, Claude Haiku 4.5, GLiDE 9B, z3-flash 9B, Nemotron 8B." />

A private test convinces nobody, so here are the two public boards of the field. On the Jev Decision Index, 37 public benchmarks in one number, MOBIUS-1 Flash reaches 71.5; Jev 1.16 reaches 64.6. On questions of that index that we kept sealed until the weights were frozen, it scores 72.0 and Nemotron-3.5-Decision-8B 71.1. On [Decision Bench](https://decisionbench.ai), 1,071 questions from everyday software, it answers 93.1% right, asked with the board's own harness. On its leaderboard Claude Sonnet 5, GPT-5.6 Luna and GLM-5.3-Flash stand below that.

These are the scores of the BF16 weights; FP8, the fast build, gets 92.8% on Decision Bench.

Where a question asks for sheer knowledge, Jev 1.16 and MOBIUS-1 stay ahead. A network of nine billion parameters does not hold the library. It holds the judgment. All 37 benchmarks one by one, also those in which others are ahead, are [with the model](https://huggingface.co/vllm-sr/mobius-1-flash/blob/main/EVALUATION.md).

## It tells you when it isn't sure

<ArticleFigure src="/img/blog/mobius-1-flash/calibration-light.webp" darkSrc="/img/blog/mobius-1-flash/calibration.webp" width={2000} height={1067} alt="How sure MOBIUS-1 Flash says it is against how often it is right, on Decision Bench. Calibration error 0.02." />

On Decision Bench it says 92% on average, and is right 93% of the time. So you can set a threshold: let everything above it pass, and look at the rest yourself. On ground it knows less it is a few points too sure; [the page beside the model](https://huggingface.co/vllm-sr/mobius-1-flash/blob/main/EVALUATION.md) says where.

## One core, six more senses

<ArticleFigure src="/img/blog/mobius-1-flash/extensions.webp" darkSrc="/img/blog/mobius-1-flash/extensions.webp" width={2000} height={1333} alt="One core with six extensions built in: Extract, Span, Verify, Relation, Box and Track." />

The core makes choices, says yes or no, and gives scores. Six extensions plug into it, and each adds a sense of its own. None of them touches the core: load one, load all six, or load none, and the core's answers stay the same, down to the last bit.

A new ability does not need a new model. That is what we mean by extensible.

## See it in action

Every answer in these pictures is the model's own. The scenes were made for this post; where a question is about the picture, the model looked at that very picture. Click one to open it larger.

<Gallery
  label="See it in action"
  items={[
    { src: "/img/blog/mobius-1-flash/action-decide.webp", width: 1920, height: 1080, title: "Decide.", text: "A choice, a yes or no, and a score about one scene, from one read.", alt: "A railway switch at night: a red light on the left, a green one on the right. Which track is clear? right, 98%; Is a train coming? no, 74%; How thick is the fog? light fog, 56%." },
    { src: "/img/blog/mobius-1-flash/action-box.webp", width: 1920, height: 1080, title: "Box.", text: "The things you describe, each with its own confidence.", alt: "A red kayak between icebergs, seen from above; its wake of light goes once around one of them. The red kayak, boxed with 87%; The iceberg inside the loop of light, boxed with 99.6%." },
    { src: "/img/blog/mobius-1-flash/action-extract.webp", width: 1920, height: 1080, title: "Extract.", text: "A field's value, clean and typed.", alt: "A crane at night lifts one container out of a dark stack; beside it a message and its three facts. The name of the ship: Aurora; The day the ship leaves: 2027-01-08; What the port charges: 18250." },
    { src: "/img/blog/mobius-1-flash/action-span.webp", width: 1920, height: 1080, title: "Span.", text: "Every mention of what you name.", alt: "A dark town at night in which a few houses are lit; beside it a message in which a name, a phone number and an address are marked." },
    { src: "/img/blog/mobius-1-flash/action-verify.webp", width: 1920, height: 1080, title: "Verify.", text: "The part of an answer that its source does not support.", alt: "A lighthouse at night whose light falls on one rock; beside it a source and an answer, and the sentence that is not so is marked." },
    { src: "/img/blog/mobius-1-flash/action-relation.webp", width: 1920, height: 1080, title: "Relation.", text: "How two names are connected, one of 96 relations.", alt: "A boathouse and a cabin on two shores of a fjord at night, with a line of light between them. Nordlicht Audio and Mira Falk: founded by." },
  ]}
/>

## 64 questions in one read, 4,096 in one request

<ArticleFigure src="/img/blog/mobius-1-flash/one-read.webp" darkSrc="/img/blog/mobius-1-flash/one-read.webp" width={2000} height={1567} alt="64 questions about one letter, each with its answer. 64 answers about a text of 2,000 tokens take one read and 222 ms; asked one by one, 4.5 seconds. 4,096 questions in one request take 8.3 seconds." />

MOBIUS-1 Flash reads the letter once. Each of these questions is a short block behind it, so the second costs little, and the sixty-fourth costs no more. On one AMD Instinct MI325X, 64 answers about a text of 2,000 tokens take 222 ms. Asked one by one, they take 4.5 seconds.

So ask everything. Not only which team should answer, but whether there is a deadline, whether it is a present, and whether anyone has mentioned a lawyer.

And 64 is not much. Up to 256 questions share one read on this card, and a single request may bring 4,096. Every one of them gets its answer, and the last is there after 8.3 seconds.

<ArticleFigure src="/img/blog/mobius-1-flash/asked.webp" darkSrc="/img/blog/mobius-1-flash/asked.webp" width={2000} height={1125} alt="It cannot draw. But ask it 4,096 times: at 4,096 points of one photo, is this point on the big elephant? Every yes lights its point, and the elephant appears. 7.1 seconds for all of them.">
  One photo, asked at 64 × 64 points: is this point on the big elephant? Every yes lights its point, the surer the larger. The questions are short, so all of them take 7.1 seconds; the photo is read 14 times for them. [Tap the points yourself](https://huggingface.co/spaces/vllm-sr/mobius-1-flash).
</ArticleFigure>

## Frontier decisions in 6.4 GiB

<ArticleFigure src="/img/blog/mobius-1-flash/sizes.webp" darkSrc="/img/blog/mobius-1-flash/sizes.webp" width={2000} height={1167} alt="Three sizes: BF16 15.7 GiB, FP8 9.2 GiB, INT4 6.4 GiB." />

Three builds, one model. FP8 is the fastest of the three, INT4 the smallest. On questions of our own, 99 of 100 answers in FP8 and 99 in INT4 are those of BF16. On Decision Bench BF16 gets 93.1% right, FP8 92.8% and INT4 92.3%. The model and all six extensions fit a 12 GB graphics card, the kind that sits in a desktop computer.

## Where it fits

<ArticleFigure src="/img/blog/mobius-1-flash/scenarios.webp" darkSrc="/img/blog/mobius-1-flash/scenarios.webp" width={2000} height={1173} alt="Where MOBIUS-1 Flash fits: routing, agents, computer use, guardrails, evaluation, grounding, documents, knowledge, privacy, vision, search and data." />

Wherever software has to decide. Which model gets this request? May the agent take its next step? Is the answer backed by its source? Where on the screen is the button? What has to be blacked out before the text leaves the house?

[MOBIUS-1](https://huggingface.co/vllm-sr/mobius-1) (30B) stays the largest and strongest of the family. Flash is the one you put in front of everything.

## Get started

```bash
pip install "transformers>=5.17" torch pillow
```

```python
from transformers import AutoModel

model = AutoModel.from_pretrained("vllm-sr/mobius-1-flash", trust_remote_code=True, device_map="cuda")

print(model.decide("My order came broken. I want my money back.", {
    "team": {"type": "choice", "instructions": "Which team should answer?",
             "criteria": {"returns": "Damaged or wrong goods", "billing": "Invoices and payments"}},
    "upset": {"type": "noul", "instructions": "Is the customer upset?"},
}))
```

Pictures, PDF, video and all six extensions go through the same call; the [model card](https://huggingface.co/vllm-sr/mobius-1-flash#quick-start) has them in one place. This is the simplest way to try it, and it takes 1.7 to 2.1 times as long as the serving runtime, [vLLM Semantic Router](https://github.com/vllm-project/semantic-router), whose speeds stand in this post. The card also says how to serve it.

<LinkCards items={[
  { icon: 'space', title: 'Play with it', text: 'You go first, then it thinks twice', href: 'https://huggingface.co/spaces/vllm-sr/mobius-1-flash' },
  { icon: 'weights', title: 'Get the weights', text: 'Three formats, Apache-2.0', href: 'https://huggingface.co/collections/vllm-sr/mobius-10' },
  { icon: 'card', title: 'Read the model card', text: 'Results and every detail', href: 'https://huggingface.co/vllm-sr/mobius-1-flash' },
]} />

## Citation

```bibtex
@misc{mobius1flash_2026,
  title        = {{MOBIUS-1 Flash}: A Loop Transformer for Decisions},
  author       = {{The MOBIUS Team}},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/vllm-sr/mobius-1-flash}}
}
```
