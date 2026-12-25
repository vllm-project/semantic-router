---
slug: fugue-attention
title: "Fugue Attention: 4,096 questions, one read"
description: "MOBIUS-1 reads an input once and answers up to 4,096 questions about it in one request: 12.2 seconds on one AMD Instinct MI300X."
authors: [Xunzhuo]
tags: [mobius, decision-models, performance, amd, rocm, semantic-router]
image: /img/blog/fugue-attention/social.jpg
layout: launch
hide_table_of_contents: true
dek: "How MOBIUS-1 answers them all in 12.2 seconds on one GPU."
launch_actions:
  - label: HF Space
    href: https://huggingface.co/spaces/vllm-sr/fugue-attention
    primary: true
    icon: /img/blog/mobius-1/logos/huggingface.png
  - label: Model Card
    href: https://huggingface.co/vllm-sr/mobius-1
    icon: /img/blog/mobius-1/logos/huggingface.png
---

import { ArticleFigure, ArticleVideo } from '@site/src/components/ArticleMedia';
import { Gallery, LaunchHero, LaunchNumbers, LinkCards } from '@site/src/components/LaunchMedia';

<LaunchHero
  poster="/img/blog/fugue-attention/hero.jpg"
  webm="/videos/fugue-attention/hero-loop.webm"
  mp4="/videos/fugue-attention/hero-loop.mp4"
  width={2400} height={1350}
  alt="The MOBIUS mark, a Möbius strip made of 4,096 blue beads, turning on a pale background."
/>

Ask MOBIUS-1 everything at once.

- **One read.** The input is read once, and every question branches from it.
- **Up to 5.1× faster.** 1,024 questions take 3.1 seconds on one AMD Instinct MI300X, down from 15.7.
- **Just as accurate.** 12,257 labelled questions, no measurable change.

<!-- truncate -->

<ArticleVideo
  src="/videos/fugue-attention/film-336hz.mp4"
  poster="/img/blog/fugue-attention/film-poster.jpg"
  title="336 Hz: 4,096 beads, one plate, one note"
  landscape
  showcase
>
  336 Hz. Every bead is a question, and the plate holds 4,096. The film plays the real run, at 336 answers a second. Sound on.
</ArticleVideo>

<LaunchNumbers
  label="Fugue Attention in numbers"
  sourceLabel="The measurements"
  stats={[
    { value: '12.2 s', label: '4,096 questions, one request', note: 'One MI300X, FP8, a 2,000-token text.', headline: true },
    { value: '4,096', label: 'Questions in one request', note: 'It was 128.' },
    { value: '336 / s', label: 'Answers a second, FP8' },
    { value: '5.1×', label: 'Throughput at 1,024 questions', note: 'MI300X, FP8: 65 to 330 a second.' },
    { value: '6.1×', label: 'With four asks at a time', note: 'MI300X, FP8: 53 to 324 a second.' },
  ]}
  chartTitle="Median time to answer N questions about one text"
  bars={[
    { label: '128 questions', value: 619, display: '619 ms' },
    { label: '512 questions', value: 1600, display: '1.6 s' },
    { label: '1,024 questions', value: 3100, display: '3.1 s' },
    { label: '2,048 questions', value: 6100, display: '6.1 s' },
    { label: '4,096 questions', value: 12200, display: '12.2 s' },
  ]}
  ticks={[
    { value: 0, label: '0' },
    { value: 4000, label: '4 s' },
    { value: 8000, label: '8 s' },
    { value: 12000, label: '12 s' },
  ]}
  note="A 2,000-token text, FP8 on one AMD Instinct MI300X, one ask at a time."
  source="https://github.com/vllm-project/semantic-router/pull/9978"
/>

Four times the questions in less time: 512 questions now take 1.6 seconds in FP8 on an MI300X, and the old limit of 128 took 2.0 seconds. From there the time grows in a straight line, at about 336 answers a second, up to 4,096.

How much is that against asking one question at a time? A chat model that spends about a second on each question, which is our assumption and not a measurement, needs 1 hour 8 minutes for 4,096 of them. That is 336 times longer, and it is the comparison the film makes.

## One subject, many voices

A fugue states a subject once, and the other voices enter on it. A MOBIUS-1 request is built the same way: the input is the subject, and every question is a voice. Fugue Attention is our name for the way the runtime lets thousands of voices share one subject:

- **The subject is tokenized once.** The input's tokens don't depend on the question that follows, so they are prepared once and not once per question.
- **It is encoded once, and kept.** The first forward pass keeps the input's attention keys and values. A long request runs in several passes, and the later ones branch their questions from what the first kept.
- **Every voice reads it in place.** A layer's attention is one launch over a work list that says where each question reads. The keys stay where they are, and nothing is copied per question.
- **Voices don't list each other.** A request of more than 128 questions doesn't carry the list of its questions in front of the input. That was measured, and it costs no accuracy (see below).

<ArticleFigure
  src="/img/blog/fugue-attention/fugue-light.png"
  darkSrc="/img/blog/fugue-attention/fugue-dark.png"
  width={2000} height={1160}
  diagram
  alt="Before: every question carries its own copy of the input, which is tokenized and encoded again for each of the N questions. Now: the input is read once and its keys and values kept; N questions are tokenized once and branch from them, in one launch of attention."
>
  Before, the input was read again for every question. Now it is read once.
</ArticleFigure>

Shared-prefix attention is not a new idea. [Hydragen](https://arxiv.org/abs/2402.05099), [CoDec](https://arxiv.org/abs/2505.17694) and [PAT](https://arxiv.org/abs/2511.22333) speed up decoding when many sequences share a prefix, by reading the prefix's keys and values once for all of them. MOBIUS-1 doesn't decode. Every answer is a probability read from one forward pass, so what matters here is how the questions branch from the input and how the work is cut into passes. Our kernel is written in Triton for AMD gfx942, the MI300X and the MI325X.

## From 8 to 4,096

The film climbs a ladder: 8 questions, then 128, then 4,096. Every rung is a measurement.

<Gallery
  label="The film, frame by frame"
  items={[
    { src: '/img/blog/fugue-attention/film-8.jpg', width: 2000, height: 1125, title: 'Eight.', text: 'Each bead is a question. Eight take 150 ms on an MI300X in FP8.', alt: 'Six blue beads on a white plate, with an 8 printed behind them.' },
    { src: '/img/blog/fugue-attention/film-128.jpg', width: 2000, height: 1125, title: '128.', text: 'The old limit. 619 ms now, against 2.0 seconds before.', alt: 'A square of blue beads on a white plate, with 128 printed behind them.' },
    { src: '/img/blog/fugue-attention/film-4096.jpg', width: 2000, height: 1125, title: '4,096.', text: 'The plate is full: 12.2 seconds, all of them.', alt: 'A plate covered with blue beads, the last of them still landing.' },
    { src: '/img/blog/fugue-attention/film-note.jpg', width: 2000, height: 1125, title: 'A note, not a rhythm.', text: 'At 336 answers a second the beads land as one tone, 336 Hz, close to an E4.', alt: 'Blue beads gathered along the nodal lines of a vibrating black plate.' },
    { src: '/img/blog/fugue-attention/film-fugue.jpg', width: 2000, height: 1125, title: 'Fugue Attention.', text: 'One subject, stated once. Every question enters on it.', alt: 'The words Fugue Attention printed on a white plate, with blue beads falling onto it.' },
    { src: '/img/blog/fugue-attention/film-launch.jpg', width: 2000, height: 1125, title: '53 to 324.', text: 'Answers a second on one MI300X in FP8, four asks of 1,024 questions at a time, before and after.', alt: 'Two groups of beads: 53 in dark grey, at launch, and 324 in blue, now.' },
  ]}
/>

<ArticleFigure
  src="/img/blog/fugue-attention/ladder-light.png"
  darkSrc="/img/blog/fugue-attention/ladder-dark.png"
  width={2000} height={1229}
  alt="Median time to answer N questions about one text on one MI300X, before and after, from 1 to 4,096 questions, in BF16 and FP8. After is 1.3 to 1.6 times faster at a few questions, 3.9 times faster in BF16 and 5.1 times faster in FP8 at 1,024 questions."
>
  Before, a request held at most 128 questions, so larger asks were sent as several requests at once. There is no "before" past 2,048.
</ArticleFigure>

One text of about 2,000 tokens and N questions about it, sent over HTTP to one worker on one GPU. At 1,024 questions:

| One GPU | Before | Now | Faster |
| :-- | --: | --: | --: |
| MI300X, BF16 | 19.3 s | 5.0 s | **3.9×** |
| MI300X, FP8 | 15.7 s | 3.1 s | **5.1×** |
| MI325X, BF16 | 14.8 s | 4.1 s | **3.6×** |
| MI325X, FP8 | 11.8 s | 2.7 s | **4.4×** |

<ArticleFigure
  src="/img/blog/fugue-attention/throughput-light.png"
  darkSrc="/img/blog/fugue-attention/throughput-dark.png"
  width={2000} height={1160}
  alt="Questions answered a second at 1,024 questions, before and after, on MI300X and MI325X in BF16 and FP8: 53 to 204, 65 to 330, 69 to 247 and 86 to 379."
>
  The MI300X had the machine to itself. The MI325X was one GPU of a node that was busy with other work.
</ArticleFigure>

Four asks at a time, the MI300X in FP8 goes from 53 to 324 questions a second, 6.1 times as many. Small requests gain too: one question takes 185 ms instead of 240 ms on an MI300X in BF16. The [full tables](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/rocm-mobius-1-many-questions.md) go from 1 question to 4,096.

## Raising the limit made it slower

The obvious first step was to change 128 to a bigger number. We tried it: one request with 1,024 questions took **43 seconds**. Eight requests of 128 took 19.

<ArticleFigure
  src="/img/blog/fugue-attention/where-light.png"
  darkSrc="/img/blog/fugue-attention/where-dark.png"
  width={2000} height={997}
  alt="1,024 questions on one MI300X in BF16: with the limit raised, one request took 43 seconds, 31.5 on the CPU tokenizing and 11.4 on the GPU; eight requests of 128 took 19.3 seconds; now one request takes 5.0 seconds."
>
  The GPU worked for 11 of the 43 seconds. The rest was the CPU, preparing the prompt.
</ArticleFigure>

Every question was rendered and tokenized together with the whole input, so 1,024 questions meant tokenizing the same text 1,024 times. At 128 questions this already took 1.1 seconds, almost as long as the model itself, and the GPU sat idle for about half of every request. The model was only half of the problem.

## What changed

**Tokenize the input once.** Preparing 1,024 questions went from 31 seconds to 25 milliseconds.

**Split the work, keep the read.** A request of 1,024 questions is about 54,000 tokens, more than one forward pass should hold. Splitting it used to mean reading the input again in every pass. Now the first pass keeps what the model computed for the input, its attention keys and values, and the later passes branch their questions from it. MOBIUS-1 keeps only two key heads a layer, so this is cheap: about 100 MB for a 2,000-token text.

**Read the input in place.** In every layer, each question looks at the input and at itself. The attention kernel we used wants those keys side by side in memory, so every layer copied the input once per question. The new kernel takes a list of where to look instead. For 1,024 questions, attention went from 2.7 seconds to 0.27.

**Trim the rest.** We fused the small steps between layers into one kernel, wrote FP8 values directly instead of converting them later, and changed how the BF16 weights are laid out. The last layer computes only the positions we read an answer from.

Where 1,024 questions spend their time on one MI300X, in BF16:

| 1,024 questions | Before | Now |
| :-- | --: | --: |
| Tokens read | 83,400 | 54,400 |
| Preparing the prompt (CPU) | 8.9 s | 0.03 s |
| Running the model (GPU) | 10.9 s | 4.8 s |
| GPU busy | 48% | 99% |

Matrix products are now 87% of the GPU's time, and they run close to the fastest this GPU does at these sizes. The next big step has to come from doing less arithmetic, not from doing it better.

## Long requests no longer block short ones

A five-question request that arrives behind a 1,024-question one used to wait for much of it. Now other requests run between its passes.

<ArticleFigure
  src="/img/blog/fugue-attention/short-light.png"
  darkSrc="/img/blog/fugue-attention/short-dark.png"
  width={2000} height={812}
  alt="With a 1,024-question request always running on the same MI300X, a five-question request took, at the 90th percentile, 12.4 seconds before and 1.7 seconds now in BF16, and 10.7 seconds before and 1.0 second now in FP8."
>
  The 90th-percentile latency of a short request that runs beside a long one.
</ArticleFigure>

## Does it still answer well?

Two things could have changed the answers, so we measured both on public, labelled data.

**The new kernels** add numbers in another order, which moves results by rounding. On 12,257 labelled questions the accuracy didn't change by a measurable amount, and against the model's own reference code the decisions agree as often as they did before: 3,111 of 3,117 in BF16, against 3,107 on `main`.

**The question list** was the surprise. MOBIUS-1 normally sees a list of all of a request's questions before it reads the input. With a thousand questions that list alone is a quarter of the tokens, so for requests of more than 128 questions we leave it out. We expected to pay for that. Instead, it is as accurate as asking each question alone, and more accurate than a list of 1,024:

<ArticleFigure
  src="/img/blog/fugue-attention/accuracy-light.png"
  darkSrc="/img/blog/fugue-attention/accuracy-dark.png"
  width={2000} height={1020}
  alt="Correct answers on labelled data. EuroVoc yes/no tagging: 84.4% asked alone, 84.6% with no list, 77.6% with a list of 1,024. QuALITY: 92.7%, 92.5% and 91.4%. Ten short-text sets: 88.0%, 87.6% and 86.5%."
>
  With a list of 1,024, yes/no tagging loses seven points: the model says yes less often.
</ArticleFigure>

One of the ten short-text sets, Emotion, does better when each question is asked alone: 71.3% against 66.0%, and a list doesn't bring it back. So a long request is not a compromise on quality overall. In one test we put 1,024 short messages in one request and asked for the emotion of each: 69.3% right, against 68.1% with one request per message.

## Try it

```bash
vllm-sr serve vllm-sr/mobius-1 -e --platform rocm \
  --max-num-batched-tokens 16384 --max-num-seqs 1024
```

```python
import json, urllib.request

topics = ["refunds", "shipping", "a damaged item", "a legal threat"]  # up to 4,096 questions
body = {
    "model": "vllm-sr/mobius-1",
    "state": "Order 1182 arrived broken. I want my money back this week or I call my lawyer.",
    "questions": {t: {"type": "noul", "instructions": f"Is this message about {t}?"} for t in topics},
}
request = urllib.request.Request(
    "http://localhost:8899/v1/systemone",
    json.dumps(body).encode(),
    {"Content-Type": "application/json"},
)
answers = json.load(urllib.request.urlopen(request))["answers"]
print({t: round(a["noul"], 3) for t, a in answers.items()})
```

A few things worth knowing:

- **Requests of up to 128 questions answer as they did.** They keep their question list. Past 128, a question's answer no longer depends on what else you ask.
- **`--max-num-batched-tokens` trades the two latencies.** At 16,384 a short request waits up to about 1.5 seconds behind a long one in BF16. At 8,192 it waits half that, and the long one takes about 10% longer.
- **FP8 is faster still:** 330 questions a second on one MI300X, against 204 in BF16. The recipe serves BF16. We are still checking the FP8 model's `span` and `verify` answers; its choices, yes/no answers and scores are as accurate as BF16's.
- **Memory:** a request of 4,096 questions peaks at 64 GB of device memory in BF16, the same as one of 1,024.

<LinkCards items={[
  { icon: 'space', title: 'Watch it run', text: '4,096 questions, replayed', href: 'https://huggingface.co/spaces/vllm-sr/fugue-attention' },
  { icon: 'weights', title: 'Get the weights', text: 'Three formats, Apache-2.0', href: 'https://huggingface.co/collections/vllm-sr/mobius-10' },
  { icon: 'serve', title: 'Serve with vLLM-SR', text: 'The recipe for your cluster', href: 'https://recipes.vllm-sr.ai/e/mobius-1/' },
  { icon: 'card', title: 'Read the measurements', text: 'Every table, every run', href: 'https://github.com/vllm-project/semantic-router/pull/9978' },
]} />

The code, the recipe and the measurements are in the [vLLM Semantic Router repository](https://github.com/vllm-project/semantic-router). The model is on [Hugging Face](https://huggingface.co/vllm-sr/mobius-1), under Apache-2.0.
