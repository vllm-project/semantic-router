---
title: Many questions at once
sidebar_label: Many questions at once
description: Ask MOBIUS-1 Flash up to 4,096 questions about one input in one request, and know when a long list costs accuracy.
---

# Many questions at once

Questions about the same input share its reading. So put all questions about the same text into one request.

| Questions about a text of 2,000 tokens | One request | One request a question, one after the other |
| --- | ---: | ---: |
| one | 70 ms | 70 ms |
| 64 | 222 ms | 4.5 s |
| 256 | 556 ms | |
| 4,096, the most a request may hold | 8.3 s | |

<small>FP8 on one AMD Instinct MI325X, medians.</small>

## How to ask

`model` is the model you serve, for example `vllm-sr/mobius-1-flash-FP8`. Every question has a name of your choice, and its answer comes back under that name.

```bash
curl -s localhost:8899/v1/decisions -H 'content-type: application/json' -d '{
  "model": "vllm-sr/mobius-1-flash",
  "state": "The city will close the harbor bridge for eleven days in March. Ferries will run every ten minutes.",
  "questions": {
    "topic":  {"type": "choice", "instructions": "What is the text about?",
               "criteria": {"traffic": null, "sport": null, "health": null}},
    "free":   {"type": "noul", "instructions": "Does the text say that the ferries are free?"},
    "impact": {"type": "score", "instructions": "How much does this change daily life in the city?",
               "criteria": ["not at all", "a little", "a lot"]}
  }}'
```

From Python, with many questions made from a list:

```python
import json, urllib.request

topics = ["travel", "food", "health", "sport", "music", "money", "law", "school"]
body = {
    "model": "vllm-sr/mobius-1-flash",
    "state": open("article.txt").read(),
    "questions": {t: {"type": "noul", "instructions": f"Is the text about {t}?"} for t in topics},
}
request = urllib.request.Request("http://localhost:8899/v1/decisions", json.dumps(body).encode(),
                                 {"content-type": "application/json"})
answers = json.load(urllib.request.urlopen(request))["answers"]
print({t: round(a["noul"], 3) for t, a in answers.items()})
```

If you only want to know which labels fit, a `set` question is shorter. It asks one yes/no question a label for you:

```json
{
 "model": "vllm-sr/mobius-1-flash",
 "state": "The city will close the harbor bridge for eleven days in March. Ferries will run every ten minutes and are free with a bus ticket. Shops on the south bank fear for their Easter trade.",
 "questions": {
  "topics": {
   "type": "set",
   "instructions": "Which topics does the text touch?",
   "criteria": {
    "travel": null,
    "food": null,
    "health": null,
    "sport": null,
    "music": null,
    "money": null,
    "law": null,
    "school": null
   }
  }
 }
}
```

```json
{
 "answers": {
  "topics.travel": {"type": "noul", "noul": 0.968},
  "topics.food": {"type": "noul", "noul": 0.06},
  "topics.health": {"type": "noul", "noul": 0.001},
  "topics.sport": {"type": "noul", "noul": 0.004},
  "topics.music": {"type": "noul", "noul": 0.001},
  "topics.money": {"type": "noul", "noul": 0.282},
  "topics.law": {"type": "noul", "noul": 0.015},
  "topics.school": {"type": "noul", "noul": 0.002}
 },
 "sets": {
  "topics": {
   "selected": ["travel"],
   "probabilities": {
    "travel": 0.968,
    "food": 0.06,
    "health": 0.001,
    "sport": 0.004,
    "music": 0.001,
    "money": 0.282,
    "law": 0.015,
    "school": 0.002
   }
  }
 },
 "thresholds": {"topics": 0.5}
}
```

## Up to 64 questions: the model sees the list

The model reads the instructions of all questions before it reads your input. That helps it to know what matters. It also means that an answer can change a little with what else is asked.

- With up to 64 questions in a request, all of them are listed.
- With more, none is listed. A question then no longer depends on the others, and only the reading of the input is shared.
- Each label of a `set` counts as one question. Extension questions don't count and are never listed.

What this costs, measured on questions whose neighbors had nothing to do with them:

| A question among | Accuracy against asking it alone, points |
| --- | ---: |
| eight | -0.05 ± 0.10 |
| sixteen | -0.18 ± 0.12 |
| 64 | -0.14 ± 0.14 |
| more than 64 (no list) | -0.03 ± 0.14 |

**What to do with this**

- Up to 64 questions: don't think about it.
- More than that: still one request. The loss is small, the time you save is not.
- One question that must be right: ask it alone, or in a small group of its own.
- To get the same answer again, send the same set of questions again.

## How many share one read

The runtime answers a request in groups. Each group reads the input once, and how large a group may be depends on the memory of the card:

| Card | Questions in one read | Tokens in one read, with the input |
| --- | ---: | ---: |
| 160 GB and more | 256 | 32,768 |
| 64 to 160 GB | 128 | 16,384 |
| 32 to 64 GB | 64 | 8,192 |
| under 32 GB | 32 | 4,096 |

You need not split a longer request yourself: 4,096 questions are all answered, and the text is read 15 times for them with the largest groups. If your card has room, raise both with `--max-num-seqs 256 --max-num-batched-tokens 32768`. The times above were measured with these limits.

## Limits

| | |
| --- | --- |
| Questions a request | 4,096 |
| Tokens of the input and all questions together | 524,288 |
| Tokens of the input and its longest question | 65,536 |
| Options of a choice, labels of a set or span | 255 |
| Levels of a score | 10 |

A request over a limit is refused with the reason. Nothing is cut off silently. Check your own cases if a request goes far beyond 8,192 tokens: most of our tests are shorter.

## When a question fails

`POST /v1/decisions` answers what it can. A question that cannot be answered carries its own error, the others are answered:

```json
{
 "model": "vllm-sr/mobius-1-flash",
 "state": "The tunnel opened in 1911.",
 "questions": {
  "old": {"type": "noul", "instructions": "Is the tunnel more than a hundred years old?"},
  "backed": {"type": "verify"}
 }
}
```

```json
{
 "answers": {
  "old": {"type": "noul", "noul": 0.943},
  "backed": {
   "type": "verify",
   "error": "invalid_question",
   "reason": "question_malformed",
   "message": "verify reads one answer part against context parts"
  }
 }
}
```

If no question of a request can be answered, the request itself fails with status 400. `POST /v1/systemone` fails as a whole at the first question that fails.
