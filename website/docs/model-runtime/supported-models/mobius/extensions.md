---
title: The six extensions
sidebar_label: The six extensions
description: What extract, span, verify, relation, box and track take and return on MOBIUS-1 Flash.
---

# The six extensions

Choice, yes/no (`noul`) and score are answered by the core. Six more types are answered by extensions, small parts beside the core. You ask them in the same request, under names of your own.

- **The core's answers don't change** when you add an extension question, not by one bit.
- **An extension costs time once.** The first question of a type adds the most; more of the same type add little.

| Beside eight core questions on 2,000 tokens | Time, ms (FP8, one MI325X) |
| --- | ---: |
| nothing else | 92 |
| a verify | 119 |
| a relation pair | 144 |
| an extract | 185 |
| a span question with four labels | 192 |
| a verify, 16 pairs, four extracts and a span question | 273 |

## Extract: what does the text say for this field?

**You give** `instructions`, the field in your own words. `value` is `text` (the default), `number` or `date`. `locale`, such as `de-DE`, settles how to read `1.234` or `03/04`.

```json
{
 "model": "vllm-sr/mobius-1-flash",
 "state": "Tidewell Optics in Hamburg has sold 12 microscopes to Halden Instruments for 18,640 euros in all. They leave on 8 January and arrive by 15 January 2027. Ask Jana Voss about the papers: +49 40 66969 123, j.voss@example.org.",
 "questions": {
  "price": {"type": "extract", "instructions": "The price of the whole order", "value": "number"},
  "arrives": {"type": "extract", "instructions": "The day by which the goods arrive", "value": "date"},
  "seller": {"type": "extract", "instructions": "The company that sells"}
 }
}
```

```json
{
 "answers": {
  "price": {"type": "extract", "found": 1.0, "value": "18640", "text": "18,640 euros", "start": 77, "end": 89},
  "arrives": {
   "type": "extract",
   "found": 1.0,
   "value": "2027-01-15",
   "text": "15 January 2027",
   "start": 136,
   "end": 151
  },
  "seller": {
   "type": "extract",
   "found": 1.0,
   "value": "Tidewell Optics",
   "text": "Tidewell Optics",
   "start": 0,
   "end": 15
  }
 }
}
```

**You get**

- `found`: the probability that the text states the value at all. Look at this first.
- `value`: normalized. A number as plain decimal, a date as `2027-01-15`, a text with its blanks cleaned.
- `text`, `start`, `end`: the words as they stand, and where.
- `unit` and `ambiguous`, where they apply. `ambiguous` means the reading needed a guess; give a `locale` to avoid it.

**Know this:** one question gives one value. If the text states a field twice and differently, you get the likelier one.

## Span: mark every mention of these labels

**You give** `criteria`: labels, each with a short description or `null`. `instructions` and `threshold` are optional.

```json
{
 "model": "vllm-sr/mobius-1-flash",
 "state": "Tidewell Optics in Hamburg has sold 12 microscopes to Halden Instruments for 18,640 euros in all. They leave on 8 January and arrive by 15 January 2027. Ask Jana Voss about the papers: +49 40 66969 123, j.voss@example.org.",
 "questions": {
  "private": {
   "type": "span",
   "criteria": {"person": "A person's name", "phone": "A phone number", "email": "An e-mail address"}
  }
 }
}
```

```json
{
 "answers": {"private": {"type": "span", "noul": 0.999}},
 "spans": {
  "private": [
   {"label": "person", "text": "Jana Voss", "start": 157, "end": 166, "probability": 0.996},
   {"label": "phone", "text": "+49 40 66969 123", "start": 185, "end": 201, "probability": 0.998},
   {"label": "email", "text": "j.voss@example.org", "start": 203, "end": 221, "probability": 0.999}
  ]
 },
 "thresholds": {"private": 0.5}
}
```

**You get** every mention under `spans`, with its label and place, and how sure the model is that the text holds such a label at all. All mentions of one label show the same `probability`; it is no number for that exact place. In our test label and both ends were exact in 80 of 100 mentions. `noul` is the highest of them.

- `threshold` is the probability a label has to reach, one half without it. A lower one finds more, a higher one keeps only the labels the model is sure of.
- To redact, replace from the last span to the first, so that the places stay right.

## Verify: what in this answer has no support?

**You give** a state with two parts, and `roles` that say which part is the `context` and which is the `answer`. The question has no instructions.

```json
{
 "model": "vllm-sr/mobius-1-flash",
 "state": {
  "context": "The old Elbe Tunnel in Hamburg opened in 1911. It is 426 metres long and lies 24 metres below the surface. Four large lifts carry people and vehicles down to it.",
  "answer": "The tunnel opened in 1911 and is 426 metres long. Cars still pay a toll to use it."
 },
 "questions": {"backed": {"type": "verify"}},
 "roles": {"context": "context", "answer": "answer"}
}
```

```json
{
 "answers": {"backed": {"type": "verify", "noul": 0.01}},
 "spans": {
  "backed": [
   {
    "label": "unsupported",
    "text": "Cars still pay a toll to use it.",
    "start": 50,
    "end": 82,
    "key": "answer"
   }
  ]
 },
 "thresholds": {"backed": 0.5}
}
```

**You get**

- `spans`: the parts of the answer without support, with their place in it. Often that is a whole sentence, sometimes a few words of one. **This is what verify is for.**
- `noul`: the probability that the source backs the whole answer. If that is all you need, a yes/no question to the core does it just as well (0.877 against 0.868 in our test, F1): take verify when you want to see **which** sentences fail.

**The two never contradict each other.** If the answer counts as backed, nothing is marked. If it does not, something is, if need be the one most doubtful sentence. `threshold` moves the line between the two; without it the line is one half.

**"Not backed" does not mean "wrong".** Verify compares two texts. It does not know whether either is true.

## Relation: how are these two connected?

**You give** `head` and `tail`, as they stand in the text.

```json
{
 "model": "vllm-sr/mobius-1-flash",
 "state": "Tidewell Optics in Hamburg has sold 12 microscopes to Halden Instruments for 18,640 euros in all. They leave on 8 January and arrive by 15 January 2027. Ask Jana Voss about the papers: +49 40 66969 123, j.voss@example.org.",
 "questions": {
  "where": {"type": "relation", "head": "Tidewell Optics", "tail": "Hamburg"},
  "who": {"type": "relation", "head": "Jana Voss", "tail": "Halden Instruments"}
 }
}
```

```json
{
 "answers": {
  "where": {
   "type": "relation",
   "relation": "located_in_the_administrative_territorial_entity",
   "confidence": 0.639,
   "probabilities": {
    "located_in_the_administrative_territorial_entity": 0.642,
    "headquarters_location": 0.331,
    "none": 0.008,
    "...": "94 more"
   }
  },
  "who": {
   "type": "relation",
   "relation": "none",
   "confidence": 0.998,
   "probabilities": {"none": 0.998, "employer": 0.001, "country_of_citizenship": 0.0, "...": "94 more"}
  }
 }
}
```

**You get** one of 96 relations or `none`, and the probability of each. Some relations lie close together: a company in Hamburg is *located in* the city and may have its *headquarters* there. The probabilities add up to one, so the two share it: read the list, not only the first.

The list is in `extensions/relation/extension.json`; you cannot add to it. For a relation of your own, ask a yes/no question.

## Box: where in the picture is this?

**You give** the thing in words, on a request with one picture. On a request with one clip, `at` names the moment in seconds.

```json
{
 "model": "vllm-sr/mobius-1-flash",
 "state": {"picture": "<picture>"},
 "questions": {
  "what": {
   "type": "choice",
   "instructions": "What floats in the middle of the picture?",
   "criteria": {
    "spacecraft": "A satellite, a telescope or another craft in orbit",
    "aircraft": "An aircraft or a balloon in the air",
    "ship": "A ship at sea"
   }
  },
  "earth": {"type": "noul", "instructions": "Can the Earth be seen in the picture?"},
  "telescope": {"type": "box", "instructions": "The space telescope"}
 },
 "assets": {"<picture>": {"type": "image", "data_base64": "<the bytes of hubble.jpg in base64>"}}
}
```

```json
{
 "answers": {
  "what": {
   "type": "choice",
   "choice": "spacecraft",
   "confidence": 0.945,
   "probabilities": {"spacecraft": 0.963, "aircraft": 0.02, "ship": 0.017}
  },
  "earth": {"type": "noul", "noul": 0.963},
  "telescope": {"type": "box", "box": {"top": 0.223, "bottom": 0.65, "left": 0.399, "right": 0.79}, "confidence": 0.99}
 }
}
```

**You get** `box`: `top`, `bottom`, `left` and `right` as shares of the picture's height and width, from its upper left corner, and a `confidence`. There is always a box, also when the thing is not there. If you are not sure that it is, ask a yes/no question beside it.

On a clip the answer also says `time`, the moment that was read next to your `at`, and `visible`.

**A low `confidence` means it.** Treat such a box as a hint, not as a place.

## Track: follow this through the clip

**You give** the thing in words, on a request with one clip. `rate` is one (the default) or two moments a second.

```json
{
 "model": "vllm-sr/mobius-1-flash",
 "state": {"clip": "<clip>"},
 "questions": {
  "walks": {"type": "noul", "instructions": "Does an elk with antlers walk through the picture?"},
  "stag": {"type": "track", "instructions": "The elk with the antlers", "rate": 1},
  "moment": {"type": "box", "instructions": "The elk with the antlers", "at": 6.0}
 },
 "assets": {"<clip>": {"type": "video", "data_base64": "<the bytes of elk.mp4 in base64>"}}
}
```

```json
{
 "answers": {
  "walks": {"type": "noul", "noul": 0.985},
  "stag": {
   "type": "track",
   "track": [
    {"time": 0.25, "box": {"top": 0.182, "bottom": 0.547, "left": 0.027, "right": 0.101}, "confidence": 0.014, "visible": 0.072},
    {"time": 1.25, "box": {"top": 0.189, "bottom": 0.44, "left": 0.024, "right": 0.083}, "confidence": 0.018, "visible": 0.094},
    {"time": 2.25, "box": {"top": 0.092, "bottom": 0.733, "left": 0.01, "right": 0.234}, "confidence": 0.893, "visible": 0.921},
    "... 11 more"
   ]
  },
  "moment": {
   "type": "box",
   "box": {"top": 0.019, "bottom": 0.99, "left": 0.163, "right": 0.836},
   "confidence": 0.957,
   "time": 6.25,
   "visible": 0.998
  }
 }
}
```

**You get** a list, one entry a moment: `time` in seconds, `box`, `confidence`, and `visible`, the probability that the thing is in view. Where `visible` is low, ignore the box.

## What fails, and how

| You send | You get |
| --- | --- |
| a verify without `roles` for context and answer | that question fails, `message` says why |
| a box without a picture | that question fails with `box_needs_image` |
| a box on several pictures | that question fails with `box_target_ambiguous`; send one picture a request |
| a track without a clip | that question fails with `video_needed` |
| a type whose extension the package does not hold | that question fails with `type_unsupported`, `box_unsupported` or `track_unsupported` |
| extract, span, verify or relation on a request without text | that question fails, `message` says why |

All other questions of the request are answered.
