---
title: Pictures, PDFs and clips
sidebar_label: Pictures, PDFs and clips
description: How MOBIUS-1 Flash reads pictures, PDF pages and video, what they cost, and how to ask about them.
---

# Pictures, PDFs and clips

Media go into `assets`, each under a reference of your choice. Where the reference stands in the state, there the model sees the medium.

```json
{
  "model": "vllm-sr/mobius-1-flash",
  "state": {"picture": "<shelf>"},
  "assets": {"<shelf>": {"type": "image", "data_base64": "iVBORw0KGgo..."}},
  "questions": {"empty": {"type": "noul", "instructions": "Is any shelf in the picture empty?"}}
}
```

| | Formats | Read as | Limit |
| --- | --- | --- | --- |
| `image` | PNG, JPEG, WebP, GIF, BMP | one picture, turned upright | 64 pictures, pages and frames a request |
| `pdf` | PDF | every page as a picture, and its text | 50 pages a request |
| `video` | MP4, WebM, MOV, MKV, MPEG-TS | frames | 600 seconds |

Each file may have up to 32 MiB.

## Pictures

Every picture is read at about 1.6 million pixels. Larger ones are made smaller, **smaller ones are enlarged**, because small things in a small picture would otherwise fall into one or two tokens. More boxes are right that way: 0.87 of them instead of 0.77.

It has a price: a picture of 640 by 480 pixels takes about 1,600 tokens instead of 300. Send only the pictures a question needs. If a rough look is enough, lower the size for the whole request:

```json
{"options": {"max_image_pixels": 400000}}
```

It takes 3,136 to 1,638,400 pixels; below 65,536 this model reads a picture at 65,536 all the same. The answers change with it, and small things are the first to go.

| One picture, FP8 on one MI325X | ms |
| --- | ---: |
| one question | 138 |
| one question and a box | 166 |

```json
{
 "model": "vllm-sr/mobius-1-flash",
 "state": {"chart": "<chart>"},
 "questions": {
  "most": {
   "type": "choice",
   "instructions": "Which month has the most visitors?",
   "criteria": {"Jan": null, "Feb": null, "Mar": null, "Apr": null, "May": null, "Jun": null}
  },
  "fell": {"type": "noul", "instructions": "Are there fewer visitors in April than in March?"},
  "bar": {"type": "box", "instructions": "The orange bar"}
 },
 "assets": {"<chart>": {"type": "image", "data_base64": "<the bytes of chart.png in base64>"}}
}
```

```json
{
 "answers": {
  "most": {
   "type": "choice",
   "choice": "May",
   "confidence": 0.927,
   "probabilities": {"Jan": 0.013, "Feb": 0.012, "Mar": 0.012, "Apr": 0.011, "May": 0.939, "Jun": 0.012}
  },
  "fell": {"type": "noul", "noul": 0.977},
  "bar": {"type": "box", "box": {"top": 0.274, "bottom": 0.818, "left": 0.686, "right": 0.787}, "confidence": 0.805}
 }
}
```

**Small things.** The smaller a thing is in the picture, the more often its box is wrong, above all under a quarter of a percent of the picture. A closer picture helps.

**What to expect.** It answers 73.6% of the questions of MMStar and 88.6% of those of POPE. For pictures as your main work, compare it with [MOBIUS-1 (30B)](./mobius-1) on your own cases.

## PDFs

Pages are read as pictures, and their text layer stands in the state. Extract, span, verify and relation read that text. An answer names the `page` and the `box` its words cover on it.

```json
{
 "model": "vllm-sr/mobius-1-flash",
 "state": {"invoice": "<invoice>"},
 "questions": {
  "total": {"type": "extract", "instructions": "The total amount due", "value": "number"},
  "late": {"type": "noul", "instructions": "Is the payment due before the delivery?"}
 },
 "assets": {"<invoice>": {"type": "pdf", "data_base64": "<the bytes of invoice.pdf in base64>"}}
}
```

```json
{
 "answers": {
  "total": {
   "type": "extract",
   "found": 1.0,
   "value": "18640.00",
   "text": "18,640.00 EUR",
   "start": 199,
   "end": 212,
   "asset": "<invoice>",
   "page": 1,
   "box": {"top": 0.317, "bottom": 0.33, "left": 0.382, "right": 0.529}
  },
  "late": {"type": "noul", "noul": 0.991}
 }
}
```

- `"read": "text"` leaves the pictures of the pages out. For long contracts that saves most of the tokens.
- `"pages": [1, 3]` reads only these pages.
- There is no text recognition. A scan has no text layer, so text questions find nothing in it. Core questions still see the page.

We have checked that this path works. We have not measured its accuracy for this model.

## Clips

Core questions see a clip as up to 32 frames, two a second or spread over a longer clip. `track` follows one thing you describe, and `box` with `at` finds it at one moment. In the clip below an elk with antlers walks past six others.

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

- A track on 16 seconds takes 354 ms, four tracks on the same clip 401 ms. So ask for everything you want to follow in one request.
- `rate` two reads twice as many frames and takes longer. Use it when things move fast.
- Track has been measured on clips of up to a minute. A frame is read at no more than about 448 by 448 pixels, so small things far away get lost.
- `visible` tells you when the thing is out of the picture. The box of such a moment means nothing.
