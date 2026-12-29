---
title: Evidence first, answer last
sidebar_label: Evidence first, answer last
description: How the order, the names and the shape of a request's parts change what MOBIUS-1 Flash answers.
---

# Evidence first, answer last

A request's state can be a plain text, or an object with named parts. The model reads the parts in the order in which you send them. That order is part of the input.

## Put what is judged last

For a verify, send the source first and the answer after it:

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

Both orders work, and in our tests they came out level. The numbers we publish use evidence first, because that is how people send it.

What matters more is that you **stay with one order**. If you tuned a threshold with one, keep it.

The same goes for core questions about a rule and a case: rule first, case last.

```json
{
 "model": "vllm-sr/mobius-1-flash",
 "state": {
  "rules": "Visitors may take photographs in the permanent collection. In special exhibitions photography is not allowed. Journalists with a press badge may take photographs everywhere. Flash is never allowed.",
  "case": "A journalist with a press badge takes a picture in the special exhibition, without flash."
 },
 "questions": {
  "allowed": {"type": "noul", "instructions": "Do the rules allow this picture?"},
  "decides": {
   "type": "choice",
   "instructions": "Which rule decides the case?",
   "criteria": {
    "collection": "Photographs in the permanent collection",
    "exhibition": "No photographs in special exhibitions",
    "press": "Journalists with a press badge",
    "flash": "No flash"
   }
  }
 }
}
```

```json
{
 "answers": {
  "allowed": {"type": "noul", "noul": 0.99},
  "decides": {
   "type": "choice",
   "choice": "press",
   "confidence": 0.928,
   "probabilities": {"collection": 0.006, "exhibition": 0.021, "press": 0.946, "flash": 0.027}
  }
 }
}
```

Turn the case, and the answer turns with it:

```json
{
 "model": "vllm-sr/mobius-1-flash",
 "state": {
  "rules": "Visitors may take photographs in the permanent collection. In special exhibitions photography is not allowed. Journalists with a press badge may take photographs everywhere. Flash is never allowed.",
  "case": "A visitor takes a picture in the special exhibition, without flash."
 },
 "questions": {
  "allowed": {"type": "noul", "instructions": "Do the rules allow this picture?"},
  "decides": {
   "type": "choice",
   "instructions": "Which rule decides the case?",
   "criteria": {
    "collection": "Photographs in the permanent collection",
    "exhibition": "No photographs in special exhibitions",
    "press": "Journalists with a press badge",
    "flash": "No flash"
   }
  }
 }
}
```

```json
{
 "answers": {
  "allowed": {"type": "noul", "noul": 0.006},
  "decides": {
   "type": "choice",
   "choice": "exhibition",
   "confidence": 0.973,
   "probabilities": {"collection": 0.005, "exhibition": 0.98, "press": 0.005, "flash": 0.01}
  }
 }
}
```

:::tip JSON keeps the order only if your tools do
Some libraries sort the keys of an object when they write it. In Python, `json.dumps(body)` keeps your order and `sort_keys=True` does not.
:::

## Call the parts what you like

`roles` says what each part is. The names are yours:

```json
{
 "model": "vllm-sr/mobius-1-flash",
 "state": {
  "source": "The old Elbe Tunnel in Hamburg opened in 1911. It is 426 metres long and lies 24 metres below the surface. Four large lifts carry people and vehicles down to it.",
  "reply": "The tunnel opened in 1911 and is 426 metres long. Cars still pay a toll to use it."
 },
 "questions": {"backed": {"type": "verify"}},
 "roles": {"source": "context", "reply": "answer"}
}
```

Other names cost nothing in our tests. Without `roles` a verify fails, because nothing says which part is the answer.

## A text inside an object

Extract, span and relation read an object just as well as a plain text. Places then count **inside your own string**, and `key` names the part:

```json
{
 "model": "vllm-sr/mobius-1-flash",
 "state": {
  "note": "please check",
  "mail": "Tidewell Optics in Hamburg has sold 12 microscopes to Halden Instruments for 18,640 euros in all. They leave on 8 January and arrive by 15 January 2027. Ask Jana Voss about the papers: +49 40 66969 123, j.voss@example.org."
 },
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
   {"label": "person", "text": "Jana Voss", "start": 157, "end": 166, "key": "mail", "probability": 0.996},
   {
    "label": "phone",
    "text": "+49 40 66969 123",
    "start": 185,
    "end": 201,
    "key": "mail",
    "probability": 0.999
   },
   {
    "label": "email",
    "text": "j.voss@example.org",
    "start": 203,
    "end": 221,
    "key": "mail",
    "probability": 0.999
   }
  ]
 },
 "thresholds": {"private": 0.5}
}
```

So `state["mail"][start:end]` gives the marked words. A mention never runs from one part into the next, and never begins inside an escape such as `\n`.

To let a question read one part only, name it with `over`: `{"type": "span", "criteria": {...}, "over": "mail"}`.

## A core question beside a verify

They can stand in one request. The core question reads the whole state, the verify reads its two parts:

```json
{
 "model": "vllm-sr/mobius-1-flash",
 "state": {
  "context": "The old Elbe Tunnel in Hamburg opened in 1911. It is 426 metres long and lies 24 metres below the surface. Four large lifts carry people and vehicles down to it.",
  "answer": "The tunnel opened in 1911 and is 426 metres long. Cars still pay a toll to use it."
 },
 "questions": {
  "topic": {
   "type": "choice",
   "instructions": "What is the text about?",
   "criteria": {"building": null, "person": null, "event": null}
  },
  "backed": {"type": "verify"}
 },
 "roles": {"context": "context", "answer": "answer"}
}
```

```json
{
 "answers": {
  "topic": {
   "type": "choice",
   "choice": "building",
   "confidence": 0.948,
   "probabilities": {"building": 0.966, "person": 0.013, "event": 0.021}
  },
  "backed": {"type": "verify", "noul": 0.014}
 },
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
