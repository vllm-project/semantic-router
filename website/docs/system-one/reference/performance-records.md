---
title: Performance records
sidebar_label: Performance records
description: The measured figures behind System One's performance guidance - calls per request stage, timeouts and budgets, view and window settings, validated input lengths, and observed latencies.
---

# Performance records

The numbers behind [Performance and cost](../deploy/performance.md), kept
together here so that page stays guidance.

## Calls per request

| Stage | Calls | Asked when |
| --- | --- | --- |
| Request signals | One per deployment, with every question about every state in it | A decision, projection or request plugin reads a rule |
| `systemone` selector | One | The matched decision uses the selector |
| Judges (`same_request`, `relevance`, `tool_need` + `tool_rank`) | One per feature, with one entry per judged candidate | The feature runs and has candidates |
| `masking` | One, for the text the request stage did not already answer | The decision masks |
| Response signals | One per deployment | A `response_guard` rule reads them |
| `escalate` checks | One per judged answer | `accept.systemone` or `accept.refusal` |

## Budgets and deadlines

| Setting | Bounds |
| --- | --- |
| A rule's or judge's `timeout_ms` | Its answer, up to 60,000 ms; else the deployment's, else 1,000 ms |
| A deployment's `timeout_ms` | One attempt of a call to an attached or remote deployment, and each failover attempt on a worker the Router starts |
| `global.model_catalog.signal_timeout_ms` | All of a request's signals; 0 (the default) derives it from the request's own deadline |
| An executor's `budget` | `escalate`'s deadline and calls, its `answer_check` calls included in the deadline |

## Views and windows

| Setting | Default | Bounds |
| --- | --- | --- |
| `routing_view.max_tokens` | 8,192; 1,024 for `provider: systemone` | 256 to 1,048,576 |
| `routing_view.head_share` | 0.25 | 0 to 1 |
| `scan_window.tokens` | 8,192; 4,096 for `provider: systemone` | 256 to 1,048,576 |
| `scan_window.overlap` | 512; 256 for `provider: systemone` | 0 to less than half a window |
| `scan_window.max_parallel` | 4 | 1 to 64 |
| `scan_window.max_tokens` | the model's validated length less 1,024 | `scan_window.tokens` to 1,048,576 |
| `scan_window.reread_margin` | 3 (log-odds below the rule's threshold) | 0 to 20 (0 reads no window again) |

## Validated input lengths

| Model | Validated length per question | Maximum |
| --- | --- | --- |
| vela3-fast | 32,768 tokens; its own 8,192-token windows for router and span questions | 32,768 |
| vela3-lite, -mini, -flash | 262,144 tokens; 32,768 per span target | 262,144 |
| vela3-turbo, d3-turbo | 32,768 tokens | 262,144 with long context |
| d3-ultra | 131,072 tokens | 262,144 with long context |

## Observed latencies

- On one deployment, with 2,048-token windows four at a time, a fresh
  80K-token turn took about 5.5 s to route and a 300K-token turn about 20 s;
  the same turn read again on that Router took about 1 s.
- One decision model was measured at about 0.9 s for a short state and 3.7 s
  for a 1,700-token view of logs, which is why a `provider: systemone` view
  defaults to 1,024 tokens.
