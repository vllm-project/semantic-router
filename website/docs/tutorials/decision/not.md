---
title: NOT Decisions
description: A NOT decision matches only when its child condition does not match. Use it to make an exclusion explicit in route policy.
---

# NOT Decisions

## Overview

A `NOT` decision matches only when its child condition does not match. Use it
to make an exclusion explicit in route policy.

## Key Advantages

- Makes negative policy explicit.
- Works well for safety gates and premium-route exclusions.
- Keeps exclusion logic in the route graph instead of hidden downstream.
- Makes audits easier because the denied signal is named directly.

## What Problem Does It Solve?

Some routes should only run when a known risk signal is absent. If that exclusion is implicit, reviewers have to infer it from downstream behavior.

`NOT` solves that by putting the exclusion directly in the route definition.

## When to Use

Use `NOT` when:

- known jailbreak or PII-bearing traffic must be excluded
- premium routes should stay away from unsafe inputs
- a conflicting signal must be absent before escalation

## Configuration

```yaml
recipes:
  - name: default
    decisions:
      - name: safe_only_route
        description: Match only when the known prompt-injection signal is absent.
        priority: 70
        rules:
          operator: NOT
          conditions:
            - type: jailbreak
              name: prompt_injection
        modelRefs:
          - model: qwen2.5:3b
            use_reasoning: false
```

Use `NOT` sparingly and keep the excluded signal explicit, otherwise the decision becomes hard to audit.

`NOT` reverses a known match; it does not turn an unavailable signal into a
negative result. `NOT Unknown` remains `Unknown`, and the root decision's
`rules.on_unknown` policy determines the outcome. Use `fail_request` when an
unresolved safety check must reject the request. A known negative prediction
still does not prove that content is safe; use trusted identity for access
control. See a complete example:
[`config/fragments/decision/not/exclude-jailbreak.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/decision/not/exclude-jailbreak.yaml).
