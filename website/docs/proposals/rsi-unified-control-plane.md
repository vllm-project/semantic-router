---
title: "RSI Unified Control Plane"
description: Unified router self-improvement control plane that evolves recipes without hand-authored YAML.
created: 2026-12-10
status: Proposal
---

> **Status:** Proposal / Implementation in progress · **Issue:** [#8428](https://github.com/vllm-project/semantic-router/issues/8428)

## Summary

RSI (Router Self-Improvement) is a control plane that closes the loop around Semantic Router:

observe → diagnose → propose → evaluate (`vllm-sr benchmark` / recipe-lab) → promote/rollback.

Humans provide IntentSpec (providers, redlines, autonomy). RSI writes versioned `recipes[]`. The request path stays recipe-driven with Router Learning as the short loop.

## Non-goals

- LLM rewriting config on the hot path
- A new benchmark product (use `vllm-sr benchmark`)
- Ungated full-traffic promotion

## Code

- Orchestrator: `tools/recipe-lab/recipe_lab/rsi/`
- CLI facade: `vllm-sr rsi …`
- K100 harness: `tools/recipe-lab/examples/rsi-k100/`

See issue #8428 for the full design essay, architecture, and experiment protocol.
