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

Humans provide IntentSpec (providers, redlines, autonomy). Three planes share one campaign kernel:

- **Routing RSI** continuously evolves `recipes[]` in recipe-lab.
- **System RSI** runs episodic router-source campaigns.
- **Model RSI** runs episodic signal-adapter campaigns.

`vllm-sr rsi` freezes, measures, accepts, and restores. Codex, InferRSI, or a human proposes. The request path stays recipe-driven with Router Learning as the short loop. One campaign mutates one layer.

## Non-goals

- LLM rewriting config on the hot path
- A new benchmark product (use `vllm-sr benchmark`)
- Ungated full-traffic promotion

## Code & Docs

- Orchestrator & unified `stage_bo` search: `tools/recipe-lab/recipe_lab/rsi/`
- Pluggable decision backends (`auto`, `local_systemone`, `hosted_d3`, `local_d3`, `router_llm`, `openai_chat`, `none`): `tools/recipe-lab/recipe_lab/rsi/d3/client.py`
- Recipe-lab CLI: `python -m recipe_lab.rsi.cli …`
- Agent project RSI: `vllm-sr rsi …` (see `src/vllm-sr/cli/rsi/AGENT.md`)
- Dashboard control plane: `/self-evolution` (`dashboard/backend/handlers/rsi.go`, `dashboard/frontend/src/pages/SelfEvolutionPage.tsx`)
- User guide: [Configuration Self-Evolution (RSI)](../tutorials/learning/self-evolution.md)
- Live harness: `tools/recipe-lab/examples/rsi-live/`

See issue [#8428](https://github.com/vllm-project/semantic-router/issues/8428) for the full design essay, architecture, and experiment protocol.
