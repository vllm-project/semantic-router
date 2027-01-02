---
title: "Configuration Self-Evolution (RSI)"
sidebar_label: "Self-Evolution (RSI)"
description: Automatically evolve Semantic Router recipes under quality, cost, and latency constraints using pluggable decision models and STAGE-BO.
---

# Configuration Self-Evolution (RSI)

## Overview

Router Self-Improvement (RSI) has three planes. Routing RSI continuously evolves
`recipes[]`. System RSI and Model RSI run episodic campaigns against router
source and the signal-model adapter. `vllm-sr rsi` is the campaign kernel:
agents propose, the kernel measures and accepts or restores.

Routing RSI is a closed-loop control plane that continuously evolves your Semantic Router `recipes[]` without hand-editing thresholds or per-domain rules:

```text
observe (replay & feedback) -> diagnose -> propose (Decision Model + STAGE-BO) -> statistical gate -> promote / rollback
```

## What Problem Does It Solve?

Production routing recipes often grow to thousands of lines across domains, signals, complexity tiers, and model ladders. Hand-tuning those thresholds and `modelRefs` does not keep up when model prices, latency profiles, or traffic mixes drift. RSI automates recipe evolution under explicit quality, cost, latency, and error-rate guardrails while preserving user-locked routes (`redlines.never_change`).

## When to Use

- Use RSI when serving multiple candidate models and you want automated Pareto optimization across quality, token cost, and P95 latency.
- Use `shadow` or `propose` mode first to validate candidates on replay logs before enabling `canary` or `auto` closed-loop promotion.
- Skip or pause RSI when routing is strictly static and fixed to a single model.

## Two-Layer Search Algorithm (`stage_bo`)

RSI uses a single unified search algorithm (`stage_bo`) combining two complementary layers:

1. **Structural Semantic Layer (Pluggable `DecisionClient`)**: Reads per-domain quality, cost, P95 latency, and traffic share to choose structural edits (`keep_static`, `cascade`, `split_complexity`, `drop_to_default`), primary models, and fallback models.
2. **Continuous Refinement Layer (Multi-Constraint STAGE-BO)**: Extracts the active continuous subspace (default `multi_factor` weights, domain signal `gte` thresholds, cascade acceptance gates, complexity cutoffs) and optimizes it under hard SLO constraints with paired statistical gating. If optional `STAGE_BO_SRC` / BoTorch dependencies are absent, RSI automatically falls back to local trust-region refinement.

## Configuration

Choose one of four presets and optional hard caps—no manual recipe editing required:

| Preset | Objective | Typical Use Case |
| --- | --- | --- |
| `cost_saver` | Minimize cost while maintaining quality floor | High-volume workloads with strict unit economics |
| `balanced` | Pareto-optimize quality and cost together | General-purpose default |
| `quality_first` | Maximize quality within optional cost/latency caps | Reasoning, code, and accuracy-critical traffic |
| `latency_first` | Minimize P95 latency while keeping quality floor | Interactive / real-time applications |

Supported hard constraints in `IntentSpec`:

- `constraints.quality.min_quality` (e.g. `0.78`)
- `constraints.cost.max_cost_per_1k` (USD per 1,000 requests, e.g. `4.0`)
- `constraints.latency.max_p95_ms` (milliseconds, e.g. `1500`)
- `constraints.reliability.max_error_rate` (default `0.02`)

## Pluggable Decision Models

The semantic layer depends only on the `DecisionClient` interface (`ask(state, questions) -> answers`) and supports swapping the decision model via `runtime_bindings.decision_backend`:

| Backend | Description | Configuration |
| --- | --- | --- |
| `auto` | Use the live router's System One decision model | `router_url`, optional `decision_model` |
| `local_systemone` | Any local System One model: Vela, MOBIUS, d3, or a later family | `decision_url` or `router_url`, `decision_model` |
| `hosted_d3` | Hosted System One `vllm-sr/d3-flash` | `VLLM_SR_API_KEY` (or `VLLM_SR_API_KEY_FILE`) |
| `local_d3` | Local d3 package server that expects the package question format | `d3_local_url: http://127.0.0.1:8765/v1/systemone` |
| `router_llm` | Reuse the router's own chat model (`vllm-sr/rsi-internal` or any alias) | `decision_backend: router_llm`, optional `decision_model` |
| `openai_chat` | Any OpenAI-compatible `/v1/chat/completions` endpoint (Qwen, DeepSeek, GPT, etc.) | `decision_backend: openai_chat`, `decision_url`, `decision_model` |
| `none` | Skip semantic structure calls and run STAGE-BO continuous tuning only | `decision_backend: none` |

## Quick Start (CLI)

```bash
# 1. Initialize an IntentSpec with a preset and optional hard caps
python -m recipe_lab.rsi.cli init \
  --output .vllm-sr/rsi/intent.yaml \
  --preset balanced \
  --min-quality 0.78 \
  --max-cost-per-1k 4.0 \
  --max-p95-ms 1500 \
  --decision-backend auto \
  --autonomy shadow

# 2. Run one offline/live evaluation round (auto-bootstraps V0)
python -m recipe_lab.rsi.cli autotune \
  --intent .vllm-sr/rsi/intent.yaml \
  --workdir .vllm-sr/rsi \
  --rounds 1

# 3. Start the continuous live loop (shadow -> canary -> auto)
python -m recipe_lab.rsi.cli autotune \
  --intent .vllm-sr/rsi/intent.yaml \
  --workdir .vllm-sr/rsi \
  --every 300 \
  --forever

# 4. Roll back to the previous active version at any time
python -m recipe_lab.rsi.cli rollback \
  --intent .vllm-sr/rsi/intent.yaml \
  --workdir .vllm-sr/rsi
```

## Quick Start (Dashboard)

Open the **Self-Evolution** page (`/routing/self-evolution`, or `/self-evolution`) in the Semantic Router Dashboard to manage RSI visually:

1. Pick a strategy preset (`cost_saver`, `balanced`, `quality_first`, or `latency_first`) and set optional hard constraints.
2. Choose the autonomy mode (`shadow`, `canary`, or `auto`) and decision model backend (`auto`, `local_systemone`, `hosted_d3`, `local_d3`, `router_llm`, `openai_chat`, or `none`).
3. Save the intent, run a single validation round (**Run Once**), start/stop the continuous background loop, or roll back to the previous config version.
4. Inspect the append-only evolution ledger (verdicts, promotions, quality, cost, and P95 latency per round).

### Dashboard Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `DASHBOARD_RSI_WORKDIR` | `<config_dir>/rsi` | Persistent directory storing `intent.yaml`, version snapshots, and `ledger.jsonl` |
| `DASHBOARD_RSI_PYTHON` | `python3` | Python interpreter with `recipe_lab` installed |
| `DASHBOARD_RSI_RECIPE_LAB_DIR` | auto-detected `tools/recipe-lab` | Optional path added to `PYTHONPATH` when invoking `recipe_lab.rsi.cli` |

## Inner System and Model campaigns

When recipe search plateaus, keep the same IntentSpec constraints and open an
inner campaign. The kernel never imports recipe-lab:

```bash
vllm-sr rsi ceiling --ledger .vllm-sr/rsi/ledger.jsonl
vllm-sr rsi init --output intent.yaml --layer system --backend native \
  --profile quick --manifest .rsi/measure.plan.json --metric latency_p50_s
```

Use `--layer model` when the ceiling receipt recommends Model RSI. After
`vllm-sr rsi final`, resume Routing RSI on the new incumbent. See
`src/vllm-sr/cli/rsi/AGENT.md`.
