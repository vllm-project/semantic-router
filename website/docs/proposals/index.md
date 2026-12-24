---
title: Proposals
description: Design proposals, proof-of-concept explorations, implementation records, and architectural decisions for vLLM Semantic Router.
---

This collection records ideas and design decisions that need more context than a
feature guide. The status on each page distinguishes proposed work from experiments,
implemented contracts, and decisions that intentionally limit the product scope.

## Routing & Selection

How the router understands requests, bounds model choice, and improves selection
without taking over serving-layer scheduling.

| Proposal | Created | Status | Scope |
| --- | --- | --- | --- |
| [Decision Model as the First-Class Model](./decision-model-first-class) | 2026-11-05 | Implemented | One family of decision models answers every routing judgment through System One, with signals, algorithms, plugins, configuration v0.5 and response headers rebuilt around it ([#5886](https://github.com/vllm-project/semantic-router/pull/5886)). |
| [Decision Ranking Semantics](./decision-ranking-semantics) | 2026-09-01 | Proposal | Tier, priority, and comparable-confidence ordering for decision selection. |
| [Routing Scope: Per-Query and Capacity-Aware Routing](./batch-and-capacity-aware-routing) | 2026-07-14 | Decision record | Keeps semantic routing per-query and capacity handling in the serving layer. |
| [Router Learning](./router-learning-memory-and-adaptations) | 2026-06-20 | Implemented | Online adaptation, route protection, and offline recipe improvement. |
| [RSI Unified Control Plane](./rsi-unified-control-plane) | 2026-12-10 | Proposal | Self-evolving recipe control plane (observe→diagnose→propose→evaluate→promote) without hand-authored YAML ([#8428](https://github.com/vllm-project/semantic-router/issues/8428)). |
| [Success-Constrained Model Selection](./success-constrained-selection) | 2026-09-04 | Proposal | Calibrated success estimates and lifecycle-cost selection under Router Learning ([#3412](https://github.com/vllm-project/semantic-router/issues/3412)). |
| [Per-Request Strategy Routing with CONCUR](./concur-strategy-routing) | 2026-11-16 | Proposal | Per-request success and output-length estimates from the decision model for each model and reasoning-effort candidate, read by `multi_factor` as an opt-in utility objective and per-request cost ceiling ([#6772](https://github.com/vllm-project/semantic-router/issues/6772)). |
| [Prompt Classification Routing](./prompt-classification-routing) | 2025-10-08 | Proposal | Keyword, regex, embedding, and classifier signal fusion. |

## Workflows, Memory & Tools

Multi-step execution and contextual capabilities that coordinate models, retrieval,
memory, and tools around a routed request.

| Proposal | Created | Status | Scope |
| --- | --- | --- | --- |
| [Router Flow Workflows](./router-flow-workflows) | 2026-06-30 | Implemented | Bounded static and dynamic multi-model workflows. |
| [Agent-Aware Router Contracts](./agent-based-routing) | 2026-08-29 | Proposal | Bounded agentic facts and external-runtime handoff at Router seams ([Epic #2994](https://github.com/vllm-project/semantic-router/issues/2994)). |
| [Coding Agents Through the Router](./coding-agents) | 2026-10-21 | Proposal | Harness compatibility, run-level control, cache-aware placement, and outcome-driven model choice for coding agents ([Epic #5378](https://github.com/vllm-project/semantic-router/issues/5378)). |
| [Deliberation Algorithms](./deliberation-algorithms) | 2026-06-17 | Proposal | Grounding-aware multi-model synthesis. |
| [Agentic Memory](./agentic-memory) | 2026-02-09 | Proof of concept | Cross-session memory retrieval and persistence. |
| [OpenAI RAG Integration](./agentic-rag) | 2026-01-23 | Implemented | Retrieval through OpenAI Files and Vector Stores. |
| [Advanced Tool Filtering](./advanced-tool-filtering) | 2026-01-14 | Superseded | Explainable filtering and reranking of tool candidates. |

## Safety & Resilience

Failure, eligibility, and response-quality boundaries that keep routing behavior
explicit when a model cannot or should not handle a request.

| Proposal | Created | Status | Scope |
| --- | --- | --- | --- |
| [Model Execution Fallback](./model-execution-fallback) | 2026-08-10 | Implemented | Safe ownership boundary for cross-model fallback. |
| [PRISM](./Prism-153key) | 2026-03-20 | Proposal | Model qualification and legitimacy checks. |
| [TruthLens](./hallucination-mitigation-milestone) | 2025-12-02 | Proposal | Gateway-level hallucination detection and mitigation. |

## Evaluation & Quality

Versioned contracts for evaluating published model identities and publishing
reproducible scorecards.

| Proposal | Created | Status | Scope |
| --- | --- | --- | --- |
| [MoM First-Class Evaluation](./mom-first-class-evaluation) | 2026-08-28 | Proposal | End-to-end MoM evaluation design, artifact placement, and delivery plan ([#3038](https://github.com/vllm-project/semantic-router/issues/3038)). |

## Configuration & Protocols

Shared contracts for authoring router behavior and reaching the routing engine from
different client and transport protocols.

| Proposal | Created | Status | Scope |
| --- | --- | --- | --- |
| [Open Intelligence Index 1.0 and Unified Model Arena](./open-intelligence-index-and-model-arena) | 2026-09-09 | Implemented | Defines the six open core benchmarks, complete-case index, physical/virtual ranking, operator evidence, routing objectives, and benchmark-version migration. |
| [Unified Model Catalog and Evaluation Index](./unified-model-catalog-and-evaluation-index) | 2026-09-04 | Implemented | Unifies provider, protocol, model, reasoning, presentation, Day-0, and benchmark-comparison metadata. |
| [Standalone Mode](./standalone-mode) | 2026-10-06 | Implemented | The Router serves the OpenAI-compatible API and proxies to backends itself, with one routing core for standalone and extproc modes ([#4623](https://github.com/vllm-project/semantic-router/issues/4623)). |
| [Unified Config Contract v0.3](./unified-config-contract-v0-3) | 2026-03-17 | Implemented | One configuration contract across authoring and deployment surfaces. |
| [Multi-Protocol Adapter Architecture](./multi-protocol-adaptor) | 2026-02-18 | Implemented | Protocol-independent access to the routing engine. |
| [System One API Schemas](./system-one-api-schemas) | 2026-11-11 | Implemented | Versioned schemas (`systemone/0.2`, `vllm-sr/5.0`, `vllm-sr/4.0`) for every decision-model API, one API registry for listeners and upstreams, and one codec layer through a schema-neutral IR ([#6143](https://github.com/vllm-project/semantic-router/issues/6143)). |
| [Standalone HTTP Gateway](./standalone-http-gateway) | 2026-08-31 | Superseded | A separate gateway binary linking the router packages; superseded by [Standalone Mode](./standalone-mode). |

## Serving Integrations

Layering contracts that connect semantic model choice to infrastructure-owned model
serving, replica selection, and execution.

| Proposal | Created | Status | Scope |
| --- | --- | --- | --- |
| [vLLM Production Stack Integration](./production-stack-integration) | 2025-10-13 | Proposal | Layered semantic and infrastructure routing. |
| [NVIDIA Dynamo Integration](./nvidia-dynamo-integration) | 2025-10-09 | Proposal | Semantic routing above Dynamo's worker-level routing. |

## Dashboard & Operator Experience

How operators set up, change, and observe the router through the Dashboard.

| Proposal | Created | Status | Scope |
| --- | --- | --- | --- |
| [Dashboard UX and Design System](./dashboard-ux-redesign) | 2026-11-17 | Proposal | One-click sidebar navigation, a token-based light and dark design system, and shared page patterns for every Dashboard page; old routes redirect and backend contracts stay unchanged. |

Statuses describe the document's current role:

- **Proposal**: a design that is not presented as fully shipped.
- **Proof of concept**: an experiment with explicit production limitations.
- **Implemented**: a contract represented in the current repository.
- **Decision record**: an architectural choice, including work intentionally kept
  outside the router.
- **Superseded**: replaced by a later proposal, kept for its history and analysis.
