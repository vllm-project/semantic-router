---
title: System Prompt
description: system_prompt is a route-local plugin for inserting or modifying the system prompt on matched traffic.
---

# System Prompt

## Overview

`system_prompt` is a route-local plugin for inserting or modifying the system prompt on matched traffic.

## Key Advantages

- Keeps instruction shaping local to the route.
- Makes prompt mode explicit instead of hiding it in application code.
- Works well for expert, persona, or workflow-specific routes.

## What Problem Does It Solve?

Some routes need a different instruction layer than the router default. `system_prompt` lets those routes attach the extra prompt context without affecting unrelated traffic.

## When to Use

- one route needs an expert or persona-specific instruction layer
- prompt insertion should happen after the decision matches
- prompt policy should stay visible in the route config

## Configuration

Add the plugin under `recipes[].decisions[].plugins`:

```yaml
plugins:
  - type: system_prompt
    configuration:
      enabled: true
      mode: insert
      system_prompt: You are a domain expert. Answer precisely and state tradeoffs.
```

`mode: insert` (the default) puts this prompt before the caller's system
prompt. `mode: replace` drops every system and developer instruction the
caller sent, including the Responses `instructions` field and the system
and developer messages later in the conversation, and sends this prompt in
their place, followed by any context a `context` plugin injected into the
system prompt. A system message that also sets per-message
`output_config.effort` keeps that effort in its place without its text. Any
other mode fails at load, and `vllm-sr config migrate` writes it as
`replace`. Such a mode replaced only the caller's first system message, so
after the rewrite the caller's other system and developer instructions are
dropped as well.

### A prompt per model

A decision with several `modelRefs` gives all of them the plugin's prompt. A
model ref can set its own `system_prompt` block, with the plugin's fields:

```yaml
decisions:
  - name: coding
    modelRefs:
      - model: qwen3-coder
        system_prompt:
          system_prompt: Answer with a unified diff only.
      - model: general-llm
    plugins:
      - type: system_prompt
        configuration:
          system_prompt: You are a coding assistant. Explain the fix briefly.
```

The block is the last layer of the plugin, after `global.plugins`, the
recipe's and the decision's: when the Router dispatches the request to that
model, its fields are merged over the decision's effective plugin, field by
field. Here a request sent to `qwen3-coder` carries only the diff-only
prompt, and one sent to `general-llm` carries the decision's. A block with
only `enabled: false` sends that model no Router prompt, and one with only
`mode` changes how the decision's prompt is applied for that model.

The model's own prompt also applies when it serves the request as a
cross-model fallback candidate, as the alternate the context-window budget
picks, and on a Looper call, and context-window estimates count it. A
fallback request keeps the context the `context` plugin added. Since
`replace` drops the client's instructions and a fallback cannot bring them
back, a decision where one model's prompt replaces needs the decision's
plugin and every model's prompt to replace; mixing them fails at load. Two
model refs the Router dispatches as the same candidate (the same
`lora_name`, or the same model without one) must give it the same prompt, a
block must set at least one field, and `candidateIterations` models take
none. The Kubernetes CRD does not carry a model's prompt yet.

In the DSL, a `ROUTE`'s `MODEL` takes the block as the options
`system_prompt`, `system_prompt_mode` and `system_prompt_enabled`:

```text
MODEL "qwen3-coder" (system_prompt = "Answer with a unified diff only."), "general-llm"
```

With `x-vsr-debug`, the `system_prompt` member of `x-vsr-trace` carries
`source=model_ref` when the prompt came from the model ref, and the
`system_prompt` tracing span records the same `system_prompt.source`.

The inserted text is sent to the selected model and can change cache identity
and model behavior. Keep secrets and untrusted caller text out of it. See a
complete example:
[`config/fragments/plugin/system-prompt/expert.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/plugin/system-prompt/expert.yaml).
