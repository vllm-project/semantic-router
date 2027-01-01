# Research Model Card

## Overview

Papers, experiments and ML engineering: a strong model designs experiments and judges results, a general model writes the code.

Experiment design and the reading of results over long papers go to a strong model, training and kernel code to a general one, and lookups to the fast or free level. A failed answer moves one step up, effort first.

## Model details

- **Entrypoint:** `vllm-sr/research`, also served as `vllm-sr/auto` when it is the configuration's only recipe.
- **Version:** 1.0.0.
- **Levels:** free, fast, general, strong, max; a recommendation style suggests models for each (Open Weights by default).
- **Decision model:** one System One call reads each user instruction (role, complexity, relation to the session, feedback on the last answer, pace); `vllm-sr/vela3.1-fast` by default on a CPU and `vllm-sr/d3-flash` on a GPU, and any decision model that runs there can take its place.
- **License:** Apache-2.0.

## Intended use

Research groups in AI, computer architecture, systems and HPC. One configuration serves every agent harness the Router reads, such as Claude Code, Codex, OpenCode, OpenClaw and Antigravity, and chat clients too.

## Routing behavior

The first matching route wins. Only a user's instruction gets a decision: a tool loop keeps the instruction's model, and a subagent is decided on its own task.

| Route | When | Where it goes |
| --- | --- | --- |
| `titles` | a harness's side call, such as a session title, at most 12K tokens, no picture | the free level, a fast model behind it |
| `housekeeping` | a compaction | the fast level, low effort |
| `escalate` | the user says the last answer was wrong | one step up the ladder |
| `faster` | the user asks for a faster answer | one step down the ladder |
| `another-approach` | the user wants another approach | the next model on the ladder |
| `deeper` | the user asks for more careful reasoning | one step up the ladder |
| `keep-satisfied` | the message opens by approving the last answer or asking to go on | the same model and effort |
| `escalate-reask` | the instruction asks the same again | one step up the ladder |
| `keep-clarify` | anything but work, the user asks for a clarification | the same model and effort |
| `keep` | the instruction goes on with the same task, the same kind of work as the last instruction | the same model and effort |
| `plan-hard` | a plan, hard | the strong level, high effort |
| `plan` | a plan | the strong level, high effort |
| `review-hard` | a review, hard | the strong level, high effort |
| `review` | a review | the strong level, high effort |
| `implement-hard` | work, hard | the strong level, low effort |
| `pictures-free` | a question, easy, at most 12K tokens, with a picture | the free level, a fast model behind it |
| `pictures` | with a picture | the style's vision models |
| `quick-free` | a question, easy, at most 12K tokens, no picture | the free level, a fast model behind it |
| `quick-medium` | a question, medium or hard | the general level, medium effort |
| `quick` | a question | the fast level, low effort |
| `implement` | anything else | the general level |

The ladder, cheapest step first. A slot names a level's model in the style: `strong` is the strong level's first choice, `strong.1` its second model.

| Step | Slot | Effort |
| --- | --- | --- |
| 1 | `free` | the model's own |
| 2 | `fast` | the model's own |
| 3 | `general` | high |
| 4 | `strong` | low |
| 5 | `strong` | high |
| 6 | `max` | high |
| 7 | `max.1` | high |
| 8 | `max.1` | xhigh |

Examples:

- Plan: "Design an ablation that separates the effect of KV-cache quantisation from attention sparsity on long-context accuracy."
- Implement: "Write the PyTorch training loop for a 125M-parameter GPT with mixed precision on one GPU."
- Review: "Compare speculative decoding and Medusa heads for latency at batch size 1, and when each one wins."
- Quick: "Give me the BibTeX entry for the original Transformer paper."

## Requirements

- Models for its levels, from any provider or endpoint. The recommendation styles name them: Open Weights (open models served by vLLM, the default), Closed Models (Anthropic, OpenAI and Google) and Hybrid AI (local models, the cloud for hard work).
- A decision model to read the instructions; `decision_model.default` in `recipe.yaml` names the one for a CPU and the one for a GPU.

## Data handling and safety

The decision model runs inside the Router and reads each instruction once. Requests go to the models you bind to each level; the Hybrid AI style recommends local models for the lower levels. Routing memory keeps labels, counts and hashes of a session, never what anyone wrote, and expires when the session goes idle.

## Quick start

```bash
vllm-sr serve --recipe research
```

The Dashboard opens on the recipe's setup: connect your models, keep or replace the recommended ones for each level, test them and activate. Then connect your agent, for example `vllm-sr connect claude-code --check`.

## Evaluation

`probes.yaml` holds one probe for each route. CI composes the recipe with its default style and runs them on CPU with d3-mini, the decision model they're written against, and validates the configuration of every supported style. They check the recipe's rules; another decision model, a default included, may read some of them differently.

## Limitations

- The decision model's readings choose the route; a smaller decision model reads them less reliably.
- Moves up and down need a session the Router can identify: the harnesses above, or a client that sends `x-session-id`.
- Quality, cost and data handling follow the models bound to each level.

## References

- [Connect an agent harness](https://vllm-sr.ai/docs/installation/agent-harness)
- [Session identification](https://vllm-sr.ai/docs/api/session-identification)
- [System One](https://vllm-sr.ai/docs/system-one/overview)
