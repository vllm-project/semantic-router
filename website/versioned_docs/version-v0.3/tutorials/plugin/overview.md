# Plugin

## Overview

Use plugins when a matched decision needs extra route-local behavior after model selection.

In canonical v0.3 YAML, plugins live under `routing.decisions[].plugins`.

## Key Advantages

- Keeps route-local behavior attached to the route that needs it.
- Avoids pushing all behavior into `global:` defaults.
- Lets one route opt into caching, mutation, retrieval, or safety controls without affecting others.
- Maps directly to the fragment tree under `config/fragments/plugin/`, with one tutorial page per plugin or plugin bundle.

## What Problem Does It Solve?

Not every route needs the same post-selection behavior. Some need semantic cache, some need system-prompt mutation, some need route-local safety enforcement.

Plugins solve that by making route-local processing explicit instead of overloading global runtime settings.

## When to Use

Use `plugin/` when:

- only one route or route family needs extra processing
- behavior should happen after a route matches
- shared backing services live in `global:`, but per-route behavior must stay local
- you want reusable route-local fragments under `config/fragments/plugin/`

## Configuration

Canonical placement:

```yaml
routing:
  decisions:
    - name: cached_support
      plugins:
        - type: semantic-cache
          configuration:
            enabled: true
```

The plugin docs now mirror `config/fragments/plugin/` one page at a time.

### Response and Mutation

- [Fast Response](./fast-response.md)
- [Header Mutation](./header-mutation.md)
- [Image Generation](./image-gen.md)
- [Request Parameters](./request-params.md)
- [System Prompt](./system-prompt.md)
- [Tools](./tools.md)

### Retrieval and Memory

- [Memory](./memory.md)
- [RAG](./rag.md)
- [Router Replay](./router-replay.md)
- [Semantic Cache](./semantic-cache.md)

### Safety and Generation

- [Content Safety](./content-safety.md)
- [Hallucination](./hallucination.md)
- [Response Jailbreak](./response-jailbreak.md)
