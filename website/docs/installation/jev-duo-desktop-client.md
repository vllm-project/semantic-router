---
title: Jev Duo desktop client
description: Connect the community Jev Duo desktop client to vLLM Semantic Router through the OpenAI-compatible API and show the routing headers for each answer.
---

# Jev Duo desktop client

[Jev Duo](https://github.com/yiminghub2024/jev-duo-agent) is a community-maintained, MIT-licensed desktop client for Windows, macOS and Linux. It talks to Semantic Router through the public OpenAI-compatible API, so it works with the hosted System Duo service and with your own deployment.

:::note
Jev Duo is maintained outside this repository and is not part of Semantic Router releases. Report client issues in the [Jev Duo issue tracker](https://github.com/yiminghub2024/jev-duo-agent/issues).
:::

## Connect to an endpoint

1. Install the client from the project's [Releases](https://github.com/yiminghub2024/jev-duo-agent/releases).
2. Open **Settings → Backends → System Duo**.
3. Set **Base URL** to the Router's OpenAI-compatible root, for example `https://app.vllm-sr.ai/v1`, or `http://localhost:8899/v1` for a local stack started with [`vllm-sr serve`](/docs/installation).
4. Paste an API key if your endpoint requires one. The client encrypts the key with Electron `safeStorage` when the operating system provides encryption; otherwise it stores the key unencrypted in its settings file.
5. Use **Test connection** to call `GET /models`.

The client sends each chat turn to `POST /chat/completions` with `"model": "vllm-sr/auto"` and lets the Router choose the serving model. Streaming uses standard SSE `data:` events and ends at `[DONE]`.

## Routing headers

When **Show routing details** is on, the client adds [`x-vsr-debug: true`](/docs/api/headers#request-headers) to each request and reads these [response headers](/docs/api/headers#response-headers):

| Header | Shown as |
| --- | --- |
| [`x-vsr-selected-model`](/docs/api/headers#response-headers) | The model badge under each answer |
| [`x-vsr-selected-decision`](/docs/api/headers#response-headers) | **Decision** in the routing panel |
| [`x-vsr-trace`](/docs/api/headers#the-trace) | **Trace** in the routing panel |

The Router returns `x-vsr-trace` only to a caller that [`global.router.headers.debug`](/docs/api/headers#who-may-turn-on-the-trace) allows, and ignores `x-vsr-debug` from everyone else.

The client stores the routing details with each turn, so the routing panel still works after a restart. If the Router returns no `x-vsr-selected-model`, the model badge falls back to the `model` field of the completion and then to the configured model, so the badge alone does not show that the Router chose the model. A missing decision shows as `—`, and a missing trace as **No routing trace returned**.

## Model capabilities and switching

The client can also run Semantic Router beside other backends in the same chat:

- **System Duo**: the Router picks the model (`vllm-sr/auto`).
- **TypeSafe Jev** and **Local pool**: the user lists OpenAI-compatible models with the inputs each one reads (`text`, `image`, `video`) and a text budget in bytes. A System One endpoint (`POST /v1/systemone` with a `choice` question) or a chat model picks among the models that can read the current turn.

Switching backends keeps the conversation: the next request carries the earlier text turns, trimmed to the new model's budget.

## Multimodal history

The client sends images inline as `image_url` data URLs and videos as `video_url` data URLs, only on the turn where the user attached them. In later turns, history messages are plain strings, and an earlier attachment is replaced by a note such as `[Earlier attachments: image]`. This keeps follow-up requests small and lets a text-only model answer a follow-up about an image. To look at the image again, the user attaches it again.

Typed decisions on the System Duo backend send `POST /v1/systemone` with top-level `images` and `videos` arrays of data URLs. The TypeSafe Jev backend sends PNG or JPEG images as `assets` referenced from `state.images` instead, and the local decision adapter accepts text state only.

## Where to report issues

Client issues belong in the [Jev Duo issue tracker](https://github.com/yiminghub2024/jev-duo-agent/issues). Routing behaviour issues belong in the [Semantic Router issue tracker](https://github.com/vllm-project/semantic-router/issues).
