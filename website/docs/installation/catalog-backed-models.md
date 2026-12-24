---
title: Catalog-backed Models
description: Bind a built-in Model Card to a supported Provider without duplicating model metadata or reasoning rules.
---

# Catalog-backed models

Use a catalog-backed Model when the built-in catalog already describes the
model. The catalog owns the canonical Model Card and reasoning family. A
Provider mapping adds the upstream model ID, supported protocols, reasoning
transport, pricing, and any restrictions known for that Provider.

## Configure the smallest binding

```yaml
version: v0.5
listeners:
  - name: http
    address: 0.0.0.0
    port: 8899
providers:
  defaults:
    model: production
  models:
    - name: production
      catalog: openai/gpt-5.6-sol
      backend_refs:
        - name: openai-primary
          provider: openai
          auth: {api_key_env: OPENAI_API_KEY}
recipes:
  - name: default
```

`production` is the local alias. The Router resolves the canonical card and the
OpenAI-specific mapping from `catalog: openai/gpt-5.6-sol`; do not repeat its
reasoning definition in YAML.

Browse built-in identities and their Provider support in **Models → Model Hub**,
or choose a Provider in **Models → Backend models → Connect model**. The Dashboard labels
catalog choices as **Built-in** and saves both the local alias and canonical
identity.

## List prices

A catalog-backed Model without `pricing` of its own takes its Provider
mapping's list price, so cost and savings also work for a Model reached with a
Claude or ChatGPT login (`auth.credential: caller`). The first-party Anthropic
and OpenAI mappings carry USD input, output and cache-read rates and these
cache writes:

| Provider | Models | Cache writes |
| --- | --- | --- |
| `anthropic` | Claude Fable 5.2, Opus 5.5, Sonnet 5.5, Haiku 5.5, Fable 5.1, Opus 5, Sonnet 5, Fable 5 and Opus 4.8 | 5-minute `cache_write_per_1m` and 1-hour `cache_write_1h_per_1m` |
| `openai` | GPT-6.2 Astra and Sol, GPT-6.1 Terra, GPT-6 Astra, GPT-5.6 Sol, Terra and Luna, GPT-5.5, GPT-5.4 and GPT-5.4 mini | 30-minute `cache_write_per_1m` on the listed GPT-6 and GPT-5.6 models; the others price a write as input |

The rates come from the [Anthropic](https://platform.claude.com/docs/en/about-claude/pricing)
and [OpenAI](https://developers.openai.com/api/docs/pricing) pricing pages and
leave out long-context, data-residency, batch and service-tier adjustments.
The Dashboard's **Requests** page marks such a cost as a list price estimate,
and on a login it is what the tokens would cost at API prices, not what the
plan charges. The Dashboard's backend models table shows the list price under
**Price / 1M**, marked catalog list price. Set `pricing`
on the alias to use other rates. A written `pricing` block always wins,
whatever its rates, and its `currency` defaults to `USD`, so
`pricing: {prompt_per_1m: 0, completion_per_1m: 0}` marks a Model free: its
cost is 0.

A Model without `pricing` that had no price before list prices has one now, so
routing sees it after an upgrade: `max_cost_per_1m` can exclude it, the `cost`
factor of
[multi-factor selection](../tutorials/algorithm/selection/multi-factor#cost-and-slos)
scores it, and the `cost` order of
[Escalate](../tutorials/algorithm/looper/escalate) places it by price instead
of last. A Model on a Claude or ChatGPT login is ranked at the API price, not
the plan's. Set `pricing` on it to rank it at other rates, or free.

A custom Model, one without `catalog`, takes the list price its backend's
Provider gives the model ID the backend calls: its `external_model_ids` entry,
else `provider_model_id`, else the name. Only the backend's own Provider is
read, and only when the backend's endpoints are that Provider's API: the host
of its default base URL (`api.anthropic.com`, `api.openai.com`), or
`chatgpt.com`, which serves ChatGPT logins.
`provider_model_id: claude-sonnet-5-5` on an `anthropic` backend is priced as
Claude Sonnet 5.5, while a `vllm` backend serving the same ID, or an `openai`
backend whose `endpoint` is an OpenAI-compatible server elsewhere, takes no
price. Set `pricing` on a Model behind a proxy that bills at list price. Some
model IDs have a list price but no Model Card yet: GPT-6.1 Sol, GPT-6 Sol and
GPT-6 Luna (`gpt-6.1-sol`, `gpt-6-sol`, `gpt-6-luna`). `catalog:` cannot name
these IDs. A cost is always computed at the standard rate, so it leaves out
long-context rates such as the five-times rate Claude Haiku 5.5
(`claude-haiku-5-5`) charges for a prompt over 100,000 tokens.

## GPT-6.2 Astra, GPT-6.2 Sol and GPT-6.1 Terra

Bind `openai/gpt-6.2-astra`, `openai/gpt-6.2-sol` or `openai/gpt-6.1-terra` to
the `openai` Provider. All three accept `low`, `medium`, `high`, `xhigh` and
`max` on Chat Completions and Responses. Only Terra can turn reasoning off:
`use_reasoning: false` sends `none`. Terra defaults to `medium`. Tool calling
requires Responses (`api_format: responses`).

The catalog records five published evaluations per card: Astra and Sol at
`xhigh`, Terra at `high`. Scores are not copied to other efforts. The Model
Hub's public comparisons show only benchmark profiles with enough models to compare.

## Gemini 4

The `gemini` Provider maps these canonical cards to Google's exact API IDs
through [Chat Completions](https://aistudio.google.com/docs/openai#thinking):

| Catalog ID | API model ID | Reasoning efforts | Default | Published AA evidence |
| --- | --- | --- | --- | --- |
| `google/gemini-4-argon` | `gemini-4-argon` | `low`, `medium`, `high` | `medium` | `high` |
| `google/gemini-4-carbon` | `gemini-4-carbon` | `low`, `medium`, `high` | `medium` | `high` |
| `google/gemini-4-hydrogen` | `gemini-4-hydrogen` | `low`, `medium`, `high`, `xhigh` | `high` | `xhigh` |
| `google/gemini-4-neon` | `gemini-4-neon` | `low`, `medium`, `high`, `xhigh` | `high` | `xhigh` |

```yaml
version: v0.5
providers:
  models:
    - name: neon
      catalog: google/gemini-4-neon
      backend_refs:
        - name: primary
          provider: gemini
          auth: {api_key_env: GEMINI_API_KEY}
recipes:
  - name: default
    decisions:
      - name: neon_deep
        priority: 1
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: neon
            use_reasoning: true
            reasoning_effort: xhigh
```

The Router sends the selected effort as top-level `reasoning_effort`.
[Thinking cannot be disabled](https://aistudio.google.com/docs/thinking#thinking-levels)
on Gemini 4. The catalog exposes native levels; the compatibility API's
`minimal` alias for `low` is not a separate selectable level.
The cards record a unified 1,048,576-token context and a 65,536-token output
limit. A single foreground non-streaming call on Argon or Carbon is capped at
32,768 tokens; streaming calls and Hydrogen/Neon support 65,536. See Google's
[context and output limits](https://aistudio.google.com/docs/thinking#token-limits).
Long decode is a separate API feature.

Each card has five imported [Artificial Analysis](https://artificialanalysis.ai/methodology/intelligence-benchmarking)
results at the effort shown above: GDP.pdf All-pass, Terminal-Bench 4.0 pass@1,
AA-Briefcase v1.1 Elo (with 95% bounds), AA-Omniscience v1.1 (Accuracy, Net Score,
and Hallucination Rate), and HLE-Diamond pass@1 over all 1,000 questions, including 272 image questions,
without tools. Records preserve the raw metrics, harness, and observation date.
These versioned benchmarks do not replace the Intelligence 1.0 components.
Other efforts retain their evidence gaps; the published scores are not local
Router reproductions.

## Qwen4 Max

`dashscope` maps `qwen/qwen4-max` to the native model ID `qwen4-max` on
[Chat Completions](https://www.alibabacloud.com/help/en/model-studio/compatibility-of-openai-with-dashscope).
This binding reuses `top_level_effort_boolean_switch`. An enabled decision
sends top-level `reasoning_effort` and `enable_thinking: true`. Model Studio
accepts `low`, `high`, and `xhigh`, and the declared default is `high`.
`minimal`, `medium`, and `max` are provider aliases for those levels, not
separate catalog levels. A disabled decision sends `enable_thinking: false`
and leaves `reasoning_effort` off the request, matching Alibaba's
[Chat Completions example](https://www.alibabacloud.com/help/en/model-studio/multi-round-conversation).

The provider default host stays `https://dashscope-intl.aliyuncs.com/compatible-mode/v1`
for the models already mapped there. Qwen4-Max calls should set `endpoint` to
the workspace host for the region that issued the API key. Replace
`{WorkspaceId}` with the workspace ID from the Model Studio console:

| Region | `endpoint` |
| --- | --- |
| China (Beijing) | `https://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/compatible-mode/v1` |
| Singapore | `https://{WorkspaceId}.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1` |
| US (Virginia) | `https://{WorkspaceId}.us-east-1.maas.aliyuncs.com/compatible-mode/v1` |
| China (Hong Kong) | `https://{WorkspaceId}.cn-hongkong.maas.aliyuncs.com/compatible-mode/v1` |
| Japan (Tokyo) | `https://{WorkspaceId}.ap-northeast-1.maas.aliyuncs.com/compatible-mode/v1` |

```yaml
version: v0.5
providers:
  models:
    - name: qwen4
      catalog: qwen/qwen4-max
      backend_refs:
        - name: primary
          provider: dashscope
          endpoint: https://ws-example.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1
          auth: {api_key_env: DASHSCOPE_API_KEY}
recipes:
  - name: default
    decisions:
      - name: qwen4_xhigh
        priority: 1
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: qwen4
            use_reasoning: true
            reasoning_effort: xhigh
```

The card uses the published 1,000,000-token context window. Thinking mode
accepts 983,616 input tokens and 262,144 output tokens, which is the card's
output limit. The five imported
[Artificial Analysis](https://artificialanalysis.ai/models/qwen4-max) records
are the `xhigh` run: GDP.pdf All-pass, Terminal-Bench 4.0 pass@1, AA-Briefcase
v1.1 Elo with its 95% bounds, AA-Omniscience v1.1 Accuracy, Net Score, and
Hallucination Rate, and HLE-Diamond pass@1 over all 1,000 questions. `low` and
`high` stay unmeasured. These versioned benchmarks do not replace Intelligence
1.0, and the scores are not local Router reproductions.

## GLM-5.4

`zai` maps `zai/glm-5.4` to the native model ID `glm-5.4` on
[Chat Completions](https://docs.z.ai/api-reference/llm/chat-completion).
This binding uses `thinking_object_effort` with the enabled-only `glm-5.3`
reasoning family: an enabled decision sends `thinking: {type: "enabled"}` and
top-level `reasoning_effort`. Z.ai supports `low`, `high`, and `max`, with
`max` as the provider default; disabling thinking or selecting undeclared
effort levels is rejected.

```yaml
version: v0.5
providers:
  models:
    - name: glm54
      catalog: zai/glm-5.4
      backend_refs:
        - name: primary
          provider: zai
          auth: {api_key_env: ZAI_API_KEY}
recipes:
  - name: default
    decisions:
      - name: glm54_max
        priority: 1
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: glm54
            use_reasoning: true
            reasoning_effort: max
```

The card records GLM-5.4's multimodal input support (text, image, video, and
document), 1,048,576-token context window, and 131,072-token output limit from
the [GLM-5.4 guide](https://docs.z.ai/guides/llm/glm-5.4), along with Z.ai's
published USD list pricing (`$1.40` input, `$0.26` cached input, and `$4.40`
output per 1M tokens). The five imported
[Artificial Analysis](https://artificialanalysis.ai/models/glm-5-4) records are
the independent `max` run: GDP.pdf All-pass, Terminal-Bench 4.1 pass@1,
AA-Briefcase v1.1 Elo with its 95% bounds, AA-Omniscience v1.1 Accuracy, Net
Score, and Hallucination Rate, and HLE-Diamond pass@1 over all 1,000 questions.
`low` and `high` are not imported in the catalog. The Model Hub's public
comparisons show only benchmark profiles with enough models to compare. These
versioned benchmarks do not replace Intelligence 1.0, and the scores are not
local Router reproductions.

## Mistral 5 Nano and Flash

`mistral` maps `mistral/mistral-5-nano` to `mistral-5-0-nano` and
`mistral/mistral-5-flash` to `mistral-5-0-flash` on Chat Completions. Both are
in [public preview](https://docs.mistral.ai/resources/release-notes/2026-12-17-mistral-5-nano-and-flash-public-preview).

Both models always reason. Set `use_reasoning: true` and choose `low`, `high`,
or `max` with `reasoning_effort`; the default is `high`. The Router rejects any
other level and `use_reasoning: false`.

```yaml
version: v0.5
providers:
  models:
    - name: flash
      catalog: mistral/mistral-5-flash
      backend_refs:
        - name: primary
          provider: mistral
          auth: {api_key_env: MISTRAL_API_KEY}
recipes:
  - name: default
    decisions:
      - name: flash_max
        priority: 1
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: flash
            use_reasoning: true
            reasoning_effort: max
```

The cards record text and image input, a 1,048,576-token context window, a
262,144-token output limit, and Mistral's list prices. The five imported
[Artificial Analysis](https://artificialanalysis.ai/models/mistral-5-0-flash)
records per model are `max` runs; `low` and `high` stay unmeasured. GDP.pdf uses
v1.1, whose scores are not directly comparable with v1.0.

## Muse Wonder and Muse Ember

Bind `meta/muse-wonder-1.0` or `meta/muse-ember-1.0` to the `meta` Provider.
Wonder is in preview. Both API model IDs use Meta's Standard service mode.
The catalog includes five independent evaluations for each model, measured
at `max` for Wonder and `xhigh` for Ember. [Meta models](https://dev.meta.ai/docs/models)

Both models use reasoning on every request and default to `max`. Set
`use_reasoning: true` on the decision's model reference. Use `reasoning_effort` to choose `minimal`, `low`,
`medium`, `high`, `xhigh`, or `max`. The Router sends it as `reasoning_effort`
on Chat Completions and as `reasoning.effort` on Responses.
[Meta reasoning controls](https://dev.meta.ai/docs/reasoning)

## MiniMax M3.1 Flash

`minimax/minimax-m3.1-flash` identifies the
[official open weights](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/tree/262ae6830934f3512211081b8a3f16425b93a239)
under the MiniMax Community License. The MiniMax API and an experimental vLLM
mapping share that card. Both mappings currently declare Chat Completions.

The card records the checkpoint's 1,048,576-token context window from its
[pinned configuration](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/resolve/262ae6830934f3512211081b8a3f16425b93a239/config.json).
The MiniMax API mapping separately records its 1,000,000-token service limit.

```yaml
version: v0.5
providers:
  models:
    - name: flash
      catalog: minimax/minimax-m3.1-flash
      backend_refs:
        - name: primary
          provider: minimax
          auth: {api_key_env: MINIMAX_API_KEY}
recipes:
  - name: default
    decisions:
      - name: flash_default
        priority: 1
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: flash
            use_reasoning: true
            reasoning_effort: high
```

The model uses adaptive thinking and supports `low`, `medium`, `high`, `xhigh`,
and `max`, with `max` as the catalog default. Disabling reasoning, selecting
`reasoning_mode: enabled`, or requesting `reasoning_effort: none` is rejected.
The Router sends the selected effort as a top-level field to MiniMax.
The [API](https://platform.minimax.io/docs/api-reference/text-openai-api)
supports a 1,000,000-token context and up to 524,288 output tokens, including
thinking. It ignores sampling changes to `temperature` and `top_p`, using 1
and 0.95; `service_tier` is unsupported. Preserve `reasoning_content` and
tool-call IDs when returning assistant history in a tool conversation.

For an existing self-hosted server, replace the backend above with:

```yaml
        - name: primary
          provider: vllm
          endpoint: http://127.0.0.1:8000/v1
```

The mapping resolves `MiniMaxAI/MiniMax-M3.1-Flash` and sends effort inside
`chat_template_kwargs`. Follow the
[vLLM recipe](https://recipes.vllm.ai/MiniMaxAI/MiniMax-M3.1-Flash): its reviewed
version requires vLLM 0.33.0 nightly with the dedicated `minimax-m31-flash`
image, `--block-size 128`, and `minimax_m3` reasoning/tool parsers. A stable pip
installation is not sufficient. The Hopper example limits context to 262,144
and disables video; set your served window and capabilities on the alias as
described below. The mapping is experimental and does not
certify a particular deployment.

Five published benchmark records are attributed to the
[pinned official model card](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/262ae6830934f3512211081b8a3f16425b93a239/README.md).
Their reasoning effort is `unspecified`; they are vendor claims, not
vLLM-SR reproductions. Terminal-Bench 4.0 remains separate from 2.1, and the
selectable effort levels have no complete Intelligence 1.0 evidence.

## Supply a deployment name when required

Some Providers map a catalog model to a fixed upstream ID. Others, such as a
managed deployment service, require the name that you assigned while
deploying the model. In that case set `provider_model_id`:

```yaml
providers:
  models:
    - name: team-reasoner
      catalog: microsoft/mai-thinking-1
      provider_model_id: my-production-deployment
      backend_refs:
        - provider: microsoft-foundry
          endpoint: https://example.services.ai.azure.com
          auth: {api_key_env: FOUNDRY_API_KEY}
```

The Dashboard shows **Deployment name** or **Provider model ID** only when the
selected mapping requires one. It is an upstream identifier, not a second
catalog identity, so the mapping's pricing, reasoning transport, and effort
limits still apply. Set it the same way when a self-hosted server serves the
model under another name, such as vLLM's `--served-model-name`.

## Use catalog tags to form decision pools

Signal-matched decisions choose among `modelRefs`. Build those pools from the
built-in catalog instead of guessing: filter Model Hub cards by
`capabilities`, `modalities`, and `tags`, then bind the selected catalog IDs.

Useful multimodal pool tags on physical cards include:

| Tag | Typical pool |
| --- | --- |
| `t2i` | Text-to-image generation |
| `image_edit` | Instruction-guided image editing |
| `omni-chat` | Omni multimodal chat (text, image, audio, video) |
| `tts` | Text-to-speech |
| `vllm-omni` | Models commonly served through vLLM-Omni |

Example: a text-to-image decision whose candidates come from the `t2i` tag:

```yaml
providers:
  models:
    - name: painter
      catalog: qwen/qwen-image
      api_format: images
      backend_refs:
        - name: omni-t2i
          provider: vllm
          endpoint: http://vllm-omni-t2i:8000/v1
recipes:
  - name: default
    signals:
      modality:
        - name: wants_image
          labels: [image]
    decisions:
      - name: draw
        priority: 100
        rules:
          operator: AND
          conditions:
            - type: modality
              name: wants_image
        output: {kind: image, action: generate}
        modelRefs:
          - model: painter
```

Virtual MoM roles also publish an advisory `recommended_pool` of catalog model
IDs. That list is reference material for operators; it does not replace
signal matching or force those models into a deployment.

Published evaluation records feed capability indices the same way text models
use Intelligence. `vllm-sr/omni-chat@1.0.0` follows the Daily-Omni audiovisual
leaderboard so Omni pools can rank the same models that public omni benches
cover. For Omni and other multimodal pools, point
`multi_factor.quality.index` at the matching catalog index:

| Pool tag | Quality index |
| --- | --- |
| `t2i` | `vllm-sr/t2i@1.0.0` |
| `image_edit` | `vllm-sr/image-edit@1.0.0` |
| `omni-chat` | `vllm-sr/omni-chat@1.0.0` |
| `tts` | `vllm-sr/tts@1.0.0` |

```yaml
algorithm:
  type: multi_factor
  multi_factor:
    quality:
      index: vllm-sr/t2i@1.0.0
      on_missing: exclude
    weights:
      quality: 0.5
      latency: 0.2
      cost: 0.15
      load: 0.15
```

## Override only operator-owned metadata

You can set local tags, a description, a narrower capability list, or the
served limits without forking the built-in card. Set them on the
catalog-backed alias; each value replaces the card's value for that alias only:

```yaml
version: v0.5
providers:
  models:
    - name: production
      catalog: openai/gpt-5.6-sol
      tags: [production, approved]
      description: Approved for production reasoning traffic.
      backend_refs:
        - name: openai-primary
          provider: openai
          auth: {api_key_env: OPENAI_API_KEY}
recipes:
  - name: default
```

A separate `providers.models` entry named after the catalog ID, such as
`name: openai/gpt-5.6-sol`, does not reach the alias: next to an alias that
binds that card it is rejected as ambiguous, and on its own it declares a
separate Model with no backend.

Do not set `providers.models[].reasoning` on a catalog-backed Model. That
combination is rejected so an alias cannot silently change a repository-owned
reasoning contract.

## Match the window a self-hosted backend serves

A built-in card declares the model's full context window. A vLLM server
started with a smaller `--max-model-len` rejects longer requests, but the
Router still uses the card's window to decide which candidates fit a request
and how much input context compression may keep. To align them, start vLLM
with a matching `--max-model-len`, or set the served window on the
catalog-backed alias.

For example, vLLM 0.11.1 derives a 32,768-token limit from the pinned
[Hunyuan 7B Instruct config](https://huggingface.co/tencent/Hunyuan-7B-Instruct/blob/6fd6ecb05e76589bc43b79f49e3619445c6b4593/config.json)
and rejects `max_model_len=262144`, although the model card and tokenizer
advertise 256K. For that deployment, set the window on the alias:

```yaml
version: v0.5
providers:
  defaults:
    model: local-hunyuan
  models:
    - name: local-hunyuan
      catalog: tencent/hunyuan-7b-instruct
      backend_refs:
        - provider: vllm
          endpoint: http://127.0.0.1:8000/v1
      context_window_size: 32768
recipes:
  - name: default
```

The window applies to `local-hunyuan` only, and the published card stays
unchanged. Revalidate the deployment limit after changing the serving runtime
or model revision.

When a configuration loads or reloads, the Router reads `max_model_len` from
each `vllm` backend's `/v1/models` response. If a backend serves less than the
card declares, the Router logs a `served_context_window_below_model_card`
warning with both values. It keeps routing with the card's window until you
change the configuration or the deployment.

## Override the protocol only when necessary

The selected Provider mapping normally supplies the correct protocol and
request path. Set `api_format: openai`, `responses`, or `anthropic` only when
the backend intentionally exposes another compatible wire format. The field
does not choose a Provider and does not replace `backend_refs[].provider`.

Provider-specific reasoning modes and effort restrictions are validated
against the effective Model and Provider mapping. See
[Reasoning configuration](model-reasoning) before adding decision-level
controls.
