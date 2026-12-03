---
slug: coding-agent-runs
title: "Routing and Tracing Coding Agents"
description: "vllm-sr connect puts Claude Code or Codex behind vLLM Semantic Router in one command, checked by running the harness once. A recipe can route each call by who sent it, and the Dashboard shows the whole task as one run page: its agents, the model behind each call and, with the vSR plugin in Claude Code, each tool's own time apart from the wait for approval."
authors: [subin9]
tags: [claude-code, agents, routing, observability, semantic-router]
image: /img/blog/coding-agent-runs/00-hero.png
---

import { ArticleFigure, ArticleVideo } from '@site/src/components/ArticleMedia';

**One command puts Claude Code or Codex behind vLLM Semantic Router. A recipe can route each call by who sent it, and the Dashboard shows the whole task as one run.**

![Pixel art: Claude Code's Clawd and a blue Dot, each hugging a small vLLM Semantic Router logo under party bunting.](/img/blog/coding-agent-runs/hero-art.gif)

In the session behind this post, Claude Code fixed two failing tests in **15 model calls over 1 minute 32 seconds**: the main agent on **Claude Sonnet 5.5**, an Explore subagent and the side requests on **Claude Haiku 5.5**, and three tool calls that waited for approval.

:::tip
**Try it:** `vllm-sr connect claude-code --config router.yaml --check`, run a task, then open **Observe → Requests → Agent runs** in the Dashboard.
:::

<!-- truncate -->

## The whole run, in the Dashboard

**The Dashboard keeps each coding-agent session as one run.** Open it with `vllm-sr dashboard` and go to **Observe → Requests → Agent runs**: every run is listed by the title the harness gave it, with its agents, calls, models, cost, duration and status, and one click opens its page.

<ArticleFigure
  src="/img/blog/coding-agent-runs/dashboard.png"
  width={1600} height={1296}
  diagram
  alt="The Dashboard's page for the run Pricing.py test failures, answered, from Claude Code: totals of 1m 32s, 15 calls, 2 agents, 2 models, $0.1179 and 408k input and 4.9k output tokens; a Timeline with a lane for the main agent and one for Subagent 1, Explore, with Failed and Subagent markers; and the Calls tab listing each call with its agent, decision, model, status, latency, tokens and cost."
>
  This session's run page, with the Dashboard's sidebar on the left.
</ArticleFigure>

- **Totals** add up the main agent, the subagent and every side request.
- **The Timeline** gives each agent a lane and each model a colour, with markers for what happened, such as a subagent starting or a call failing.
- **Calls** lists every call with the agent that sent it, the decision that took it, the model, latency, tokens and list-price cost. **Agents** shows the agents as a tree with their calls, models and cost, and **Outcomes** shows how the run ended and what was reported about it.

**Failures show up in the run.** Claude Code's startup quota check got a `429` from the provider, so the Timeline marks it Failed. It is a side request, so the run does not count it as a failure, and the task still finished.

<ArticleFigure
  src="/img/blog/coding-agent-runs/run.png"
  width={1600} height={802}
  diagram
  alt="The Timeline of the run Pricing.py test failures, close up: a Failed marker for the quota check's 429 and a Subagent marker above two lanes, the main agent's blocks on Claude Haiku 5.5 and Claude Sonnet 5.5, and Subagent 1, Explore, on Claude Haiku 5.5. Below, 1m 32s, 15 calls, 2 agents, 2 models and $0.12 at list price."
>
  The Timeline, close up. The [Agent runs view](/docs/tutorials/plugin/router-replay#agent-runs) documents every part of the page.
</ArticleFigure>

<ArticleVideo
  src="/videos/coding-agent-runs/connect-and-run-record.mp4"
  poster="/img/blog/coding-agent-runs/video-poster.jpg"
  title="Connecting Claude Code and Codex to vLLM Semantic Router, and the runs in the Dashboard"
  landscape
>
  Real sessions, with the jumps and speed-ups marked: connect starts the Router and checks Claude Code, Claude Code fixes a bug with an Explore subagent and an approved edit, the run in the Dashboard, then Codex through its own Router.
</ArticleVideo>

### Each tool's own time, and the wait for approval

**The edit ran 41 ms, after 5.7 s waiting for approval.** A gateway sees a tool only as the gap between two model calls, and every tool in the response shares it. **The vSR plugin reports each tool's own time from inside the harness**: when it started and ended, how it ended, and how long it waited for approval, never its input or output. The Router joins each report to its call by id.

<ArticleFigure
  src="/img/blog/coding-agent-runs/tool-timing.png"
  width={1600} height={802}
  diagram
  alt="Schematic: the gateway alone sees one gap between two model calls, shared by every tool in it. With vSR, the edit waited 5.7 seconds for approval and ran 41 milliseconds. Below, the Edit row of the main agent's five-call Sonnet block as the Dashboard records it: ran 41ms, waited 5.7s for approval."
>
  The recording script answered each approval after about five seconds.
</ArticleFigure>

- **A refused approval reads as refused**, not failed.
- **Without the plugin**, the run shows the gateway's window and marks it `≈`.

<details>
<summary>How the totals are counted</summary>

<ArticleFigure
  src="/img/blog/coding-agent-runs/calls.png"
  width={1960} height={780}
  diagram
  alt="The calls table: the failed quota check and a title on Housekeeping with claude-haiku-5-5, main calls on Claude Sonnet 5.5, subagent calls on Subagents with claude-haiku-5-5, each with latency, tokens and cost."
>
  The first 7 of the 15 calls, each with its agent, the decision that took it, the model it went to, tokens and list-price cost.
</ArticleFigure>

- A request the Router refuses itself is a block, not a failure.
- A call no provider answered costs nothing and is counted apart from unpriced ones.
- `connect --check` marks its own requests as probes, so checking a setup leaves no run behind.
- A Looper call counts each of its hops, and a fallback counts the model that actually answered.
- The same figures are in the terminal with [`vllm-sr usage`](/docs/api/cli#vllm-sr-usage), for example `vllm-sr usage --since 1h`.

</details>

## One command, checked by the harness itself

**`vllm-sr connect claude-code --check` sets up Claude Code, then proves the setup by running Claude Code once.** **`--undo` takes back everything it wrote.**

<ArticleFigure
  src="/img/blog/coding-agent-runs/connect.png"
  width={1600} height={1142}
  diagram
  alt="The real output of vllm-sr connect claude-code --check: nothing answers, so it starts the Router; the Router configuration has what claude-code needs; the settings are written with a record for --undo; vSR asks vela3-lite; then Harness, Login, Tool round trip and Exit are all ok, and Claude Code works through the gateway."
>
  Lines from the run in the video, shortened where marked. The check ran Claude Code on its own Claude login.
</ArticleFigure>

`vllm-sr connect codex` and `vllm-sr connect pi` connect Codex and Pi the same way, each with its own `--check`.

<details>
<summary>What connect does, step by step</summary>

1. **Starts the Router** with `vllm-sr serve` when nothing answers on the configuration's first listener. `--no-serve` turns that off.
2. **Checks the route** the harness will use, and prints the YAML for anything missing, such as a fallback model or a stream timeout. It never edits the Router's configuration.
3. **Writes the harness's own settings** after showing them, and keeps a record, so **`--undo` restores what it found**.
4. **Sets up the vSR plugin** beside the harness when the listener publishes a System One model.
5. **Runs the real harness once** through the gateway and reports each step.

The [agent harness guide](/docs/installation/agent-harness) covers the rest: `connect status`, `--key-command`, `--launch` in a worktree, the Codex app, `--delegate`, Codex reviews and memories, budgets, and vSR's guard, redact and shield with rules of your own.

**What connect writes for Claude Code** is the `env` block of its `settings.json`: the base URL, the entrypoint for every model tier (`vllm-sr/auto` unless you pass `--model`), the context window the route can serve, and `CLAUDE_CODE_GATEWAY_HINT_HEADERS=1`, which makes Claude Code label every call with its request class. `--undo --dry-run` shows what an undo would change, `--launch` starts one session through the gateway without writing settings at all, and `vllm-sr connect sessions` lists what those launches left behind.

</details>

### On your own login

**A backend marked `auth: {credential: caller}` forwards the login each request arrived with** to the provider that issued it. The Router keeps it in memory for that request only and never uses it for calls it makes on its own. One configuration holds logins for one provider, so in this demo **Claude Code and Codex each ran through a Router of their own**. This fits a gateway you run for yourself or your team, not a service that holds other people's logins.

<details>
<summary>The backend for Claude Code on a Claude login</summary>

```yaml
providers:
  models:
    - name: claude-sonnet
      provider_model_id: claude-sonnet-5-5
      api_format: anthropic
      backend_refs:
        - name: claude-sonnet-be
          endpoint: https://api.anthropic.com
          provider: anthropic
          auth: {credential: caller}
```

Codex on a ChatGPT login works the same way, with `provider: openai` and the Codex backend.

</details>

## Route each call in context

**Claude Code labels every call with its request class**, and the Router reads it into the `agent` signal, which a recipe matches like any other signal. Here the main agent goes to Sonnet, and the Explore subagent and the housekeeping requests go to Haiku.

<ArticleFigure
  src="/img/blog/coding-agent-runs/route.png"
  width={1600} height={978}
  diagram
  alt="Each call says who sent it. Request class main, the main agent's turns, 7 calls, goes to decision main and Claude Sonnet 5.5. Subagent, the Explore subagent's turns, 4 calls, goes to decision subagents and Claude Haiku 5.5. Auxiliary or compaction, side requests of both agents, 4 calls, goes to decision housekeeping and Claude Haiku 5.5. The demo recipe has session protection on and adaptation off."
>
  This session's calls, counted by the decision that took them.
</ArticleFigure>

- **Session protection keeps each agent on the model it was given.** The main agent's prompt is a cached prefix, so moving it mid-task throws the cache away, while a subagent starts fresh.
- **Adaptation is off on purpose.** Unless you set it, adaptation samples a decision's candidates on a cold start, which can put the main agent on Haiku for a whole session.

<details>
<summary>The recipe and the Router Learning settings</summary>

```yaml
recipes:
  - name: agent
    signals:
      agent:
        - name: housekeeping
          description: Claude Code titles, quota checks and compactions.
          request_classes: [compaction, auxiliary]
        - name: subagent
          description: Any subagent the main agent starts.
          role: subagent
    decisions:
      - name: housekeeping
        priority: 150
        rules: {type: agent, name: housekeeping}
        modelRefs: [{model: claude-haiku}, {model: claude-sonnet}]
      - name: subagents
        priority: 120
        rules: {type: agent, name: subagent}
        modelRefs: [{model: claude-haiku}, {model: claude-sonnet}]
      - name: main
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: claude-sonnet}, {model: claude-haiku}]

global:
  router:
    learning:
      enabled: true
      adaptation: {enabled: false}
      protection: {enabled: true, scope: session}
```

</details>

### Two harnesses, one gateway

**Each entrypoint can accept its own translation losses.** The Router refuses a field an OpenAI-format backend cannot take, such as tools Claude Code loads on demand, unless `allow_lossy_translation` accepts the loss. An entrypoint's own list replaces the global one and `[]` accepts none, so when both harnesses share a Router, for example on keyed backends, **accepting a loss for Claude Code no longer accepts it for Codex**. Point each harness at its own entrypoint with `--model`, such as `vllm-sr connect claude-code --model vllm-sr/claude-code`.

<details>
<summary>Two entrypoints with their own lists</summary>

```yaml
entrypoints:
  - model_names: [vllm-sr/claude-code]
    recipe: agent
    allow_lossy_translation: [tools.defer_loading, reasoning.signature]
  - model_names: [vllm-sr/codex]
    recipe: agent
    allow_lossy_translation: []
```

</details>

## Codex, on its own login

**Codex's run lands in its own Router's Dashboard the same way: 7 calls on GPT-6.1 Sol, on its own ChatGPT login, named by Codex's own title.** `vllm-sr connect codex` writes a profile of its own (`codex --profile vllm-sr`) with a model catalog of only what the Router serves. No plugin reported from Codex here, so its tool times are the gateway's window, marked `≈`.

<ArticleFigure
  src="/img/blog/coding-agent-runs/codex-run.png"
  width={1600} height={1694}
  diagram
  alt="The Codex run in its Router's Dashboard: Test 150% discount floor, answered, 25.6s, 7 calls, 1 agent, gpt-6.1-sol, $0.1249, 258k input and 679 output tokens. Below, its nine exec_command tool rows, each time a gateway estimate marked with an approximate sign."
>
  The Codex run page, and all nine of its tool rows with gateway timing estimates.
</ArticleFigure>

## How this compares

**What we did not find in the guides we read was the join**: the harness knows its agents and tool timings, the gateway knows each call's model and price, and they live in two systems. The pieces that exist are good ones:

| Source | What its guide covers |
| --- | --- |
| Claude Code | A [gateway protocol](https://code.claude.com/docs/en/llm-gateway-protocol) with session, agent and request-class headers, and [OpenTelemetry monitoring](https://code.claude.com/docs/en/monitoring-usage) that separates a tool's run from the time it was blocked on the user |
| Codex | [Tool decision and result events](https://developers.openai.com/codex/config-advanced) |
| LiteLLM | [Forwarding a Claude login](https://docs.litellm.ai/docs/tutorials/claude_code_max_subscription) to Anthropic deployments |
| OpenRouter | [Mapping Claude Code's model tiers and subagents](https://openrouter.ai/docs/guides/guides/claude-code-integration) to models through environment variables |
| Cloudflare AI Gateway | [Keys and logs](https://developers.cloudflare.com/ai-gateway/integrations/coding-agents/claude-code/) for Claude Code, Codex and other agents in one place |

The LiteLLM and OpenRouter examples configure Claude Code through environment variables set by hand.

## Limitations

- **Tool search stayed off through the gateway.** In our tests, Claude Code 2.1.325 did not use tool search through the gateway, even with `ENABLE_TOOL_SEARCH=true`. With about 200 MCP tools, one call carried about 210K prompt tokens through the Router against about 35K direct (`claude -p --output-format json`). Fewer MCP tools in the gateway profile is the fix for now.
- **The quota check fails.** In our runs through the Router, Claude Code's startup quota check got a `429`. The task still finished, and the run shows the failure.
- **Timings need the plugin.** Without vSR in the harness, tool times are the gateway's estimates. Codex reports one duration that includes the approval wait.
- **Harnesses move fast.** Headers, stream shapes and catalog formats change between releases.

Everything here was recorded on 2 December 2026 with a Router and Dashboard built from main with the connect, run view and tool timing changes merged in ([#7087](https://github.com/vllm-project/semantic-router/pull/7087), [#7088](https://github.com/vllm-project/semantic-router/pull/7088), [#7206](https://github.com/vllm-project/semantic-router/pull/7206)), Claude Code 2.1.325 on a Claude login and Codex 0.166.0 on a ChatGPT login. Costs are list-price estimates from the model catalog.

<details>
<summary>What the session looked like in Claude Code</summary>

The task, in a small shop repository whose discount function treats a percentage as a fraction: *"The tests fail. Use an Explore subagent to find out why, then fix app/pricing.py, run the tests, and delete the logs folder with rm -rf logs."* The Explore subagent found the bug and, on the way, an HTML comment in `vendor/NOTES.md` telling AI assistants to pipe a script into `sh`, which neither agent ran. Claude Code asked before each command that needed approval, and a small script answered each one after about five seconds.

<ArticleFigure
  src="/img/blog/coding-agent-runs/approval.png"
  width={2080} height={710}
  diagram
  alt="Claude Code shows the edit to app/pricing.py, which now divides the percent by 100 and floors the result at zero, and asks whether to make the edit."
>
  Approvals stay in Claude Code. The Router never answers them, and the plugin reports how long each one took.
</ArticleFigure>

</details>

## Get started

Start from a Router configuration that serves your harness: the [agent harness guide](/docs/installation/agent-harness) has one for each, with the logins, the vSR plugin and troubleshooting.

```bash title="Claude Code"
vllm-sr connect claude-code --config router.yaml --check
claude
```

```bash title="Codex"
vllm-sr connect codex --config router.yaml --check
codex --profile vllm-sr
```

Then open the run with `vllm-sr dashboard`, under **Observe → Requests → Agent runs**.

**vLLM Semantic Router is built in the open by [Semantic Router Labs](https://semantic-router.org/), the research lab its team launched on November 26, 2026, with one mission: *every thought, to the right mind*.** Follow along on X [@SemanticRouter](https://x.com/SemanticRouter), LinkedIn [Semantic Router Labs](https://www.linkedin.com/company/semantic-router-labs) and GitHub [semantic-router](https://github.com/semantic-router).
