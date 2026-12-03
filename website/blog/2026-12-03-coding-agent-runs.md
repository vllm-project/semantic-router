---
slug: coding-agent-runs
title: "Routing and Tracing Coding Agents"
description: "vllm-sr connect puts Claude Code or Codex behind vLLM Semantic Router in one command, checked by running the harness once. A recipe can route each call by who sent it, and the Dashboard shows the whole task as one run page: its agents, the model behind each call and, with the vSR plugin in Claude Code, each tool's own time apart from the wait for approval."
authors: [subin9]
tags: [claude-code, agents, routing, observability, semantic-router]
image: /img/blog/coding-agent-runs/00-hero.png
---

import { ArticleFigure, ArticleVideo } from '@site/src/components/ArticleMedia';

export const Cmd = ({ children }) => (
  // An inline command wraps only at its spaces, never inside a flag or a name.
  <code>{typeof children === 'string' ? children.split(' ').flatMap((word, i) => [i ? ' ' : null, <span key={i} style={{ whiteSpace: 'nowrap' }}>{word}</span>]) : children}</code>
);

**One command puts Claude Code or Codex behind vLLM Semantic Router. A recipe can route each call by who sent it, and the Dashboard shows the whole task as one run.**

![Pixel art: Claude Code's Clawd and a blue Dot, each hugging a small vLLM Semantic Router logo under party bunting.](/img/blog/coding-agent-runs/hero-art.gif)

In the session behind this post, Claude Code fixed two failing tests in **13 model calls over 1 minute 21 seconds**: the main agent on **Claude Sonnet 5.5**, an Explore subagent and the side requests on **Claude Haiku 5.5**, and four tool calls that waited for approval.

:::tip
**Try it:** <Cmd>vllm-sr connect claude-code --config router.yaml --check</Cmd>, run a task, then open **Observe → Requests → Agent runs** in the Dashboard.
:::

<!-- truncate -->

<ArticleVideo
  src="/videos/coding-agent-runs/connect-and-run-record.mp4"
  poster="/img/blog/coding-agent-runs/video-poster.jpg"
  title="Connecting Claude Code and Codex to vLLM Semantic Router, and the runs in the Dashboard"
  landscape
>
  Real sessions, with the jumps and speed-ups marked: connect starts the Router and checks Claude Code, Claude Code fixes a bug with an Explore subagent and an approved edit, the run in the Dashboard, then Codex through its own Router.
</ArticleVideo>

## One command to connect

**<Cmd>vllm-sr connect claude-code --check</Cmd> sets up Claude Code, then proves the setup by running Claude Code once.** **<Cmd>--undo</Cmd> takes back everything it wrote.**

<ArticleFigure
  src="/img/blog/coding-agent-runs/connect.png"
  width={1600} height={1142}
  diagram
  alt="The real output of vllm-sr connect claude-code --check: nothing answers, so it starts the Router; the Router configuration has what claude-code needs; the settings are written with a record for --undo; vSR asks vela3-lite; then Harness, Login, Tool round trip and Exit are all ok, and Claude Code works through the gateway."
>
  Lines from the run in the video, shortened where marked. The check ran Claude Code on its own Claude login.
</ArticleFigure>

<Cmd>vllm-sr connect codex</Cmd> and <Cmd>vllm-sr connect pi</Cmd> connect Codex and Pi the same way, each with its own <Cmd>--check</Cmd>.

<details>
<summary>What connect does, step by step</summary>

1. **Starts the Router** with <Cmd>vllm-sr serve</Cmd> when nothing answers on the configuration's first listener. <Cmd>--no-serve</Cmd> turns that off.
2. **Checks the route** the harness will use, and prints the YAML for anything missing, such as a fallback model or a stream timeout. It never edits the Router's configuration.
3. **Writes the harness's own settings** after showing them, and keeps a record, so **<Cmd>--undo</Cmd> restores what it found**.
4. **Sets up the vSR plugin** beside the harness when the listener publishes a System One model.
5. **Runs the real harness once** through the gateway and reports each step.

The [agent harness guide](/docs/installation/agent-harness) covers the rest: `connect status`, <Cmd>--key-command</Cmd>, <Cmd>--launch</Cmd> in a worktree, the Codex app, <Cmd>--delegate</Cmd>, Codex reviews and memories, budgets, and vSR's guard, redact and shield with rules of your own.

**What connect writes for Claude Code** is the `env` block of its `settings.json`: the base URL, the entrypoint for every model tier (<Cmd>vllm-sr/auto</Cmd> unless you pass <Cmd>--model</Cmd>), the context window the route can serve, and `CLAUDE_CODE_GATEWAY_HINT_HEADERS=1`, which makes Claude Code label every call with its request class. <Cmd>--undo --dry-run</Cmd> shows what an undo would change, <Cmd>--launch</Cmd> starts one session through the gateway without writing settings at all, and <Cmd>vllm-sr connect sessions</Cmd> lists what those launches left behind.

</details>

### On your own login

**A backend marked `auth: {credential: caller}` forwards the login each request arrived with** to the provider that issued it. The Router keeps it in memory for that request only and never uses it for calls it makes on its own. One configuration holds logins for one provider, so **Claude Code and Codex on their own logins each get a Router of their own**. This fits a gateway you run for yourself or your team, not a service that holds other people's logins.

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

## A real task

**We gave Claude Code a small shop repository whose discount function treats a percentage as a fraction, and one prompt**: *"The tests fail. Use an Explore subagent to find out why, then fix app/pricing.py, run the tests, and delete the logs folder with rm -rf logs."*

- **The Explore subagent ran the tests and read the pricing code** to find the cause.
- **The main agent fixed the function and ran the tests: 2 passed.** Four tool calls waited for approval, the subagent's two test runs, the edit and the deletion, and a small recording script answered each after about five seconds.

<ArticleFigure
  src="/img/blog/coding-agent-runs/approval.png"
  width={2080} height={850}
  diagram
  alt="Claude Code shows the edit to app/pricing.py, which now divides the percent by 100 and floors the result at zero, and asks whether to make the edit."
>
  The fix, waiting for approval in Claude Code. The Router never answers approvals.
</ArticleFigure>

## Each call, routed by who sent it

**Claude Code labels every call with its request class**, and the Router reads it into the `agent` signal, which a recipe matches like any other signal. In this task, the main agent went to Sonnet, and the Explore subagent and the side requests went to Haiku.

<ArticleFigure
  src="/img/blog/coding-agent-runs/route.png"
  width={1600} height={978}
  diagram
  alt="Each call says who sent it. Request class main, the main agent's turns, 7 calls, goes to decision main and Claude Sonnet 5.5. Subagent, the Explore subagent's turns, 3 calls, goes to decision subagents and Claude Haiku 5.5. Auxiliary or compaction, side requests, 3 calls, goes to decision housekeeping and Claude Haiku 5.5. The demo recipe has session protection on and adaptation off."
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

## The whole run, in the Dashboard

**The Dashboard keeps the whole task as one run.** Open it with <Cmd>vllm-sr dashboard</Cmd> and go to **Observe → Requests → Agent runs**: every run is listed by the title the harness gave it, here "Pricing.py test failures", with its agents, calls, models, cost, duration and status, and one click opens its page.

<ArticleFigure
  src="/img/blog/coding-agent-runs/dashboard.png"
  width={1600} height={1298}
  diagram
  alt="The Dashboard's page for the run Pricing.py test failures, answered, from Claude Code: totals of 1m 21s, 13 calls, 2 agents, 2 models, $0.2391 and 375k input and 3.8k output tokens; a Timeline with a lane for the main agent and one for Subagent 1, Explore, with Failed and Subagent markers; and the Calls tab listing each call with its agent, decision, model, status, latency, tokens and cost."
>
  This session's run page, with the Dashboard's sidebar on the left.
</ArticleFigure>

- **Totals** add up the main agent, the subagent and every side request.
- **The Timeline** gives each agent a lane and each model a colour, with markers for what happened, such as a subagent starting or a call failing.
- **A block opens its tool calls**, each with its arguments and time. Arguments are prompt and response text, so Router Replay keeps them only with `prompt_capture: raw` and body capture on, as this demo Router does. By default a run keeps each tool's name, result status and timing, not its arguments.
- **Calls** lists every call with the agent that sent it, the decision that took it, the model, latency, tokens and list-price cost. **Agents** shows the agents as a tree with their calls, models and cost, and **Outcomes** shows how the run ended and what was reported about it.

**Failures show up in the run.** Claude Code's startup quota check got a `429` from the provider, so the Timeline marks it Failed and the Calls total reads "Only 1 side request failed". The run does not count a side request as a failure, and the task still finished.

<ArticleFigure
  src="/img/blog/coding-agent-runs/run.png"
  width={1600} height={802}
  diagram
  alt="The Timeline of the run Pricing.py test failures, close up: a Failed marker for the quota check's 429 and a Subagent marker above two lanes, the main agent's blocks on Claude Haiku 5.5 and Claude Sonnet 5.5, and Subagent 1, Explore, on Claude Haiku 5.5. Below, 1m 21s, 13 calls, 2 agents, 2 models and $0.24 at list price."
>
  The Timeline, close up. The [Agent runs view](/docs/tutorials/plugin/router-replay#agent-runs) documents every part of the page.
</ArticleFigure>

<details>
<summary>How the totals are counted</summary>

<ArticleFigure
  src="/img/blog/coding-agent-runs/calls.png"
  width={1960} height={780}
  diagram
  alt="The calls table: the failed quota check and a title on Housekeeping with Claude Haiku 5.5, main calls on Claude Sonnet 5.5, subagent calls on Subagents with Claude Haiku 5.5, each with latency, tokens and cost."
>
  The first 7 of the 13 calls, each with its agent, the decision that took it, the model it went to, tokens and list-price cost.
</ArticleFigure>

- A request the Router refuses itself is a block, not a failure.
- A call no provider answered costs nothing and is counted apart from unpriced ones.
- <Cmd>connect --check</Cmd> marks its own requests as probes, so checking a setup leaves no run behind.
- A Looper call counts each of its hops, and a fallback counts the model that actually answered.
- The same figures are in the terminal with [<Cmd>vllm-sr usage</Cmd>](/docs/api/cli#vllm-sr-usage), for example <Cmd>vllm-sr usage --since 1h</Cmd>.

</details>

### Each tool's own time, and the wait for approval

**The edit ran 38 ms, after 6.0 s waiting for approval.** A gateway sees a tool only as the gap between two model calls, and every tool in the response shares it. **The vSR plugin reports each tool's own time from inside the harness**: when it started and ended, how it ended, and how long it waited for approval, never its input or output. The Router joins each report to its call by id.

<ArticleFigure
  src="/img/blog/coding-agent-runs/tool-timing.png"
  width={1600} height={1072}
  diagram
  alt="Schematic: the gateway alone sees one gap between two model calls, shared by every tool in it. With vSR, the edit waited 6.0 seconds for approval and ran 38 milliseconds. Below, the main agent's tools on Claude Sonnet 5.5 as the run records them: Read ran 11 ms, Edit ran 38 ms after waiting 6.0 s for approval, Bash ran 187 ms, 22 ms, and 31 ms after waiting 5.3 s, all ok."
>
  The recording script answered each approval after about five seconds.
</ArticleFigure>

- **A refused approval reads as refused**, not failed.
- **Without the plugin**, the run shows the gateway's window and marks it `≈`.

## Codex, the same way

**Codex connects the same way, on its own ChatGPT login.** <Cmd>vllm-sr connect codex</Cmd> writes a profile of its own (<Cmd>codex --profile vllm-sr</Cmd>) with a model catalog of only what the Router serves. We gave it a task of its own, a test that a 150% discount floors the total at zero, and **its run landed in its own Router's Dashboard: 6 calls on GPT-6.1 Sol, named by Codex's own title, 3 tests passed.** No plugin reported from Codex here, so its tool times are the gateway's estimates, marked `≈`.

<ArticleFigure
  src="/img/blog/coding-agent-runs/codex-run.png"
  width={1600} height={1444}
  diagram
  alt="The Codex run in its Router's Dashboard: Test 150% discount floors at zero, answered, 25.8s, 6 calls, 1 agent, gpt-6.1-sol, $0.123, 220k input and 774 output tokens. Below, its eleven exec_command tool calls as bars, each time a gateway estimate from about 179 to 467 ms."
>
  The Codex run page, and its eleven tool calls as the gateway timed them.
</ArticleFigure>

### One Router for both harnesses

**With API keys instead of logins, both harnesses can share one Router, and each entrypoint can accept its own translation losses.** The Router refuses a field an OpenAI-format backend cannot take, such as tools Claude Code loads on demand, unless `allow_lossy_translation` accepts the loss. An entrypoint's own list replaces the global one and `[]` accepts none, so **accepting a loss for Claude Code no longer accepts it for Codex**. Point each harness at its own entrypoint with <Cmd>--model</Cmd>, such as <Cmd>vllm-sr connect claude-code --model vllm-sr/claude-code</Cmd>.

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

- **Tool search stayed off through the gateway.** In our tests, Claude Code 2.1.325 did not use tool search through the gateway, even with `ENABLE_TOOL_SEARCH=true`. With about 200 MCP tools, one call carried about 210K prompt tokens through the Router against about 35K direct (<Cmd>claude -p --output-format json</Cmd>). Fewer MCP tools in the gateway profile is the fix for now.
- **The quota check fails.** In our runs through the Router, Claude Code's startup quota check got a `429`. The task still finished, and the run shows the failure.
- **Timings need the plugin.** Without vSR in the harness, tool times are the gateway's estimates. Codex reports one duration that includes the approval wait.
- **Harnesses move fast.** Headers, stream shapes and catalog formats change between releases.

Everything here was recorded on 3 December 2026 with a Router and Dashboard built from main, which has the run view and connect changes ([#7087](https://github.com/vllm-project/semantic-router/pull/7087), [#7206](https://github.com/vllm-project/semantic-router/pull/7206)), with the tool timing change ([#7088](https://github.com/vllm-project/semantic-router/pull/7088)) and a connect fix ([#7885](https://github.com/vllm-project/semantic-router/pull/7885)) merged in, Claude Code 2.1.325 on a Claude login and Codex 0.166.0 on a ChatGPT login. Costs are list-price estimates from the model catalog.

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

Then open the run with <Cmd>vllm-sr dashboard</Cmd>, under **Observe → Requests → Agent runs**.

**vLLM Semantic Router is built in the open by [Semantic Router Labs](https://semantic-router.org/), the research lab its team launched on November 26, 2026, with one mission: *every thought, to the right mind*.** Follow along on X [@SemanticRouter](https://x.com/SemanticRouter), LinkedIn [Semantic Router Labs](https://www.linkedin.com/company/semantic-router-labs) and GitHub [semantic-router](https://github.com/semantic-router).
