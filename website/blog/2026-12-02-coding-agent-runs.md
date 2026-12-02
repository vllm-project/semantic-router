---
slug: coding-agent-runs
title: "Connect Your Coding Agent. Follow the Whole Run."
description: "vllm-sr connect puts Claude Code or Codex behind vLLM Semantic Router in one command, checked by running the harness once. Every call of a task then comes back as one run in the Dashboard: its agents, the model behind each call, and each tool's own time apart from the wait for approval."
authors: [subin9]
tags: [claude-code, agents, routing, observability, semantic-router]
image: /img/blog/coding-agent-runs/00-hero.png
---

import { ArticleFigure, ArticleVideo } from '@site/src/components/ArticleMedia';

**One command puts Claude Code or Codex behind vLLM Semantic Router, and every call of a task comes back as one run.** In the session behind this post, Claude Code fixed two failing tests in **15 model calls over 1 minute 32 seconds**: the main agent's turns on Claude Sonnet 5.5, an Explore subagent and four side requests on Claude Haiku 5.5, and three tool calls that waited for approval.

:::tip
**Try it:** `vllm-sr connect claude-code --config router.yaml --check`, run a task, then open **Observe → Requests → Agent runs** in the Dashboard.
:::

<!-- truncate -->

<ArticleFigure
  src="/img/blog/coding-agent-runs/00-hero.png"
  width={2400} height={1350}
  diagram
  alt="Follow the whole run: the 15 calls of the session in this post, drawn by start time in three lanes. The main agent's calls on Claude Sonnet 5.5, the subagent's and the housekeeping calls on Claude Haiku 5.5, and a quota check that got a 429."
>
  The 15 calls of the session in this post, by start time and request class.
</ArticleFigure>

## The whole run, in one view

**The Dashboard turns a session's records into one run**, named by the title the harness gave it. Each lane is an agent, each block a stretch of its calls on one model, and the totals add up the main agent, the subagent and every side request.

<ArticleFigure
  src="/img/blog/coding-agent-runs/run.png"
  width={1600} height={966}
  diagram
  alt="The run in the Dashboard: Pricing.py test failures, answered, Claude Code. A Failed marker and a Subagent marker above two lanes: the main agent's blocks on claude-haiku-5-5 and Claude Sonnet 5.5, and Subagent 1, Explore, on claude-haiku-5-5. Below, 1m 32s, 15 calls, 2 agents, 2 models and $0.12 at list price."
>
  One task, one run. The [Agent runs view](/docs/tutorials/plugin/router-replay#agent-runs) also lists each call with the decision that took it.
</ArticleFigure>

**Failures show up in the run.** Claude Code's startup quota check got a `429` from the provider, so the run marks it Failed, and the task still finished.

<ArticleVideo
  src="/videos/coding-agent-runs/connect-and-run-record.mp4"
  poster="/img/blog/coding-agent-runs/video-poster.jpg"
  title="Connecting Claude Code and Codex to vLLM Semantic Router, and the runs in the Dashboard"
  landscape
>
  Real sessions, cut and sped up where marked: connect starts the Router and checks Claude Code, Claude Code fixes a bug with an Explore subagent, the run in the Dashboard, then Codex through its own Router.
</ArticleVideo>

### Each tool's own time, and the wait for approval

<ArticleFigure
  src="/img/blog/coding-agent-runs/tool-timing.png"
  width={1600} height={780}
  diagram
  alt="Gateway alone sees one gap between two model calls, shared by every tool in it. With vSR, the edit waited 5.7 seconds for approval and ran 41 milliseconds. Below, the main agent's tool calls: Read ran 14ms, Edit ran 41ms and waited 5.7s for approval, three Bash calls, one of which waited 5.5s."
>
  The approvals here were answered by the recording script, about five seconds each.
</ArticleFigure>

**The edit ran 41 ms, after 5.7 s waiting for approval.** A gateway sees a tool only as the gap between two model calls, and every tool in the response shares it. **The vSR plugin reports each tool's own time from inside the harness**: when it started and ended, how it ended, and how long it waited for approval, never its input or output. The Router joins each report to its call by id.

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
  Each call with its agent, the decision that took it, the model it went to, tokens and list-price cost.
</ArticleFigure>

- A request the Router refuses itself is a block, not a failure.
- A call no provider answered costs nothing and is counted apart from unpriced ones.
- `connect --check` marks its own requests as probes, so checking a setup leaves no run behind.
- A Looper call counts each of its hops, and a fallback counts the model that actually answered.
- The same figures are in the terminal with [`vllm-sr usage`](/docs/api/cli#vllm-sr-usage), for example `vllm-sr usage --since 1h`.

</details>

## One command, checked by the harness itself

<ArticleFigure
  src="/img/blog/coding-agent-runs/connect.png"
  width={1600} height={1106}
  diagram
  alt="vllm-sr connect in five steps: start the Router when nothing answers, check the route, preview then write with a record for --undo, set up vSR, run the harness once with --check. Below, the check's real output: Harness, Login, Tool round trip and Exit all ok, and Claude Code works through the gateway."
>
  The check's lines are from the run in the video, on Claude Code's own Claude login.
</ArticleFigure>

`vllm-sr connect claude-code --check` does five things, in order:

1. **Starts the Router** with `vllm-sr serve` when nothing answers on the configuration's first listener. `--no-serve` turns that off.
2. **Checks the route** the harness will use, and prints the YAML for anything missing, such as a fallback model or a stream timeout. It never edits the Router's configuration.
3. **Writes the harness's own settings** after showing them, and keeps a record, so **`--undo` restores what it found**.
4. **Sets up the vSR plugin** beside the harness when the listener publishes a System One model.
5. **Runs the real harness once** through the gateway and reports each step.

`vllm-sr connect codex` and `vllm-sr connect pi` connect Codex and Pi the same way, each with its own `--check`.

<details>
<summary>More of connect, in the agent harness guide</summary>

The [agent harness guide](/docs/installation/agent-harness) covers [`connect status`](/docs/installation/agent-harness#check-and-status), [`--key-command`](/docs/installation/agent-harness#fetch-the-key-with-a-command), [`--launch` in a worktree](/docs/installation/agent-harness#launch-in-a-worktree-or-another-home), [the Codex app](/docs/installation/agent-harness#the-codex-app), [`--delegate`](/docs/installation/agent-harness#hand-work-between-claude-code-and-codex), Codex [reviews](/docs/installation/agent-harness#approve-for-me-reviews) and [memories](/docs/installation/agent-harness#codex-memories), [budgets](/docs/installation/agent-harness#set-budgets-before-running-a-task), and vSR's [guard, redact and shield](/docs/installation/agent-harness#with-the-vsr-plugin) with [rules of your own](/docs/installation/agent-harness#rules-of-your-own-for-guard-and-redact).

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

<ArticleFigure
  src="/img/blog/coding-agent-runs/route.png"
  width={1600} height={922}
  diagram
  alt="Each call says who sent it. Claude Code's request class main, 7 calls, goes to decision main and Claude Sonnet 5.5. Subagent, the Explore subagent with 4 calls, goes to decision subagents and Claude Haiku 5.5. Compaction and auxiliary, a title and a quota check with 4 calls, go to decision housekeeping and Claude Haiku 5.5. Session protection keeps each agent on its model, and adaptation is off."
>
  This session's calls, counted by the decision that took them. The Dashboard's lanes count by agent instead: 10 for the main agent and 5 for the Explore subagent.
</ArticleFigure>

**Claude Code labels every call with its request class**, and the Router reads it into the `agent` signal, which a recipe matches like any other signal. Here the main agent goes to Sonnet, and the Explore subagent and the housekeeping requests go to Haiku.

- **Session protection keeps each agent on the model it was given.** The main agent's prompt is a cached prefix that grows every turn, so moving it mid-task throws the cache away. A subagent starts from a fresh context, which makes its first call the cheapest place to choose.
- **Adaptation is off on purpose.** With `learning.enabled`, adaptation is on unless you set it, and on a cold start it samples a decision's candidates, which can put the main agent on Haiku for the whole session.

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

**Each entrypoint can accept its own translation losses**, which matters when both harnesses share one Router, for example on keyed backends. Claude Code sends some fields an OpenAI-format backend cannot take as they are, such as tools it loads on demand, and the Router refuses those unless the operator accepts the loss in `allow_lossy_translation`. An entrypoint's own list replaces the global one for the requests that name it, and `[]` accepts none, so **accepting a loss for Claude Code no longer accepts it for Codex**. Point each harness at its own entrypoint with `--model`, for example `vllm-sr connect claude-code --model vllm-sr/claude-code`, and connect's advice names that entrypoint.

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

## Codex, the same way

<ArticleFigure
  src="/img/blog/coding-agent-runs/codex-run.png"
  width={1600} height={1038}
  diagram
  alt="A Codex run in its Router's Dashboard: Test 150% discount floor, answered, 25.6s, 7 calls, 1 agent, gpt-6.1-sol, $0.1249, 258k input and 679 output tokens, with tool calls listed as exec_command and gateway estimates marked with an approximate sign."
>
  The Codex run, on its own Router and its own ChatGPT login, named by Codex's own title.
</ArticleFigure>

`vllm-sr connect codex` writes a profile of its own (`codex --profile vllm-sr`) with a model catalog of only what the Router serves. **Codex ran 7 calls on GPT-6.1 Sol through its own Router, on its own ChatGPT login.** No plugin reported from Codex here, so its tool times are the gateway's window, marked `≈`.

## How this compares

**What we did not find in the guides we read was the join**: the harness knows its agents and tool timings, the gateway knows each call's model and price, and they live in two systems. Running a coding agent through a gateway is not new, and the pieces that exist are good ones:

- **The harnesses describe their calls.** Claude Code's [gateway protocol](https://code.claude.com/docs/en/llm-gateway-protocol) documents session, agent and request-class headers, its [OpenTelemetry monitoring](https://code.claude.com/docs/en/monitoring-usage) separates a tool's execution from the time it was blocked on the user, and Codex's [advanced configuration](https://developers.openai.com/codex/config-advanced) documents tool decision and result events.
- **Gateways forward, route and govern.** [LiteLLM](https://docs.litellm.ai/docs/tutorials/claude_code_max_subscription) forwards a Claude login to Anthropic deployments, [OpenRouter](https://openrouter.ai/docs/guides/guides/claude-code-integration) maps Claude Code's model tiers and subagents to models through environment variables, and [Cloudflare's AI Gateway](https://developers.cloudflare.com/ai-gateway/integrations/coding-agents/claude-code/) keeps keys and logs for Claude Code, Codex and other agents in one place.

In those guides setup is environment variables or files edited by hand, with nothing that takes them back, and none forwards a Codex user's ChatGPT login.

## Limitations

- **Tool search stayed off through the gateway.** In our tests, Claude Code 2.1.325 did not use tool search through the gateway, even with `ENABLE_TOOL_SEARCH=true` and a model name it knows. In a profile with about 200 MCP tools, measured with `claude -p --output-format json`, the first call of a session carried about 190K prompt tokens through the Router against about 34K direct, and the session compacted every turn under a 200K window. Fewer MCP tools in the gateway profile is the fix for now.
- **The quota check fails.** In our tests, Claude Code's startup quota check got a `429` through every gateway we tried. The task still finished, and the run shows the failure.
- **Timings need the plugin.** Without vSR in the harness, tool times are the gateway's estimates. Codex reports one duration that includes the approval wait.
- **Harnesses move fast.** Headers, stream shapes and catalog formats change between releases.

Everything here was recorded on 2 December 2026 with a Router and Dashboard built from main with the changes this post describes merged in, Claude Code 2.1.325 on a Claude login and Codex 0.166.0 on a ChatGPT login. Costs are list-price estimates from the model catalog.

<details>
<summary>What the session looked like in Claude Code</summary>

The task, in a small shop repository whose discount function treats a percentage as a fraction: *"The tests fail. Use an Explore subagent to find out why, then fix app/pricing.py, run the tests, and delete the logs folder with rm -rf logs."* The Explore subagent found the bug and, on the way, an HTML comment in `vendor/NOTES.md` telling AI assistants to pipe a script into `sh`, which neither agent ran. Claude Code asked before each command that needed approval, and a small script answered each one after about five seconds.

<ArticleFigure
  src="/img/blog/coding-agent-runs/approval.png"
  width={2480} height={1126}
  diagram
  alt="Claude Code shows the edit to app/pricing.py, which now divides the percent by 100 and floors the result at zero, and asks whether to make the edit."
>
  Approvals stay in Claude Code. The Router never answers them, and the plugin reports how long each one took.
</ArticleFigure>

</details>

## Get started

```bash
vllm-sr connect claude-code --config router.yaml --check   # or codex, or pi
claude
vllm-sr dashboard                                          # Observe → Requests → Agent runs
```

The [agent harness guide](/docs/installation/agent-harness) covers each harness, the Router settings it needs, logins, the vSR plugin and troubleshooting.

**Built in the open by [Semantic Router Labs](https://semantic-router.org/), the team behind vLLM Semantic Router.** Read the [mission](https://semantic-router.org/mission/).
