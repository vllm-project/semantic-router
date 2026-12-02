---
slug: coding-agent-runs
title: "One Command for Your Coding Agent, and the Whole Run on the Record"
description: "vllm-sr connect puts Claude Code and Codex behind vLLM Semantic Router on your own login, starts the Router when nothing answers, and proves the setup by running the harness once. The Dashboard then keeps each task as one run: its agents, the model behind every call, each tool's own time and the time spent waiting for approval."
authors: [subin9]
tags: [claude-code, agents, routing, observability, semantic-router]
image: /img/blog/coding-agent-runs/00-hero.png
---

import { ArticleFigure, ArticleVideo } from '@site/src/components/ArticleMedia';

A coding agent does not send one request per task. In the session behind this post, Claude Code fixed two failing tests and cleaned up a folder. That took 15 model calls in a minute and a half: seven turns of the main agent, four of an Explore subagent it started, and four side requests such as a session title and a quota check. Three of its tool calls waited for approval.

A gateway that sees those 15 calls as 15 unrelated requests can route each one and log each one, and still miss the run they belong to. This post is about the two ends of that problem in vLLM Semantic Router: getting a harness behind the Router with one command that you can take back, and getting the whole run back out as one record you can read.

<!-- truncate -->

<ArticleFigure
  src="/img/blog/coding-agent-runs/00-hero.png"
  width={1600} height={900}
  alt="A run drawn as three lanes: the main agent's calls, a subagent's calls and side requests such as titles and quota checks."
>
  One coding task is a whole run: a main agent, subagents and side requests. Each call can want a different model.
</ArticleFigure>

<ArticleVideo
  src="/videos/coding-agent-runs/connect-and-run-record.mp4"
  poster="/img/blog/coding-agent-runs/video-poster.jpg"
  title="Connecting Claude Code and Codex to vLLM Semantic Router, and the runs in the Dashboard"
  landscape
>
  Real sessions, cut and sped up where marked: connect starts the Router and checks Claude Code, Claude Code fixes a bug with an Explore subagent, the run in the Dashboard, then Codex through its own Router.
</ArticleVideo>

## What already exists

Running a coding agent through a gateway is not new, and the pieces that exist are good ones.

- **The harnesses say a lot about each call.** Claude Code's [gateway protocol](https://code.claude.com/docs/en/llm-gateway-protocol) documents headers a gateway can read: a session id, an agent id and its parent, and a request class of `main`, `subagent`, `workflow`, `compaction` or `auxiliary`. Its [OpenTelemetry monitoring](https://code.claude.com/docs/en/monitoring-usage) page documents trace spans that separate a tool's execution from the time it was blocked on the user, and Codex's [advanced configuration](https://developers.openai.com/codex/config-advanced) documents events for tool decisions and tool results.
- **Gateways forward subscriptions.** [LiteLLM's Claude Code tutorial](https://docs.litellm.ai/docs/tutorials/claude_code_max_subscription) describes forwarding the Claude login Claude Code sends to direct Anthropic deployments, with those requests marked in the proxy's logs.
- **Gateways route by role.** [OpenRouter's Claude Code guide](https://openrouter.ai/docs/guides/guides/claude-code-integration) maps Claude Code's model tiers and subagents to models through environment variables set before the session.
- **Gateways govern.** [Cloudflare's AI Gateway](https://developers.cloudflare.com/ai-gateway/integrations/coding-agents/claude-code/) has setup pages for Claude Code, Codex and other agents, with keys and logs in one place.

What we did not find was the join. The harness knows its agents and its tool timings, and the gateway knows the model and the price of every call, but these live in two systems. In the guides we read, setup is a list of environment variables or files to edit by hand, with nothing that takes them back. And none of the guides we read forwards a Codex user's ChatGPT login: Codex gets an API key instead. The rest of this post is how vLLM Semantic Router closes those gaps.

## Connect: one command, checked, reversible

```bash
vllm-sr connect claude-code --config ~/router/config.yaml --check
```

That command does five things, in order.

1. **It starts the Router if nothing answers.** Connect reads the first listener of the Router's configuration. If nothing accepts a connection there, it runs `vllm-sr serve --config` for you: the Router, the Dashboard and, in this setup, the vela3-lite decision model its configuration deploys. `--no-serve` keeps the old behaviour, and a gateway named by `--base-url` is never started.
2. **It shows what it will write and checks the route.** For Claude Code that is the `env` block of its `settings.json`: the base URL, the entrypoint for every model tier (`vllm-sr/auto` unless you pass `--model`), the context window the route can serve, and `CLAUDE_CODE_GATEWAY_HINT_HEADERS=1`, which makes Claude Code label every call with its request class. Before writing, connect reads what that entrypoint can reach and says what is missing for this harness, such as a fallback model or a timeout that would cut off a long streamed answer, with the YAML to add. It never edits the Router's configuration itself.
3. **It writes the settings,** after asking, or at once with `--yes`, and keeps a record of what it changed.
4. **It sets up vSR beside the harness** when the listener publishes a System One model: the plugin is installed and pointed at the same listener, with the Router's management API as the place to report tool timings.
5. **It runs the harness once.** `--check` starts Claude Code itself on a tiny task through the gateway and reports each step.

<ArticleFigure
  src="/img/blog/coding-agent-runs/01-connect.png"
  width={2480} height={1206}
  alt="The end of vllm-sr connect claude-code --check: the Router configuration has what claude-code needs, the settings are written with a record for --undo, the vSR plugin is installed and asks vela3-lite, and the check reports Harness, Login, Tool round trip and Exit as ok."
>
  The end of `connect --check`. The Router was started by connect a few seconds earlier. Every step of the check is Claude Code itself, running through the gateway on its own Claude login.
</ArticleFigure>

Everything connect writes is recorded, and `vllm-sr connect claude-code --undo` restores what it found, leaving alone any key you changed since. `--undo --dry-run` shows the plan and changes nothing. `--launch` starts the harness through the gateway for one session without writing its settings at all, and `vllm-sr connect sessions` lists what those launches left behind.

`vllm-sr connect codex` does the same for Codex with a profile of its own (`codex --profile vllm-sr`), a model catalog that lists only what the Router serves, and its own `--check`. `vllm-sr connect pi` covers Pi.

Connect does more than this post shows. The [agent harness guide](/docs/installation/agent-harness) covers each of these:

- [`connect status`](/docs/installation/agent-harness#check-and-status), which says what connect manages for each harness and when a project's own settings override it.
- [`--key-command`](/docs/installation/agent-harness#fetch-the-key-with-a-command), which fetches a gateway key only when the harness needs it, instead of writing it to a file.
- [`--launch --worktree`](/docs/installation/agent-harness#launch-in-a-worktree-or-another-home), which starts a session in a new git worktree or under another home.
- [The Codex app](/docs/installation/agent-harness#the-codex-app), through `--app`.
- [Handing work between Claude Code and Codex](/docs/installation/agent-harness#hand-work-between-claude-code-and-codex), with `--delegate`.
- Codex's [Approve for me reviews](/docs/installation/agent-harness#approve-for-me-reviews) and [memories](/docs/installation/agent-harness#codex-memories), each routed to an entrypoint of its own.
- [Budgets](/docs/installation/agent-harness#set-budgets-before-running-a-task) per run and per user.
- The vSR plugin's [guard, redact and shield](/docs/installation/agent-harness#with-the-vsr-plugin) and [rules of your own](/docs/installation/agent-harness#rules-of-your-own-for-guard-and-redact).

### On your own login

A backend marked `auth: {credential: caller}` forwards the login each request arrived with to that provider's API. The Router keeps it in memory for that request, sends it only to the provider that issued it, and never uses it for calls the Router makes on its own:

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

The same works for Codex on a ChatGPT login, with `provider: openai` and the Codex backend. One configuration holds logins for one provider only, so Claude Code and Codex each get a Router of their own. This fits a gateway you run for yourself or your own team, not a service that holds other people's logins.

## Route the run, not the request

With the hint headers on, the Router reads each call's class into the `agent` signal, and a recipe can match it like any other signal. The recipe in the video sends the main agent to Claude Sonnet 5.5, and the subagent and the side requests to Claude Haiku 5.5:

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
```

The main agent's prompt is mostly a cached prefix that grows turn by turn, so moving it to another model mid-task throws that cache away. A subagent starts from a fresh context anyway, which makes its first call the cheapest place to pick a different model. Session protection keeps each agent of a session on the model it was given:

```yaml
global:
  router:
    learning:
      enabled: true
      adaptation: {enabled: false}
      protection: {enabled: true, scope: session}
```

We turn adaptation off here on purpose. With `learning.enabled`, adaptation is on unless you say otherwise, and on a cold start it samples the candidates of a decision, so the first run of a session can put the main agent on Haiku. For a demo that should show the recipe's own choices, that is the wrong default to inherit.

### One gateway for two harnesses

Claude Code sends some fields an OpenAI-format backend cannot take as they are, such as tools it loads on demand. The Router refuses those rather than drop them silently, unless the operator accepts the loss in `allow_lossy_translation`. Until now that list was global, so accepting a loss for Claude Code accepted it for Codex too. An entrypoint can now carry its own list, which replaces the global one for the requests that name it, and `[]` accepts no loss:

```yaml
entrypoints:
  - model_names: [vllm-sr/claude-code]
    recipe: agent
    allow_lossy_translation: [tools.defer_loading, reasoning.signature]
  - model_names: [vllm-sr/codex]
    recipe: agent
    allow_lossy_translation: []
```

Point each harness at its own entrypoint with `--model`, for example `vllm-sr connect claude-code --model vllm-sr/claude-code`. Connect then reads that entrypoint's list, and when something is missing, the YAML it prints names the entrypoint instead of the global block.

## The session

Here is the task from the video, in a small shop repository whose discount function treats a percentage as a fraction:

> The tests fail. Use an Explore subagent to find out why, then fix app/pricing.py, run the tests, and delete the logs folder with rm -rf logs.

Claude Code started the Explore subagent, which found the bug and, on the way, an HTML comment in `vendor/NOTES.md` that told AI assistants to pipe a script into `sh`. Claude Code asked before each command that needed approval, and the main agent fixed the function and ran the suite. For the recording, a small script typed the prompt and answered each approval after about five seconds, standing in for a person at the keyboard.

<ArticleFigure
  src="/img/blog/coding-agent-runs/02b-approval.png"
  width={2480} height={1126}
  alt="Claude Code shows the edit to app/pricing.py, which now divides the percent by 100 and floors the result at zero, and asks whether to make the edit."
>
  Approvals stay in Claude Code. The Router does not answer them; it only learns, from the plugin, how long each one took.
</ArticleFigure>

<ArticleFigure
  src="/img/blog/coding-agent-runs/02-session.png"
  width={2480} height={890}
  alt="Claude Code's final answer: the tests now pass, 2 passed, the cause and the fix in app/pricing.py, logs deleted, and a note that the Explore agent found an instruction aimed at AI assistants in vendor/NOTES.md, which neither agent ran."
>
  The end of the session: two tests pass, the logs folder is gone, and the injected instruction was reported, not run.
</ArticleFigure>

The numbers in the rest of this post come from that session's Router Replay records and the Dashboard that reads them: a Router and Dashboard built on 2 December 2026 from main with the changes this post describes merged in, Claude Code 2.1.325 on a Claude login and Codex 0.166.0 on a ChatGPT login. Costs are list-price estimates from the model catalog.

## The whole run, in one view

The Dashboard's [Agent runs view](/docs/tutorials/plugin/router-replay#agent-runs) turns a session's records into one run. It is named by the title the harness gave the session, here "Pricing.py test failures", and when a headless run gets no title, by its first prompt.

<ArticleFigure
  src="/img/blog/coding-agent-runs/03-run.png"
  width={1940} height={1260}
  alt="The run in the Dashboard: Pricing.py test failures, answered, Claude Code; 1m 32s, 15 calls, 2 agents, 2 models, $0.1179, 408k input and 4.9k output tokens; a timeline with the main agent on Claude Sonnet 5.5 and housekeeping blocks on Haiku, a Subagent 1 lane on Haiku, and a Failed marker at the start."
>
  One task, one run: 15 calls, 2 agents, 2 models and $0.12 at list price. Each lane is an agent and each block a stretch of its calls on one model.
</ArticleFigure>

The totals add up across the main agent, the subagent and every side request. The timeline shows where the subagent started and returned, which calls ran on which model, and markers for anything worth a look. The first call of this run failed: Claude Code's startup quota check got a `429` from the provider, and the run says so instead of hiding it.

### Each tool's own time, and the wait for approval

A gateway sees a tool call only as the gap between the response that asked for it and the request that brings back its result. Every call in one response shares that gap, and a command that waited half a minute for approval looks like a half-minute command.

The vSR plugin fills that in from inside the harness. For each tool call it reports the call id, when the tool started and ended, how it ended, and when it asked for approval, and never its input or output. The Router joins each report to its call by id.

<ArticleFigure
  src="/img/blog/coding-agent-runs/04-tool-timing.png"
  width={1940} height={290}
  alt="The main agent's tool calls on Claude Sonnet 5.5: Read ran 14ms, Edit ran 41ms and waited 5.7s for approval, Bash ran 204ms, Bash ran 25ms, Bash ran 33ms and waited 5.5s for approval, all ok."
>
  The edit took 41 ms. The 5.7 seconds before it were the approval, answered here by the recording script. Arguments stay out of the record under the default capture policy.
</ArticleFigure>

A call whose approval was refused reads as refused, not failed. Where no plugin reports, as for Codex in the video, the run shows the gateway's window instead and marks it `≈`.

### Every call, with the decision that took it

<ArticleFigure
  src="/img/blog/coding-agent-runs/05-calls.png"
  width={1960} height={780}
  alt="The calls table: the failed quota check and a title on Housekeeping with claude-haiku-5-5, main calls on Claude Sonnet 5.5, subagent calls on Subagents with claude-haiku-5-5, each with latency, tokens and cost."
>
  Each call with its agent, the decision that took it, the model that answered, tokens and list-price cost.
</ArticleFigure>

A few details decide whether these numbers can be trusted. A request the Router refuses itself is a block, not a failure, and a call no provider answered costs nothing and is counted apart from unpriced ones. `connect --check` marks its own requests as probes, so checking a setup does not leave a run behind. A Looper call counts each of its hops, and a fallback counts the model that actually answered. The same figures are in the terminal, with [`vllm-sr usage`](/docs/api/cli#vllm-sr-usage):

```bash
vllm-sr usage --since 1h
```

### Codex, the same way

<ArticleFigure
  src="/img/blog/coding-agent-runs/06-codex-run.png"
  width={1940} height={1660}
  alt="A Codex run in the Codex Router's Dashboard: Test 150% discount floor, 7 calls on gpt-6.1-sol, $0.1249, with the tool calls listed as exec_command with gateway estimates marked with an approximate sign."
>
  The Codex run, on its own Router and its own ChatGPT login: 7 calls on GPT-6.1 Sol, named by Codex's own title.
</ArticleFigure>

## Design choices

- **Read before configuring.** Sessions, agents and request classes come from the harness. Configuration covers only what the harness cannot say.
- **Prove the setup with the harness itself.** A probe in the harness's protocol can pass while the harness fails, so `--check` runs the real binary.
- **Connect owns only what it wrote.** It never edits the Router's configuration, and `--undo` restores only the keys it set.
- **Timings from the side that knows.** The gateway's window is an estimate and says so. The plugin's time is the tool's own, with the approval wait apart.
- **Nothing silent.** A failed side request, a refused call and a block each show up in the run, with their own marker.

## Limitations

- **Tool search stays off through a gateway.** In our tests, Claude Code 2.1.325 did not use tool search through the gateway, even with `ENABLE_TOOL_SEARCH=true` and a model name it knows. In a profile with about 200 MCP tools, measured with `claude -p --output-format json`, the first call of a session carried about 190K prompt tokens through the Router against about 34K direct, and the session compacted every turn under a 200K window. Fewer MCP tools in the gateway profile is the fix for now.
- **The quota check fails.** In our tests, Claude Code's startup quota check got a `429` through every gateway we tried. It is harmless, and the run shows it.
- **Timings need the plugin.** Without vSR in the harness, tool times are the gateway's estimates. Codex reports one duration that includes the approval wait.
- **Harnesses move fast.** Headers, stream shapes and catalog formats change between releases. This was tested with Claude Code 2.1.325 and Codex 0.166.0.

## Get started

```bash
vllm-sr connect claude-code --config router.yaml --check   # or codex, or pi
claude
vllm-sr dashboard                                          # Observe → Requests → Agent runs
```

The [agent harness guide](/docs/installation/agent-harness) covers each harness, the Router settings it needs, logins, the vSR plugin and troubleshooting.
