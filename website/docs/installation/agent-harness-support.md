---
title: Agent harness support
sidebar_label: Harness support
description: The twelve checks an agent harness passes to be Supported, where each harness stands today, and how to add a harness.
---

import AgentMatrix from './_agent-matrix.md';
import Matrix from './_harness-support-matrix.md';

# Agent harness support

To connect a harness, see [Connect your agent](agent-harness). This page is
for checking how well a harness is supported, and for contributors adding one.

vLLM Semantic Router supports an agent harness when it passes twelve checks:
three for connecting it, six for the Router reading its requests, one for its
API and two for proof. Each check is done, open, or not applicable with a note
saying why. A done check names its evidence: a test in this repository, a docs
page and the harness versions it was checked with.

## The twelve checks

| # | Check | Layer | Done when |
| --- | --- | --- | --- |
| 1 | One-command connect | Connect | `vllm-sr connect <harness>` writes the harness's settings, with a dry run, an undo to the exact bytes, and a status. |
| 2 | Self-check | Connect | The probes pass, `--check` runs the harness itself on the settings connect wrote, and `--launch` starts it where the harness can. |
| 3 | Limits, model names and tools | Connect | The context and output limits are set, the model names the harness picks itself reach the entrypoint, and tools the Router can't serve are off. |
| 4 | Harness identity | Recognition | The Router knows the harness, so `agent` signal rules can name it. |
| 5 | Session | Recognition | Each session has its own routing memory and keeps its step. |
| 6 | Subagents | Recognition | Each subagent has a session of its own. Not applicable to a harness that runs no subagents. |
| 7 | Housekeeping calls | Recognition | Titles and compactions are classed, sent small, and never move the step. |
| 8 | Harness-written turns | Recognition | Reports, reminders, notifications and command echoes the harness writes are held, not decided. |
| 9 | Compaction continuity | Recognition | A compacted session keeps its routing memory and step. |
| 10 | API | Protocol | The harness's API is translated to any backend. |
| 11 | Recipes | Proof | Every routing recipe, in every style it supports, passes connect's configuration check with no finding. |
| 12 | Recording | Proof | A recording of a real session from an official install is replayed in CI for each version tested. |

A harness is **Supported** when every check is done or not applicable, and in
**Preview** when connect (1) and identity (4) are done. A harness at neither
level isn't listed.

## Support today

`recipes/tools/build.py support-matrix` generates this table from the harness
files, `recipes/harnesses/*.yaml`, and CI fails when it's stale. Each cell
links the docs for that check; the harness file names the test and the
versions behind it.

<Matrix />

## Which models a harness works on

Two providers with the same API still differ in what they take: one refuses a
field another needs. `TestAgentMatrix`, in `src/semantic-router/pkg/extproc`,
runs sessions of a harness on each kind of provider and checks every request
and reply:

- the provider takes the request;
- the harness can read the reply;
- nothing is lost on the way and nothing is made up;
- a tool loop stays on the model it began on;
- the provider can read the prompt from its cache.

A session is one instruction with its tool calls, an instruction with parallel
calls, two instructions, or two of which another model takes the second, each
streamed and not. The harnesses are simulated from their
recordings and their source, and the providers from their documentation and
from errors they are known to return, so no model is called.

<AgentMatrix />

"Gemini behind a gateway" has its thought signature in the tool call's id. "Open
model" is one that shows its reasoning, such as DeepSeek or Kimi, by the rules
of its own API.

The models have [`sealed_reasoning`](protocol-compatibility#reasoning-that-the-client-carries).
Without it a session works as well, but with a client of another API the model misses
what it thought before.

A known gap has a number in its cell and stands below the table. The test fails when a
new one opens, and when one closes. To update the table, run this in
`src/semantic-router`:

```bash
go test ./pkg/extproc -run TestAgentMatrixTable -update-agent-matrix
```

## Add a harness

A new harness, or a new version of one, takes the same steps.

1. **Record a real session.** Install the harness from its official package
   in a directory of its own. Run it from an empty home with a placeholder key
   and no login, with outbound connections only to a loopback recorder that
   answers with scripted tool calls and summaries, on synthetic tasks. Use the
   settings `vllm-sr connect` writes. Cover its tool loops, a subagent where
   it has one, its titles, a compaction and the turns it writes into the
   conversation. Scrub ids, paths, hosts and dates, label every request with
   what the Router must read from it, and add the file beside the other
   recordings in `e2e/testcases/testdata/agent_clients/sessions/`, with its
   copy for the Router's unit tests. That folder's README gives the format.
   A login can live outside the home: Copilot CLI reads one from the desktop
   keyring, so run without a session bus and check the harness's log for an
   account. Add the harness id to `agentHarnessIDs` in
   `e2e/testcases/agent_harness_recordings_test.go`, and its housekeeping,
   subagent and call decisions to the `agent-harnesses` profile's
   `values.yaml`.
2. **Make the Router read it (checks 4–9).** In `src/semantic-router/pkg/extproc`,
   `TestRecordedHarnessSessionsAreRecognized` checks each request's harness,
   role, class, turn kind, session and agent, and
   `TestRecordedHarnessSessionsHoldTheirSteps` checks what protection holds.
   A request either test fails on is a gap. Teach the Router that format with
   a unit test of its own, and describe what the harness sends on the
   [agent signal](../tutorials/signal/heuristic/agent#what-each-harness-sends),
   [protection](../tutorials/learning/protection) and
   [session identification](../api/session-identification) pages. The
   `agent-harnesses` e2e profile replays every recording through the gateway
   in CI, which is check 12.
3. **Write the harness file.** `recipes/harnesses/<id>.yaml` says how the
   Router knows the harness (`identity`, `router_id`), what connect runs
   (`connect`), what the harness needs from the Router (`router`: the identity
   it declares, fields a translation can't keep, limits), and its `support`
   checks, each with its status, a note, and its evidence: the test, a docs
   anchor and the versions. `recipes/SCHEMA.md` describes every field.
4. **Connect it (checks 1–3 and 10).** `vllm-sr connect <harness>` writes
   the harness's settings; its `--check` runs the probes, which speak the
   harness's own API through the Router, and the harness itself.
5. **Run the CI matrix (check 11).** `src/vllm-sr/tests/test_recipe_connect_matrix.py`
   runs connect's configuration check for the harness on every routing recipe
   in every style.
6. **Regenerate and check.** Run `python recipes/tools/build.py support-matrix`
   to update the table, and `python recipes/tools/check.py --evidence` to
   check that every test and docs page the evidence names exists. The level
   follows from the checks.
