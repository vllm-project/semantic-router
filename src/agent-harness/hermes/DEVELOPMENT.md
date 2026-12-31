# Developing the Hermes delegation plugin

## Where routing happens

- `__init__.py` registers a [delegation provider](https://hermesagent.com/docs/developer-guide/delegation-provider-plugin),
  seven read-only event handlers and the `/vsr` command.
- `vsr_commands.py` reads saved settings through the SDK's backend service.
  Status validates them locally. Doctor probes an active configuration with a
  fixed goal. It reports model responses and HTTP status codes from public
  SDK events for the command session. The last 32 sessions are kept separately
  from child receipts. Ignore stale request times and hide ambiguous outcomes.
  Preview calls the same `decide` function
  as `route_task` without creating a child or writing to the activity view.
- `vsr_routing.py` sends one choice question per new task. A valid answer
  has complete input coverage, a known choice and a finite confidence in
  [0, 1]. The label carries the intended model and any reason for using
  the default. Only local settings supply provider and model IDs.
- `vsr_activity.py` keeps at most 128 child records and the last batch for
  each of 32 parent sessions. Match skill, model and turn events by child
  session ID and task ID. Count skills only while the child is active.
  A model response arriving after stop also needs a turn ID and a request
  start time. The receipt must independently identify that child by parent
  session and subagent ID. Duplicate matches stay unknown.
  Control actions such as `delegate_task(action="list")`
  leave the last batch intact.

## Fast checks

From the repository root, with Python 3.10 or newer, run the suite used by
`make agent-plugins-test`. It uses a loopback HTTP server and synthetic events.

```sh
python3 -m unittest discover -s src/agent-harness/hermes/tests -v
```

## Use a local checkout

The [Quick demo](README.md#quick-demo) loads the current source directly.
It creates sample skills in a temporary home, starts a loopback provider
and runs the interactive Hermes CLI. Enter `demo` to exercise the real
delegation tool and `skill_view`. The scripted parent checks both task
receipts before reporting the completed lookup and the unfinished audit.
Try `/vsr preview Check this` for the low-confidence default and confirm
that `/vsr` still shows the original batch.

To test uncommitted changes with real models, use a new trial profile
and take the backup described in [Install](README.md#install). Instead
of installing the committed version, link a trusted checkout. Stop if
the destination exists.

```sh
plugin="$PWD/src/agent-harness/hermes"
profile="$HOME/.hermes/profiles/vsr-trial"
hermes -p vsr-trial plugins validate "$plugin" --require-sdk &&
  mkdir -p "$profile/plugins" &&
  ln -sT "$plugin" "$profile/plugins/vsr"
```

Add `vsr` to `plugins.enabled` in that profile's config, preserving other
entries. Continue with the runtime and delegation settings in the README.
The link loads live Python code. To roll back, exit the trial, restore
the saved config, then unlink only the symlink you created.

```sh
link="$profile/plugins/vsr"
if [ -L "$link" ] && [ "$(readlink "$link")" = "$plugin" ]; then
  unlink "$link"
fi
```

## Run real Hermes

Use [Hermes v1.1.2](https://github.com/NousResearch/hermes-agent/tree/d8778557d325ba4ad5c7da02ec9717c7e7b72e66)
on Linux. Put its `hermes` executable on `PATH` and run the SDK test with
that release's Python environment. The SDK tests inject hook events and run
slash commands through `TestHost`. A loopback fixture checks the goal sent
by preview, both choices, fallback reasons and the previous report. The
CLI script launches real `hermes chat --cli -Q -q` processes.

```sh
plugin=src/agent-harness/hermes
hermes plugins manifest "$plugin" --check
hermes plugins validate "$plugin" --require-sdk
(cd src/agent-harness && python3 -m unittest -v hermes.tests.sdk_smoke)
python3 "$plugin/tests/smoke.py"
```

Each CLI case uses a fresh home, a synthetic skill and an OpenAI-compatible
recording server on loopback. The server issues a batch of two tasks and
identifies the children by their synthetic input independently of model and
arrival order. It records the model on each request, including the tool
follow-up after `skill_view` and the parent request after `delegate_task`.
The assertions also inspect the actual delegation results sent to the parent.
The parent tool schema must contain the routing hint only when the vSR
backend is enabled.

| Case | First child | Second child |
| --- | --- | --- |
| Lookup, then investigation | light | strong |
| Reversed | strong | light |
| HTTP 503 for one decision | strong, marked default | light |
| HTTP 402 from the light generation provider | light, then backup | strong |
| Plugin enabled, default backend | parent | parent |
| Plugin disabled | parent | parent |

The parent stays on `fixture-parent` throughout. The 402 case checks that
Hermes reports `fallback_activated` and the backup model while the route label
still names the intended light model. Both baseline cases make zero decision
requests and omit the vSR hint from the delegation tool description.

## CPU decision smoke

With the same Hermes environment, run the following in separate terminals
and wait for a healthy runtime before the second command.

```sh
vllm-srun serve vllm-sr/vela3.1-pico-150m --device cpu --threads 2 \
  --host 127.0.0.1 --port 8100 --result-cache-entries 0
```

```sh
python3 src/agent-harness/hermes/tests/smoke.py --cpu-port 8100
```

In a local run using model revision
`dad77ad7a83c884b3e608a58c13cf25beba00803`, the lookup went to
`fixture-light` and the race investigation to `fixture-strong`. A second batch
paired a short diagnosis in Chinese with a longer two-field lookup in
English. They went to `fixture-strong` and `fixture-light`, respectively.
A third batch used the [recipe comparison](README.md#try-a-recipe-comparison)
goals. Pico sent the model ID lookup to `fixture-light` and the deployment
comparison to `fixture-strong`. All six children kept their model on the
following tool turn. Only the decision model was real. The recorder checks
dispatch and tool continuity. It does not read recipes, generate answers
or measure cost or parent rework.

### Check the slash commands

In a fresh profile, follow the [chat walkthrough](README.md#try-it-in-a-chat).
Count requests after Hermes finishes startup. `/vsr status` should add none.
With valid settings and vSR selected, each doctor or preview invocation
should add just one `POST /v1/decisions` and no generation requests. Compare
`/vsr` and `/vsr details` before and after. Both reports should be unchanged.
An HTTP 401 from the decision service must stay on the decision line, even
when no generation request has been observed yet.
Repeat after a real delegation, including a preview with the runtime offline.

With the Pico revision above and `min_confidence: 0.5`, the port lookup
selected `light` (0.9727) and the retry investigation selected `strong`
(0.9119) in one CPU run. A local recording provider then requested both
goals verbatim in one `delegate_task` call. The two decision payloads
matched the previews and the children used the corresponding models.
These scores are observations. The deterministic SDK tests cover the
threshold boundary independently of the model.

## Skill experiment and background limits

In a disposable profile, let both children read the same synthetic skill with
`skill_view`. Have the lookup child patch it with `skill_manage` and read it
again. In one run the investigation read first. This is the redacted event
order, with aliases for child IDs.

```text
route_task       A light
route_task       B strong
skill.loaded     B reused=false reuse_after_patch=false
skill.loaded     A reused=true  reuse_after_patch=false
skill.patched    A
skill.loaded     A reused=true  reuse_after_patch=true
```

Hermes supplied the child session and task IDs on these loads. The flags
describe that skill's use across the profile. They arrived after both route
choices. In particular, `reused=true` does not establish that this child
previously used the skill, or that the skill helped.

## Verify child completion

Hermes can return `status=completed` for a child that exhausted its turn
budget and still produced a summary. For foreground results, check
`exit_reason` and `truncated` alongside `status`. Only a normal exit with
a completed status and no truncation counts as `completed`.

In the interactive CLI, Hermes can return background handles even for a
foreground request. Have one child use its full budget without delivering
a final answer and let the other answer normally. Run `/vsr details` after both
stop. A loopback run produced this view with shortened handles.

```text
Background delegation | intent and fallback unknown
A [stopped] observed fixture-light | skills unknown | incomplete
B [stopped] observed fixture-strong | skills unknown | completed
```

The stop event can establish failure, but a normal stop alone leaves
completion unknown. Match `turn.end` to the child's session and task IDs.
When model responses are available, use the turn ID of the most recently
started request so a delayed callback cannot select a previous answer.
If two turns end but their requests cannot be ordered, leave completion
unknown. A turn end can arrive before or after the stop. Continuing a
child clears the previous outcome and requires fresh evidence for the
new turn. Hermes 1.1.2 can omit `turn.end` when persistence is disabled.
In that case a normal stop still shows `completion unknown`. The plugin
never reads the child's answer to infer completion.

A dispatch handle has no per-child route receipt. The provider gets a goal,
context and batch index before Hermes assigns the child IDs. The command
therefore reports the last observed response model (or the request model
if absent) and leaves intent and fallback unknown. It uses the saved backend
for background visibility. Start a new session after changing backends.
Process restarts, missing IDs and late events can leave gaps.

For a mixed batch, Hermes lists refused tasks separately. To check this in
a disposable profile, set an invalid reasoning effort on the light route
and keep the strong route valid. Confirm that status, doctor and preview
identify the affected setting without echoing its value. The advisory
uses v1.1.2's known levels and leaves route validation to Hermes.
The lookup should appear as `#0 refused`
alongside the investigation's handle. Continue the stopped investigation
and read a second skill. Counts carry over only when the parent, child
session and subagent IDs still match uniquely. A repeated view of an
unchanged skill can return a stub with no new `loaded` event.
