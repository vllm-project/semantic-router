# vSR for Hermes Agent

Keep your usual model in the parent chat. When Hermes calls `delegate_task`,
this plugin asks a System One model how difficult each new child's goal is.
A lookup and a cross-file investigation in the same batch can go to different
models. Each child keeps its route through its tool calls.

To try this with a local recording provider and no model account, start with
the [CLI smoke test](DEVELOPMENT.md#run-real-hermes).

## Install

Tested on Linux with [Hermes Agent v1.1.2](https://github.com/NousResearch/hermes-agent/tree/d8778557d325ba4ad5c7da02ec9717c7e7b72e66).
This plugin uses the Hermes Python SDK and the standard library. You need
two separate services. A local decision model selects the route. Your
Hermes profile supplies the models that answer the parent and child tasks.

For a new profile, run `hermes -p <profile> model` in your shell. Choose a
tool-capable parent, the right provider region and credentials for **that
profile**. Test a short message in a new chat. This can use provider quota.
With StepFun Step Plan, for example, use `step-5` for the parent and strong
route and `step-3.7-flash` for the light route. Leave keys out of vSR settings.
If the gateway says it has no usable credentials, reopen the picker for that
profile. A key available only to the shell may be missing in the gateway.

1. Start the decision runtime in a separate terminal. Wait for `GET /health`
   to return 200 before trying delegation. The first start may download weights.

   ```sh
   vllm-srun serve vllm-sr/vela3.1-pico-150m --device cpu --threads 2 \
     --host 127.0.0.1 --port 8100
   ```

2. From the root of a trusted checkout, validate the plugin and link it into
   the profile. The link points to live Python code. Keep this checkout in
   place. If the destination already exists, inspect it before proceeding.

   ```sh
   plugin="$PWD/src/agent-harness/hermes"
   home="${HERMES_HOME:-$HOME/.hermes}"
   # For a named profile, use its directory instead, e.g.:
   # home="$HOME/.hermes/profiles/vsr-trial"
   hermes plugins validate "$plugin" --require-sdk
   mkdir -p "$home/plugins"
   ln -sT "$plugin" "$home/plugins/vsr"
   ```

3. Merge these settings into that profile's `config.yaml`. Preserve other
   enabled plugins and save the old `delegation.backend` for rollback. Replace
   the two example model IDs with models your Hermes provider serves. Omit
   `reasoning_effort` for models without effort control.

   ```yaml
   plugins:
     enabled: [vsr]
   delegation:
     backend: vsr
     backends:
       vsr:
         endpoint: http://127.0.0.1:8100/v1/decisions
         timeout_seconds: 2
         min_confidence: 0.5
         default: strong
         light:
           model: your-light-model
           reasoning_effort: low
         strong:
           model: your-strong-model
           reasoning_effort: high
   ```

   Each route can also name a `provider` already configured in Hermes.
   Hermes resolves credentials and controls any provider fallback. For a
   runtime serving multiple decision models, set `decision_model` beside
   `endpoint` to the desired model ID. Use literal values in this block
   for status, doctor and preview. The Hermes SDK exposes saved settings before
   expanding environment variables.

   For a first trial, set `gateway_mode: inline` directly under `delegation`,
   beside `backend`. The parent then waits for the batch and can summarize
   it in the same turn. Save its old value for rollback. The plugin leaves
   this choice to Hermes.

4. Restart the serving Hermes process if necessary and open a **new chat**
   with delegation enabled, e.g. `hermes -p vsr-trial chat --cli -t delegation`
   for a profile called `vsr-trial`.

## Try it in a chat

Run `/vsr` for a quick introduction, then `/vsr status`. Check the saved
backend, decision model, both child models, default route and confidence
threshold. Status reads local settings and shows whether this chat has a
delegation report. It makes no network calls. If you changed the backend,
start a new chat. Hermes can keep the backend it selected when it built
the current chat's tools.

Run `/vsr doctor`. With a valid, selected vSR backend it sends a single
fixed example to the decision service. If the decision fails, check
`/health`, the endpoint and the decision model ID. Low confidence means
the service answered but the default route won.

The generation line shows the last model attempt observed in this chat.
An HTTP 401 or 403 here points to provider credentials or model access.
A missing key can stop Hermes before any attempt. In that case the line
stays unobserved. Doctor sends no generation requests, reads no keys and
cannot verify access to both child models. Preview these two goals next.

```text
/vsr preview Read the HTTP port from config.yaml
/vsr preview Investigate why concurrent retries produce duplicate writes
```

Preview sends each goal, the difficulty question and the optional decision
model ID to the decision runtime. Keep sensitive text out of goals. Compare
the model's choice and confidence with the route vSR would use. A confidence
below `min_confidence` selects the default. If the runtime is unavailable,
check `GET /health` and the configured `endpoint`, then preview again.
Preview never calls a generation provider, starts a child or replaces the
last delegation report.

For a real batch, send this message in the same chat. This step can use
provider quota.

> Call delegate_task once with two children. Use the two goals verbatim. Goal 1 is "Read the HTTP port from config.yaml". Its context is "The entire config is http: {port: 8801}". Goal 2 is "Investigate why concurrent retries produce duplicate writes". Its context is "Two workers check for an existing key before inserting. The key has no uniqueness constraint." Use only the supplied context. Summarize both results and flag unfinished work.

The parent decides whether to delegate and may rephrase the goals.
Run `/vsr` in the same chat to [inspect the result](#read-a-delegation).

## Describe the work in the goal

The plugin adds a hint to the `delegate_task` description while this backend
is active. Put the operation and expected result in `goal`, and the source
material in `context`. For example, “Read the port in the manifest” and
“Trace which port wins when the CLI overrides the manifest” can use the
same context. A goal like “Check this” hides the difference from the router.

Try representative tasks with each of your child models before choosing
the two routes. Confidence measures the decision model's preference between
the choices. It does not predict whether a child will solve the task.

### Try a recipe comparison

In a Semantic Router checkout, ask Hermes to delegate two read-only tasks
in one batch. Put the paths to the [MOBIUS-1 Flash recipe](../../../recipes/decision-models/vllm-sr/mobius-1-flash.yaml),
[Vela 3.1 Pico recipe](../../../recipes/decision-models/vllm-sr/vela3.1-pico-150m.yaml)
and [MOBIUS runtime catalog](../../model-runtime/vllm_srun/registry/tables/mobius.py)
in the children's context. Use these goals.

1. Read the exact INT4 model_id from the MOBIUS-1 Flash recipe.
2. Compare the two deployment recipes with the runtime memory requirements,
   explain which decision model fits an 8 GiB laptop, and identify what
   remains unverified.

Ask each child to cite the file and key for each claim. When combining the
answers, keep each model's `serving.amd.validated_on` list separate. A device
tested with Pico does not establish support for MOBIUS. Check the INT4
memory requirement in the catalog separately from the recipe's hardware
status. This example requires no MOBIUS deployment. Pico can route both goals.

## Read a delegation

Run `/vsr` in the same session. When Hermes returns a foreground batch, each
line starts with the task index and the outcome, followed by the route.
If the intended and reported models match, the model appears once.
Run `/vsr details` for separate fields and skill counts.

```text
#0 completed | light -> small (low)
#1 incomplete | strong -> large (default, timeout) | Hermes backup (high) [Hermes fallback]
```

In the second example, the decision request timed out, so vSR selected the
configured default. Hermes then reported a provider fallback. In this
example the backup child also ran out of turns. A decision timeout alone
does not imply that the child failed.

A background dispatch may return only child handles.
In that case the view shows each child's last observed model and marks the
intended route and fallback as unknown. If Hermes refuses one task before
launching its siblings, the view also shows its index, for example
`#0 refused`. It omits the raw error.

Check the outcome before relying on the parent's summary. Even a child
that runs out of turns can return text. A background handle marked
`[stopped]` only tells you that execution ended.

| Outcome | What Hermes reported |
| --- | --- |
| `completed` | The child finished normally. Check the answer itself for correctness. |
| `incomplete` | The child reached its limit, failed, timed out or was interrupted. Check any partial work before using it. |
| `completion unknown` | The child is still active or the available events do not establish an outcome. Try `/vsr` again after the child stops. |

Skill counts cover observed loads, reuse and the first reuse after an edit.
Hermes can skip a load when a child reads an unchanged skill again.
They reflect Hermes' lifecycle flags and can include reuse across siblings.
The events arrive after routing and never influence the decision. Missing
or ambiguous evidence is shown as unknown. The view lives in memory and
expires on process restart.

## Limits and data flow

- The runtime receives the **goal** verbatim, the fixed difficulty question
  and an optional decision model ID. Keep sensitive text out of goals. Only
  use trusted endpoints. Plain HTTP is limited to loopback. The plugin
  does not follow redirects or forward the task context, credentials or tool
  history to the decision runtime.
- A timeout, HTTP error, incomplete input, invalid answer or confidence below
  `min_confidence` selects `default` for that child. The label distinguishes a
  local socket timeout from a decision deadline reported in an answer.
  Hermes asks for routes sequentially. `timeout_seconds` sets the socket
  timeout to at most 30 seconds. A slow decision can delay the whole batch.
- Both routes must name a model. Invalid local settings can refuse a task.
  The decision service can choose only `light` or `strong`. The plugin
  writes no prompt, tool output or skill name to a log. Hermes and the
  services you choose have their own storage policies.

## Roll back

Restore the previous `delegation.backend` (use `default` if it was unset)
and restore or remove the trial’s `gateway_mode` before disabling the plugin.
Remove only `vsr` from `plugins.enabled` and
remove `delegation.backends.vsr` if no longer needed. Restart the serving
process and start a fresh chat. You can now unlink the symlink you created
at `$home/plugins/vsr` and stop a dedicated decision runtime.
