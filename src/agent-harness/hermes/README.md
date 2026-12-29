# vSR for Hermes Agent

Keep your usual model in the parent chat. When Hermes calls `delegate_task`,
this plugin asks a System One model how difficult each new child's goal is.
A lookup and a cross-file investigation in the same batch can go to different
models. Each child keeps its route through its tool calls.

To try this with a local recording provider and no model account, start with
the [CLI smoke test](DEVELOPMENT.md#run-real-hermes).

## Install

Tested on Linux with [Hermes Agent v1.1.2](https://github.com/NousResearch/hermes-agent/tree/d8778557d325ba4ad5c7da02ec9717c7e7b72e66).
Use a profile that already works with your generation provider. This plugin
uses the Hermes Python SDK and the standard library.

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
   `endpoint` to the desired model ID.

4. Restart the serving Hermes process if necessary and open a **new session**
   with delegation enabled. Hermes can pin the backend when it builds a
   session's tool schema. Ask it to delegate two tasks in one batch, for
   example *Find the port key in config.yaml* and *Investigate a race between
   concurrent retries and propose an ordering fix*. The parent decides whether
   to delegate.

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

Run `/vsr` in the same session. When Hermes returns a completed batch, each
line starts with the task index and the intended route. The second column
shows the model and effort Hermes reports.

```text
#0 light -> small | Hermes small (low) | skills loads=1 reused=0 after_edit=0
#1 strong -> large (default, timeout) | Hermes backup (high) [Hermes fallback] | skills unknown
```

In the second example, the decision request timed out, so vSR selected the
configured default. Hermes then reported a provider fallback. These are
independent events. A background dispatch may return only child handles.
In that case the view shows each child's last observed model and marks the
intended route and fallback as unknown. If Hermes refuses one task before
launching its siblings, the view also shows its index, for example
`#0 refused`. It omits the raw error.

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
before disabling the plugin. Remove only `vsr` from `plugins.enabled` and
remove `delegation.backends.vsr` if no longer needed. Restart the serving
process and start a fresh chat. You can now unlink the symlink you created
at `$home/plugins/vsr` and stop a dedicated decision runtime.
