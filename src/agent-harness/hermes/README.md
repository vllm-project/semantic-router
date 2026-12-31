# vSR for Hermes Agent

Keep your usual model in the parent chat. When Hermes calls `delegate_task`,
this plugin asks a System One model how difficult each new child's goal is.
A lookup and a cross-file investigation in the same batch can go to different
models. Each child keeps its route through its tool calls.

Tested with [Hermes Agent v1.1.2](https://github.com/NousResearch/hermes-agent/tree/d8778557d325ba4ad5c7da02ec9717c7e7b72e66)
on Linux. Run the shell commands from a trusted Semantic Router checkout
that contains this plugin. Use Linux or WSL with Git, Python 3.10+ and
`hermes` on your PATH.

## Quick demo

No API key or model download required. To use your own models instead,
[skip to installation](#install).

```sh
python3 -I src/agent-harness/hermes/examples/try_vsr.py
```

In the new Hermes chat, enter these lines **one at a time**.

```text
/vsr doctor
/vsr preview Read the HTTP port from config.yaml
demo
```

Wait for the reply, then enter `/vsr`. Expect **1/2 completed**. The
lookup reads port 8801. The audit deliberately runs out of iterations.
Try `/vsr details` to see the skill loads, then `/exit` to remove the
temporary home. Your usual profile stays untouched.

Hermes runs the delegation, skill calls and iteration limit. A loopback
server scripts the routing decisions and model replies. Other preview goals
exercise the low-confidence default. Use sample text only.

## Install

### 1. Create a trial profile

Use a new profile name. Stop if `vsr-trial` already exists. This walkthrough
assumes the standard Hermes home. Check the printed config path before
editing or backing up the file.

```sh
hermes profile create vsr-trial --no-alias --no-credentials --no-skills
hermes -p vsr-trial model
hermes -p vsr-trial config path
```

Choose a tool-capable parent and save credentials in this profile. For the
example below, choose **StepFun Step Plan**, the region for your account
(China in our trial), then `step-5`. A shell-only key may be missing in the
gateway. If you use a different provider, replace both child model IDs below.

### 2. Install and enable the plugin

This installs the committed plugin from your local checkout. Review the
commit first. Changes in the working tree are ignored.

```sh
profile="$HOME/.hermes/profiles/vsr-trial"
test -f "$profile/config.yaml" && test ! -e "$profile/before-vsr.yaml" &&
  cp -n "$profile/config.yaml" "$profile/before-vsr.yaml"
```

Continue only if the backup succeeded.

```sh
source_url="$(python3 -I -c 'from pathlib import Path; print(Path.cwd().as_uri())')"
hermes -p vsr-trial plugins install "$source_url#src/agent-harness/hermes" --ref "$(git rev-parse HEAD)" --no-enable
hermes -p vsr-trial plugins enable vsr
hermes -p vsr-trial plugins list --enabled --no-bundled --plain
```

Look for an `enabled` row with `vsr` and the pinned commit. The plugin uses
only the Hermes SDK and Python standard library. Hermes may still download
its own tools and resolve packages. If enablement fails, fix the reported
dependency or connectivity problem and retry `plugins enable vsr` in this
profile. An installed plugin can still be disabled. To try uncommitted
changes, see [local development](DEVELOPMENT.md#use-a-local-checkout).

### 3. Start the decision model

In another terminal, use a separate virtual environment for Pico. Skip
the installation commands if you already have `vllm-srun`. Install the
[runtime](../../model-runtime/README.md) from this checkout.

```sh
python3 -m venv "$HOME/.venvs/vsr-pico"
. "$HOME/.venvs/vsr-pico/bin/activate"
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install ./src/model-runtime
vllm-srun serve vllm-sr/vela3.1-pico-150m --device cpu --threads 2 \
  --host 127.0.0.1 --port 8100
```

The first launch can download weights. Leave this process running.
In the original terminal, wait for `curl -fsS http://127.0.0.1:8100/health`
to succeed.

### 4. Configure delegation

Merge this block into the trial profile's `config.yaml`. Keep any existing
settings, including the `plugins` section written by Hermes. Never put API
keys in this block.

```yaml
delegation:
  backend: vsr
  gateway_mode: inline
  backends:
    vsr:
      endpoint: http://127.0.0.1:8100/v1/decisions
      decision_model: vela3.1-pico-150m
      timeout_seconds: 2
      min_confidence: 0.5
      default: strong
      light:
        model: step-3.7-flash
      strong:
        model: step-5
```

With `inline` the parent waits for both children and can summarize them
in the same turn. Use literal values for slash commands. Hermes exposes
saved settings before expanding environment variables. Each route may
also set a configured `provider` and an optional `reasoning_effort`.
Omit effort unless the model supports it. Hermes handles credentials
and provider fallback.

## Try it in a chat

Start a **new** chat after changing the backend. Restart the serving
Hermes process if necessary. This example needs just the delegation toolset.

```sh
hermes -p vsr-trial chat --cli -t delegation
```

```text
/vsr
/vsr status
/vsr doctor
/vsr preview Read the HTTP port from config.yaml
/vsr preview Investigate why concurrent retries produce duplicate writes
```

- `status` reads saved settings locally. Check for `Saved backend: vsr`
  and both child models. An existing chat can keep its previous backend.
- `doctor` sends one fixed goal to the active decision runtime. Expect
  `Decision: OK`. On failure check `/health`, the endpoint and model ID.
  `Generation: not observed` is normal before your first message. An
  observed generation 401 or 403 points to provider access. If Hermes
  reports missing credentials before a request, run
  `hermes -p vsr-trial model` again. Doctor cannot test child model access.
- `preview` shows the choice, confidence and effective route for one goal.
  Neither doctor nor preview sends a generation request, starts a child
  or replaces the last delegation report. Keep sensitive text out of goals.

For a real batch, paste this message into the same chat. This uses provider
quota.

> Please call delegate_task once with two children. Use the following goals verbatim and put all inputs in context. First goal: "Read the HTTP port from config.yaml". Context: "The whole config is supplied inline: http: {port: 8801}. Read only this text." Second goal: "Investigate why concurrent retries produce duplicate writes". Context: "Two workers each check whether the key exists before inserting it. There is no uniqueness constraint. Explain the race using only this description." Use no other tools. Summarize both results and flag unfinished work.

Run `/vsr` after the parent replies. Compare the [reported routes](#read-a-delegation)
with both previews. If there is no report, check that the parent actually
called `delegate_task`. If the choices differ, check whether it reworded the
goals or a fallback was used.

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

The chat above has no file tools. Supply the relevant excerpts in context,
or start a new chat from a trusted checkout with
`hermes -p vsr-trial chat --cli -t delegation,file`. This toolset also
allows writes and patches. Use a read-only checkout if needed.

Ask for two read-only tasks in one batch. Put the paths to the [MOBIUS-1 Flash recipe](../../../recipes/decision-models/vllm-sr/mobius-1-flash.yaml),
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
The count includes only confirmed completions. Known reasons appear on
unfinished rows. Unknown results carry no guessed reason.
If the intended and reported models match, the model appears once.
Run `/vsr details` for separate fields and skill counts.

```text
Latest delegation | 1/2 completed | /vsr details
#0 completed | light -> small (low)
#1 incomplete | strong -> large (default, timeout) | Hermes backup (high) [Hermes fallback] | iteration limit reached
Check partial results before relying on the summary.
```

In the second example, the decision request timed out, so vSR selected the
configured default. Hermes then reported a provider fallback. The backup child
also ran out of turns. A decision timeout alone does not imply that
the child failed.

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

Exit the chat with `/exit`. In the same shell, disable and remove the
installed plugin, then restore the backup made before the trial. Restore
the whole file **only** for a disposable trial with no later edits.

```sh
profile="$HOME/.hermes/profiles/vsr-trial"
hermes -p vsr-trial plugins disable vsr
hermes -p vsr-trial plugins remove vsr
cp "$profile/before-vsr.yaml" "$profile/config.yaml"
hermes -p vsr-trial plugins list --no-bundled --plain
```

The list should no longer include `vsr`. If you kept other edits, skip
`cp` and manually restore the previous
`delegation.backend` and `gateway_mode`, and remove only the vSR settings
you added. Start a fresh chat and stop the dedicated Pico server. The
profile and its provider credentials remain available to Hermes.
