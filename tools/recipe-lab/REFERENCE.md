# Recipe Lab command and evidence reference

Use the [project overview](README.md) for a first run and the
[worked examples](SCENARIOS.md) for complete workflows. This reference
describes the inputs, output fields and deployment checks for each step.

## Deliver a user report

Open `report.md` beside the generated draft's `config.yaml`. It identifies the template, model bindings and static checks. For `suggest-depth` and `run`, use the `report` path in the JSON result. The `loop compare`, `loop decision-summary`, `loop improver-eval` and `loop plan-dev --probe-receipt` commands print the report location to standard error so their standard output remains usable as canonical evidence. Each workspace report has a sibling `evidence.json` that you can use again.

To hand off a multi-round study, select its receipts in execution order and give the deployment objective in plain language. For example, after evaluating the candidate from a two-model draft:

```bash
recipe-lab report \
  --background "Keep the baseline's task successes and reduce time on shared successes." \
  --evidence ./recipe-draft/manifest.json \
  --evidence "$DEVELOPMENT_EVIDENCE" \
  --evidence "$COMPARISON_EVIDENCE" \
  --out ./handoff.md
```

Use the receipts for the same study and identify the evaluated baseline. Include rejected and inconclusive rounds when they affected your choice. The report reads the files you select and requires no model calls. Static validation establishes configuration compatibility. Route probes establish behavior for the requests exercised. Whole-task comparisons support conclusions for the measured tasks, models and conditions. Use a frozen holdout when making claims about performance beyond development.

## Draft a routing recipe with your models

Use this entry point when you have connected models and no labeled dataset.
A routing recipe's decisions take their models from groups: levels (free,
fast, general, strong, max) and pools (free-tier, vision). Bind each group to
models from your own canonical provider config, in the order a decision should
try them. The manifest records the checks that ran. Business quality requires
separate task-level evaluation.

From the checkout root, with the CLI and Router intended for deployment:

```bash
recipe-lab draft --recipe software-engineering --providers providers.yaml \
  --bind free-tier=team/fast --bind free=team/fast --bind fast=team/fast \
  --bind general=team/fast,team/strong --bind strong=team/strong \
  --bind max=team/strong --bind vision=team/strong \
  --public-model my/assistant --vllm-sr /path/to/vllm-sr \
  --router /path/to/router --out ./recipe-draft
```

Use a new output directory. Every group must be bound; the error for one left
out names the models its style recommends. `--style` picks another of the
recipe's recommendation styles, and `--platform amd` or `nvidia` its GPU
decision model instead of the CPU one. The provider config must declare actual
model capabilities and known input-context and output limits on
`providers.models[]`: a level's models call tools with a window of at least
128K tokens (the free level 16K), and the vision pool's read images. Use
verified limits for the deployed endpoint. Use its existing secret references
and provide only configuration you are authorized to include in the output.
The draft keeps your provider config's listeners, models and connection
settings. It does not copy their external assets. Where local files are needed,
use absolute paths that will resolve in the deployment. Use the deployment's
CLI, catalog and Router together.

The recipes' composer (`recipes/tools/compose.py`) writes the recipe, its
entrypoints and its decision model, as the Dashboard's recipe setup does.
Every model call has no total timeout, since agent calls stream for minutes;
the listener's idle timeout still closes a stalled stream.

Review the resulting `config.yaml`, `bindings.yaml` and `manifest.json`.
With your normal SR runtime available, start the stack using
`vllm-sr serve --config ./recipe-draft/config.yaml`. Test the public model
name. Use `vllm-sr route preview` to inspect the decision and
`vllm-sr route probe` to exercise the backend: assert the selected decision,
model and the completed backend response for a request of each kind your
clients send. For a tools deployment, actually execute a harmless tool and send
its result back; separately send an input neither backend supports and verify
no generation backend was invoked. Find request examples in the recipe's
[probes](../../recipes/routing/software-engineering/probes.yaml). Measure
answer quality and task completion time against both direct deployments
before claiming an improvement.

Run the offline regression suite with `make test-calibration`.

## Runner result formats

Recipe Lab consumes evidence; it does not launch the benchmark. The benchmark
adapter runs the stock agent, invokes the independent grader and exports one of
two formats. The Lab verifies what it is given and rejects changed or
incomplete files. It does not translate an arbitrary trace format.

| format | use it for | commands | adapter guarantees |
|---|---|---|---|
| frozen DSH receipt layout | quality and latency comparisons with request-level receipts | `record`, then `tree`/`state`, `plan-dev`, `compare`, `schedule` | task packet, per-task protocol/provider/result/grade/requests, bindings, prompt and judge hashes |
| audited matrix | task-level headroom, screening and holdout scoring | `headroom`, `screen-dev`, `improver-eval` | one valid row per cell, shared controls and policy hashes, distinct physical episodes |

The DSH receipt layout is described under [Optimize a deployed v0.5
recipe](#optimize-a-deployed-v05-recipe). A matrix manifest declares the
complete expected grid (`study`, `split`, `tasks`, `arms`, `repeats`, `scores`,
`scores_sha256`) and the sibling scores file carries one row per episode
(`strict`, `seconds`, `assessment`, `controls_sha256`, `policy_sha256`,
`episode_sha256`); see [Measure task-level headroom before
searching](#measure-task-level-headroom-before-searching).

Keep the source files at the paths recorded in the receipt. `record --run`
points at the adapter's frozen export root (`RUN/dsh/...`), not the raw
harness directory. The adapter owns the truth of each assessment and
fingerprint: it must separate an official task timeout followed by a valid
grade from a provider outage, broken judge or interrupted run, and mark the
latter invalid instead of importing a guessed outcome. For a scheduled attempt,
write the returned `assignment_id` into `bindings/TASK/ARM.json` before
launching the worker so the graded measurement can be matched back to its slot;
see [Schedule a paired development experiment](#schedule-a-paired-development-experiment).

## Optimize a deployed v0.5 recipe

### Use your own parent configuration

The parent does not have to be the built-in Speed recipe. Any canonical v0.5
document works if:

- `version` is v0.5 and exactly one entrypoint serves the public model you call;
- the target recipe is not shared with another public name, so an edit names
  one recipe;
- provider cards declare the served identity, capabilities, context window and
  output limit;
- you keep the measured bytes unchanged: `record --config` and the matrix
  `policy_sha256` bind that digest.

Freeze and import the parent with `record` (or the matrix) before planning.
`plan-space --config "$PARENT"` inventories the supported edits,
`plan-dev --base "$PARENT_ID"` ranks probes, and
`propose --base "$PARENT_ID" --recipe "$EDITED" --out candidate.yaml` submits a
hand-edited candidate. A comparison requires the same deployment outside the
target recipe; `same_deployment` rejects sibling, provider or entrypoint drift.

### Speed depth evidence for the development ledger

The [sr-bench walkthrough](SCENARIOS.md#tune-speed-using-an-existing-sr-bench-development-run) consumes a native run directly. Use the ledger path below when your runner already exports graded development measurements and per-call observations, including turns after the opening request.

`recipe-lab loop --workspace "$WORK" plan-dev --base "$PARENT" --fast "$FAST" --depth-evidence depth.json --out-candidate candidate.yaml` considers one binary SystemOne signal on a priority recipe with reasoning, competing and fallback decisions. The proposed edit preserves the other rules and provider bindings. Add `--prefixes "$OTHER_PARENT_MEASUREMENT"` for independent guard repetitions.

The `recipe-lab-depth-evidence-v1` JSON object identifies the `base_config_sha256`, `public_model` and `signal`. Each entry in `observations` names its development `measurement`, `task`, `trace_sha256` (the exact requests JSONL), and integer `call`. Supply the observed `score` (0 to 1 or explicitly null), `matched_other_decisions` (conditional decisions other than the depth branch), and `fast_eligible` for that request. Keep the native observations and independently graded source runs so the plan can be replayed. The planner checks that the predicted old decision and backend agree with the recorded parent. An optional `input_fingerprint` binds the packet to the exact `global.router.routing_input` object the scores were captured under. A packet without it stays readable and the plan reports `input_unbound: true` with the expected fingerprint under `depth_evidence`; a mismatched or malformed fingerprint is refused.

For the verified schedule, use the normal `--probe-receipt` flow. A depth receipt also binds the `parent_source_sha` and includes paired parent and candidate responses to the same wire request. Exercise a changed score, a protected higher score, competition, an unavailable score, a tool round trip and applicable capability limits. Record the observed score, other matched branches, backend eligibility, decision, selected backend, returned identity and completion state on each side. A plan that verifies the probe and reproduces a distinct guard can enter the [paired development schedule](#schedule-a-paired-development-experiment).

Use `recipe_lab/loop.py` from this checkout with Python and PyYAML. The lab
stores one append-only JSONL ledger per workspace. Keep the frozen source
configuration, task packet, per-task active configuration bindings, independent
grader output and DSH receipts at their recorded paths so another agent can
verify them. A failed task with a valid independent grade is a measurement.
A verifier error or an incomplete packet needs investigation before comparison.

Run the remaining examples from `tools/recipe-lab`. Set `WORK` to the
experiment workspace and create it before redirecting command output there.
An arm is one configuration or direct backend under evaluation. Import a
frozen DSH arm and save the returned measurement
ID. Use the configuration that was actually deployed. For the run layout,
`RUN/dsh/frozen.json` describes the task set, expected checks, pinned inputs,
runner and author limits. Each `RUN/dsh/runs/TASK/ARM/main/` contains
`protocol.json`, `provider.json`, `result.json`, `grade/score.json` and
`requests.jsonl`. Each `RUN/dsh/bindings/TASK/ARM.json` identifies the public
model, deployed source SHA-256, active runtime fingerprint and client window.
The importer supports a single replicate per packet. Each request needs a
dispatch and response receipt, including an error receipt for failed streams.
DSH's terminal `model_endpoint_error`, a reported runner or grader error,
or a verifier timeout invalidates the arm for quality comparison. On old ledgers, `next`
identifies the affected records under `excluded_measurements` and omits their
comparisons. A recovered request error or the task author's deadline can still
produce a valid measurement.

A dispatch receipt may also record `params` (the request body) and
`wire_fields` (the keys that reached the wire); a response receipt may record
`finish`, `usage` and `ttfb_ms`. `record` reports these optional fields under
`generation` (explicit output reservation, reasoning effort and whether the
caller overrode a setting) and `reliability` (completed streams, `length`
truncation, content filtering and first-byte timing). A receipt without them
stays readable: the affected count is reported as unavailable and the value as
`null`, never inferred. `plan-space` reports both families as
`attributed_from_receipts` and names the fields it reads.

If the frozen task packet declares `split`, import uses that allocation.
An explicit `--split` must agree. For older packets without this field, pass
`--split holdout` for sealed evaluation data. The historical default is
`dev`. When reading existing ledgers, `next` withholds measurements and
comparisons that conflict with an allocation recorded in the frozen packet.

```bash
python recipe_lab/loop.py --workspace "$WORK" record \
  --run "$RUN" --arm speed --config "$CONFIG" --public-model "$PUBLIC" \
  --strong "$STRONG" --hypothesis "Measure tool-result traffic on the strong model"
python recipe_lab/loop.py --workspace "$WORK" next > "$WORK/next.json"
```

`next` exports development measurements, exact record IDs, per-task failed
checks, model counts, stop reasons and related routing cases. The
`strong_tool_results` count includes calls whose last input message has role
`tool` and whose selected model matches `--strong`. Supply additional
observations with repeated `--symptom` arguments. The frozen split option
`record --split holdout` keeps those measurements out of proposal exports.

### Choose a configuration and development task before starting DSH

Run `plan-space` on the installed v0.5 configuration to inspect the target
recipe, provider limits, active routing decisions, signal dependencies and
supported edits. This works before a dataset is available. An existing
hand-tuned config can serve as the first reference to reproduce. Supply other
configs with repeated `--reference` or inspect a repository catalog with
`--reference-library /path/to/configs`. Use `--reference-entry PUBLIC CONFIG`
to disambiguate a multi-entry reference. A built-in template without providers
is listed with its selected recipe, decisions and declared model slots.
Its `bind_reference_template_models` status means you can inspect its structure;
bind the template to providers before transferring an executable change.
For deployed references, foreign model bindings are matched by upstream model ID.
When the model families differ, add
`--anchor-models SOURCE_STRONG SOURCE_FAST` to `plan-space` and `plan-dev`.
These are the reference config's provider names in role order. A supported
handoff is rendered against the current deployment's providers, limits and
routes. Check it with fresh gateway probes and development tasks.
For a parent with an existing tool window or first-tool model rule, supply its
pinned `--edit-space FILE` to generate the allowed variants through the same
editors as `propose --space`. Expanding an eligible fast window from 1–3 to
1–8 exposes counts 4–8. Complex or narrowing edits stay available for paired
gateway probes. Use `--anchor-entry PUBLIC CONFIG` for a multi-entry anchor.

Recognition follows the configuration's signals, not one lane count. Any
SystemOne signal that exactly one static decision consumes directly is
reported as a depth target; signals shared by several decisions or consumed
through a projection are excluded because moving their predicate would not be
the cutoff. An ordered-fallback site is editable through
`plan-dev --depth-evidence`; a direct predicate becomes editable through
`recipe-lab-semantic-space-v1` once `plan-space --signal-evidence` observes at
least two distinct scores for that signal. A first-tool target
needs one decision conjunction that requires an offered tool and an enabled
tool choice (an absent assistant-message guard is allowed), and the tool-result
handoff is appended above the unique catch-all decision. The top level reports
`supported` and `unsupported_reasons`, listing each edit target that has no
editable path and why.

Five structural editors extend the same declared-space contract. A
`recipe-lab-priority-space-v1` edit moves one rule-bearing decision to a free
integer rank that crosses a neighbour; a `recipe-lab-choice-space-v1` edit
swaps the one declared choice label a static decision reads; a
`recipe-lab-projection-space-v1` edit moves a boundary shared by two adjacent
threshold bands and updates both `lt` and `gte`; a
`recipe-lab-semantic-space-v1` edit moves one direct SystemOne `gte` cutoff,
with classes at the midpoints between adjacent observed scores; a
`recipe-lab-condition-space-v1` edit adds or removes one declared negated
message-count guard on an AND decision; a `recipe-lab-rule-branch-space-v1`
edit removes one declared SystemOne disjunct from an OR decision, which
intentionally narrows the lane and moves the affected requests to the next
matching decision. Each space pins the parent hash and lists the allowed
classes, which `plan-space` reports as `decision_priorities`, `choice_labels`,
`projection_boundaries`, `semantic_thresholds`, the condition state and the
declared branch. Supply one to `propose --space` with the matching
`--decision-priority`, `--choice-label`, `--projection-band`,
`--semantic-cutoff` or `--condition` value; a rule-branch space names its
single leaf, so it takes no value flag.

Add `--signal-evidence PACKET` to `plan-space` to count how many recorded
requests each edit class would re-route. Add `--prefixes ID` to restrict those
counts to the tasks of one development measurement; without it the replay is
global and a class observed only in unrelated smoke traffic can look active. The packet is the deterministic output
of `signal-evidence`. Decision rank, choice label, first-tool, projection,
direct-semantic, condition and rule-branch classes are replayed against the
observed decision and signal values; a row whose parent replay disagrees with
its recorded decision is reported under `parent_mismatches` and excluded from
`changed_requests`.
Projection classes are counted when the packet records the mapping source
score; unscored rows are reported as `partial` instead of being read as
unchanged. Without the flag the inventory is unchanged.

For adjacent projection bands, record the mapping source in
`projection_scores` on the development parent. For example, a projection
can read a Choice option's raw probability even when another option wins.
Run `plan-space` and the search tree with the same packet and development
scope. The planner tests whether switching each request to the neighbouring
band could change its decision or model, including higher-priority rules.
It groups tied scores, considers cuts between successive scores and keeps
one cut per distinct replay change on each side of the current boundary.

Each boundary gets up to five observed cuts. Sampling alternates sides
when possible and aims to change roughly 5%, 10%, 20%, 40% and 60% of
the requests sensitive to that boundary. These are sampling targets.
The episode budget still controls paid evaluations. Inspect the actual
`changed_requests` and `directions` before scheduling. Partial replay
also keeps the original static cuts. With no useful observed split, the
planner falls back to the configuration-derived cuts.

Look for `candidate_source: observed_routes` under
`inventory.projection_boundaries`. Save that boundary's `edit_space`
object as JSON to use with `propose --space FILE --projection-band VALUE`.
The search tree also exports these objects under
`evidence.exposure.projection_edit_spaces`. Use a value from the selected
space's `allowed_values`. Evaluate on development tasks and
freeze the chosen boundary before running held-out tasks.
When a mapping has several shared boundaries, projection class IDs include
both band names so two edits at the same numeric cutoff stay distinct.

```bash
python recipe_lab/loop.py --workspace "$WORK" plan-space \
  --config "$CONFIG" --public-model "$PUBLIC" --strong "$STRONG" --fast "$FAST" \
  --anchor "$HAND_TUNED" > "$WORK/space.json"
python recipe_lab/loop.py --workspace "$WORK" plan-dev \
  --base "$DEV_PARENT" --prefixes "$OTHER_DEV_PARENT" --fast "$FAST" \
  --anchor "$HAND_TUNED" --out-candidate "$WORK/candidate.yaml" > "$WORK/plan.json"
```

`plan-dev` includes the base record's tasks. Supply another `--prefixes` for
each additional verified development record of the same deployed configuration.
Its `prefix_evidence` shows the exact calls that matched, the original
successful backend replies, rate limits, missing data, token-fit estimates and
the union of model-wait intervals. `same_observed_predicate` groups references
that matched identical positions on the available inputs. A priority override,
model capability or effective request parameters can still change delivery.

The nominated anchor gets the first probe when it exposes a measurable change
on a naturally completed, officially passing parent. Other probes are ordered
by deployability and the fraction of parent wall time covered by complete
strong-model requests, with absolute model-wait time as a tie-breaker.
Multiple observations of a task contribute their combined exposure and elapsed
time. A task with a failed parent repeat cannot supply a latency ranking.
These times refer to the recorded trajectory. A new reply can change later
tool calls and task duration. `--out-candidate` writes the selected draft once
and requires a materializable recommendation. Omit it to obtain a diagnostic
report even when the planner recommends collecting a better prefix.

Read `next` in the report to find the candidate, task, affected calls and
next check. Probe the public gateway at the branch boundary and verify the
returned backend, tool behavior and qualification. Confirm a distinct passing
guard before funding matched DSH runs. If the target predicate misses, inspect
the visible history. If the predicate hits and the same model answers, inspect
priority and fit. After a paired run, `record` and `compare` as usual and rerun
`plan-dev`. It reads matching, verified dev comparisons. Use `--comparison ID`
for another same-parent comparison, and `--schedule-card FILE` to release
assigned measurements after their paired study completes. Compare latency
only for joint successes.

After probing, repeat `plan-dev` with the same inputs and
`--probe-receipt <public-probes.json>`, omitting `--out-candidate`. Bind the receipt
to the emitted configuration, its pinned parent (`parent_source_sha`) and the public
model. Each non-refusal observation needs `done: true` on the candidate and on a
`parent` object with the same `request_sha256`. A window expansion also observes the
retained edge, the first newly included count and the applicable context fallback.
Include the backend mode, boundary dispatch roles, selected and returned models,
actual tool round trip and unsupported-input result. A passing fixture leads to a
real-backend probe. A candidate without a count predicate uses the same receipt
shape as paired parent/candidate observations and must show the intended route
change; `plan-dev` reports that step as `compare_gateway_decisions`.
If the isolated instance used different upstream addresses or authentication,
provide its exact YAML with `--probe-config FILE`. The planner verifies its
fingerprint and compares the remaining configuration with the candidate.
A passing real probe leads to a distinct guard check or paired development
planning when the supplied parent measurements already reproduced that guard.

Once the plan recommends a paired development run, save the full `plan-dev`
JSON. In a `recipe-lab-schedule-v2` card, set `signature` and
`signature_sha256` to that report and its file digest, and set `candidate`
to the exact generated YAML. Omit the v1 window `space` field. Use the
recommended target, a verified guard, the hypotheses, the three decision
consequences, repeat count and whole-episode budget as in the paired example
below. `schedule` verifies the original development evidence and probe
before issuing the first assignment. Commands that use assigned development
measurements accept `--schedule-card` for the completed study.

An agent can edit one recipe mapping from the measured configuration and
compose a full candidate using the public entrypoint. For example:

```bash
python recipe_lab/loop.py --workspace "$WORK" propose --base "$SPEED_ID" \
  --recipe edited-recipe.yaml --out candidate.yaml
```

This command refuses a shared target and preserves its sibling recipes,
provider settings and entrypoints. Run the installed CLI and Router validators,
start a new gateway from the candidate, then re-run the independently graded
tasks with the same DSH settings. Use `record` on that run with
`--based-on "$SPEED_ID"` and a hypothesis explaining the change. The
comparison checks the frozen tasks, grader, harness, client window and
configuration outside the measured recipe.

```bash
python recipe_lab/loop.py --workspace "$WORK" compare \
  --baseline "$SPEED_ID" --candidate "$CANDIDATE_ID" \
  --disposition keep-baseline --reason "Explain the observed trade-off"
```

The comparison records strict wins and losses and includes durations only for
joint successes. Omit the disposition for a descriptive comparison. Use
`advance-to-holdout` to test a development candidate with no lost strict
passes and a measured quality or paired-time gain. Validate the final choice
on predeclared independent tasks against the direct and routed baselines.

### Measure task-level headroom before searching

Run a read-only analysis on a predeclared development matrix. An adapter for
the benchmark must audit each episode against its independent strict grade,
elapsed task wall time, frozen controls, actual policy and physical run
identity. It must distinguish an official task timeout followed by a valid
grade from a provider quota outage, broken judge or interrupted measurement.
Only episodes assessed as valid enter a complete matrix. Mark infrastructure
and grading failures in the source study, then rerun the missing cells. The
command verifies the normalized matrix and its fingerprint. The adapter is
responsible for the truth of its evidence assessments and fingerprints.

```bash
python recipe_lab/loop.py --workspace "$WORK" headroom \
  --scope dev --manifest "$WORK/dev/manifest.json" --mde-pair speed direct-glm \
  > "$WORK/dev/headroom.json"
```

The JSON manifest declares the complete expected matrix before normalization.
For example, `{"study":"pilot","split":"dev","tasks":["task-1"],"arms":["speed","direct-glm"],"repeats":[1,2],"scores":"rows.json","scores_sha256":"…"}`.
The sibling scores file is a JSON array. Each episode has these fields.

```json
{"study":"pilot","split":"dev","task":"task-1","arm":"speed","repeat":1,
 "strict":true,"seconds":14.2,"assessment":"valid","controls_sha256":"…",
 "policy_sha256":"…","episode_sha256":"…"}
```

Use lowercase 64-character SHA-256 digests. Pin the same task, grader, DSH
settings and comparable run conditions across arms and repeats for each task.
Pin the deployed fixed policy for each arm and a distinct physical execution
for each cell. Use the original run identity when a measurement is reused in
a report. Keep development and retired studies in separate manifests. Use
`--scope retired-holdout` only after formal retirement of that evaluation set.
The manifest and every row must agree with the selected scope. The command
writes exclusively to stdout and its output never enters the proposal ledger.

### Derive a read-only search tree and posture

`tree` and `state` project the same evidence bundle into a search tree and the
F1–F7 posture features. They never dispatch a study or write to the ledger.

```bash
python recipe_lab/loop.py --workspace "$WORK" tree \
  --parent "$PARENT" --fast "$FAST" --schedule-card card.json \
  --signal-evidence packet.json --headroom dev/headroom.json > tree.json
python recipe_lab/loop.py --workspace "$WORK" state \
  --parent "$PARENT" --fast "$FAST" --schedule-card card.json \
  --signal-evidence packet.json --headroom dev/headroom.json > state.json
```

Only explicitly supplied, `decision-summary`-complete cards are read. A study
whose action has no predicate (priority, choice, projection and first-tool
edits) is attached through the card's pinned edit space plus its candidate ID,
so those families accumulate `n` and reward instead of falling into
`unmatched_studies`.

With `--signal-evidence`, each class carries `signature` (the sorted request
IDs the edit re-routes), `exposure_seconds`/`magnitude` (their recorded
duration) and `directions`. A class that re-routes nothing on this packet and
has never been studied is moved to `excluded_classes` with `pruned: true`; an
already studied class stays and is marked `zero_behavior_on_current_packet`.
Pruning skips partial signatures. Rebuild the tree when new traffic arrives.

The same projection refuses to run when the packet cannot support an allocation
decision. The parent measurement must contribute its own request scope, the
packet must cover at least 80% of both the parent and the combined scope,
the recorded routing must
agree with the parent, and at least 20 requests must survive. The command exits
with `signal evidence is insufficient: ...`; a zero count never becomes
`zero_behavior_on_packet` when the evidence itself is incomplete.

`recipe_lab/search/control_map.yaml` declares every family's `ordered` flag, how each
class reads its own `direction` (`window`, `fixed:*`, `target_lane`,
`target_model`) and how the row is verified. Window direction is per class:
a wider bound points `toward_fast`, a narrower one `toward_strong`. `tree`
reports the verification under `control_map`; a row whose signatures are not
nested within one direction, or whose observed route direction disagrees, is
listed in `disabled` and remains visible, not silently trusted.

`root.ancestry` follows the development record's `based_on` chain. Studies
whose card belongs to an older root are listed under that ancestor instead of
the current root, and `state`/`next --memory selective` include them in the
recent window and ancestor path.

F1 is accepted only from an activity-start headroom matrix whose
`mde.independent_tasks` is at least 8; otherwise it stays `null` with the
reason. The state command itself does not re-measure the matrix. F2 counts
classes with non-zero exposure, and F3 only counts studies that actually have a
reward, so a pruned or unscored class cannot distort either feature.

`next --memory selective` adds `memory` to the normal export: the ancestor path
(including older roots), the global Pareto front over same-family signature
Jaccard similarity and reward, and the recent reflections. Each study
reflection carries `predicted_change`, `observed_change`, `outcome`,
`explanation_class`, optional `rules_out` and `reopen_if`. Studies with an
`explanation_class` are also exported as `memory.casebook` cards whose tags
include that class, so `search_cases` can retrieve them. The export carries the
`source_handling` untrusted-material notice. To keep a reflection permanently,
copy its case card into a curated casebook entry; the command never rewrites
the repository's static `cases.json` automatically.

`plan-dev`'s `next` now reports `mode` (`STOP`/`MEASURE`/`EXPLORE`/`EXPLOIT`)
from the same action-to-mode table used by `state`; the chosen action is
unchanged.

The development tree discovers native edits from the current recipe, including eligible SystemOne OR branches and adjacent tool-window upper bounds. A frozen edit-space manifest restricts discovery to its listed declarations. A selected native candidate includes its concrete parent-bound edit and config hash. Run `propose --base PARENT --decision-receipt receipt.json --out child.yaml` to materialize and verify it.

`tree`, `state` and `decide` accept `--edit-space FILE` (repeatable) to add the
untried classes a pinned window, condition or rule-branch space declares, and
`--legacy-comparisons` to normalize older `kind=comparison` rows. Legacy rows
are rebuilt from each measurement's `cases`: `wins`/`losses` must agree with the
recorded strict results, only a single recognizable config edit is attached,
and everything else is reported under `unmatched` or `conflicts` instead of
being guessed. A window upper is inferred only when the parent and child differ
in one count `assistant_tool_cycle` signal and one decision consumes it as the
negated upper guard.

When development request receipts cover the parent, the tree can nominate two edits with a shared rule consumer or a priority crossing. It replays C, A, B and AB on identical requests, checking the original decision and model. A joint candidate must expose a change hidden in a single edit and produce a new execution signature. A different backend can be identified from old receipts. For the same backend, comparison uses dispatch-observed reasoning on/off and effort. Missing controls, equivalent spelling and unverified plugin settings cannot certify a same-backend change. Its receipt identifies the tasks, witness requests and edit order. Equivalent orders share one config and one trial. The joint competes in EXPLORE under the same budget as single edits. A frozen manifest admits only listed actions. To certify a materialized joint on its fixed prefixes, use its proposal space with `loop signature --value apply`.

Legacy comparisons bind to the recorded configuration hashes, development
tasks and task controls. The reader recognizes a change to one declared
Choice label and a shared projection cutoff when both adjacent bounds move
together. Projection studies use the same band-aware IDs as native edits.
Each baseline/candidate measurement pair counts once, at its first valid
position. The last valid explicit disposition takes precedence. The report's
`superseded` map points older or implicit duplicate records to the selected
comparison. Independent repeat measurements still count separately.

An explicit `advance-to-holdout` requires no lost strict passes and either a
new strict pass or positive total time savings with complete paired timings
on jointly correct tasks. An elapsed-only advance earns the fraction of a
10% saving on those tasks' combined baseline time, capped at one.
`keep-baseline` records a revision. Without a disposition, the historical
strict pass comparison determines the outcome.

A conversation condition space declares the signal and its state, not a second
predicate:

```yaml
schema: recipe-lab-condition-space-v1
action: toggle_conversation_condition
base_config_sha256: "<SHA-256 of the measured parent config>"
public_model: vllm-sr/real-ab
recipe: speed
decision: early_tool_fast
condition: {signal: past_first_assistant_batch, negated: true}
allowed_states: [true, false]
```

The signal must already be a declared count over `message` with a role, and the
decision must be a top-level `AND`. `propose --space condition.yaml --condition
on|off` materializes the state change. When a packet has no recorded value for
that signal, the class is reported as unreplayable and is never allocated or
pruned.

`decide` selects one class with PUCT and writes a
`recipe-lab-allocator-receipt-v1`; it never dispatches a study or writes the
ledger.

```bash
python recipe_lab/loop.py --workspace "$WORK" decide \
  --parent "$PARENT" --fast "$FAST" --signal-evidence packet.json \
  --edit-space window.yaml --legacy-comparisons > receipt.json
```

`state` and `decide` return the same diagnosis, including its parent, ordered
round history, matched rules and final reason. An invalid-attempt ratio above
0.2 stops dispatch. On the current parent, two consecutive scored search
rounds without a gain normally request confirmation of the second candidate
on the same cases. After two different candidates fail the declared objectives
on the full cohort, the allocator can first try an eligible edit reaching
a new first intervention with previously untouched deliveries. Without
verified order it requires a new task or a completely disjoint set of deliveries. Inspect
`mode.untried_coverage` for the reason. This exception cannot override a
missing-evidence request, a stop rule or a confirmed repeat. It uses the
same slots and episode budget. A completed repeat with no gain stops that
stage. A positive result
clears the pending repeat. A deferred or inconclusive repeat leaves it pending.
`MEASURE` supplies `receipt.measurement.target` or identifies the missing
evidence. Start a repeat only when that target is complete.

For a comparison without a schedule card, pass the saved decide output to
`compare --decision-receipt receipt.json` and read it back with
`--legacy-comparisons`. The comparison checks the selected edit and parent.
For a repeat it also checks the requested candidate digest and tasks. A
historical comparison or card without a mode is marked `inferred_search`
and cannot establish that a requested repeat took place.

Mode gates the candidate set: `STOP` and `MEASURE` allocate nothing, `EXPLOIT`
only offers classes adjacent to the best scored class inside one ordered family
(numeric representatives only), and `EXPLORE` excludes those adjacent classes
and already tried unordered classes. When `EXPLORE` has no untried class left,
it falls back to the same adjacent refinement and reports
`effective_mode: EXPLOIT`, so a finished study is not repeated. A class proven
inert by the packet
(`changed_requests == 0`) is not allocated, and neither is a class that already
has a counted study: repeating it is a `MEASURE` decision. A guard-regressed
`drop` with a
declared mechanism downweights more aggressive classes in the same family and
direction; a more aggressive class that already earned a positive reward lifts
the downweight. Two recent non-positive scored studies in one ordered family
cap further `EXPLOIT` there. The receipt lists every candidate with `Q`, `N`,
prior parts and score, plus `excluded` reasons, `pruning` and `cap`.

When the parent measurement's cases all pass and no counted study lost a strict
pass, the tree records `evidence.correctness_headroom.no_correctness_headroom`.
Moving a request to the strong lane can still shorten a tool loop. The
allocator keeps those classes eligible and caps their exposure multiplier at
`DIRECTION_FACTOR` (0.2). The uniform exploration term still applies.
With a scoped packet, this discount uses the candidate's replayed
`delivery_direction`. A label on a strong lane can move requests to a
fast model. Mixed model switches, policy-only changes, decision renames
and unknown directions receive no directional discount. Without a packet,
the configured direction remains a prior. Parameter ordering and pruning
still use the edit coordinates.

The candidate list also reports `timing_evidence` for the changed deliveries.
A missing or partial pair does not establish net time saved. For equal PUCT
scores during `EXPLORE`, compare unpaired edits on the complete, fixed
development traffic of the same parent. Subtract the union of delivery
changes from scored behaviors. Prefer more newly reached tasks, then more
newly reached failed tasks, then more tasks with a new first intervention.
`exploration_tie.marginal_coverage` reports those counts, the first group
and request overlap. Changing additional requests later in the same stream
does not earn exploration credit.

When every tied candidate has verified first interventions, try one
representative per group before its alternatives. For equal coverage,
compare gross added charges at fixed usage if all prices share a currency,
then added strong calls, peak additions per task, changes on passing cases,
added input tokens, switch delta and longest strong run. Skip a dimension
for the entire tie if any candidate lacks it. See `intervention_cost`,
`exploration_tie.cost_order` and `group_representative`. This is a
deterministic ordering, with no conversion of risk to reward. A more
expensive variant stays eligible. When first interventions cannot be
compared, retain task coverage and prefer smaller changes at equal coverage.

When coverage cannot be compared, the existing size tie break applies.
It starts near the lower median distinct size and then prefers the size
farthest from its nearest studied size. Paired timing evidence and PUCT
scores retain priority. Remaining ties favor smaller edits, then class ID.
`EXPLOIT` retains the smaller-intervention tie break.

Inspect `tree` → `evidence.exposure.parent_choice_profile` before tuning a
choice threshold. For each declared option this reports its probability range,
unique wins on complete rows and recorded label matches on the parent alone.
Ties and incomplete probability vectors have separate counts. With three or
more choices a signal confidence floor only filters the winning option. If an
option never wins, compare the raw probability through a projection or test a
reworded question on the same inputs. See the
[agent signal example](examples/agent-signal-ablation/README.md).

`capture` fetches replays from a live management API and binds them to one
measurement:

```bash
python recipe_lab/loop.py --workspace "$WORK" capture \
  --management-url http://127.0.0.1:8080 --output signals.json \
  --expect-config-sha256 "$CONFIG_SHA" --config parent-config.yaml \
  --expect-decision-model vllm-sr/vela3.1-fast \
  --measurement "$PARENT" --min-replay-coverage 0.95
```

It verifies `/api/v1/config/hash` against the expected measurement, records the
decision-model artifact and router config hash in the packet, and refuses an
empty or mismatched capture. With `--measurement`, capture verifies the recorded
config hash and keeps only requests from that measurement's harness logs.
It matches replay IDs when available and falls back to request IDs. A
stored record uses `id` and a Router completion log uses `replay_id`.
Conflicting values in a single record are rejected. Use the original store
export if an older log omits `signals.decision` for a choice rule. Missing
logs or coverage below `--min-replay-coverage` (default `0.95`) block capture.
Readers reject a packet whose `router_config_sha256` names another parent.
Pass the packet explicitly to `tree`/`state`/`decide`. Missing projection scores
or undecidable edited routes leave signatures partial and block structural
certification.

**Observe tool-loop waits.** When normalizing completed SR records,
Recipe Lab records `tool_wait_ms` only for adjacent committed dispatches
in the same session and instruction with a matching serial `parent_batch`.
It subtracts the previous request duration from the interval between
request starts. This estimate includes client and scheduling delays.
Cache hits, failed requests, ambiguous order, missing history and overlaps
leave it absent. Neither this estimate nor `tool_window.revisited` enters
routing or scoring.

**Audit a recorded tool-turn window.** For a parent with `tool_turn_hold`,
supply the exact configuration and a complete export of Router replay
records from the start of each session. Use JSON arrays or JSONL with one
record per request. Add `--recipe NAME` or `--public-model MODEL` when needed.

```bash
python -m recipe_lab.cli audit-tool-windows \
  --config parent.yaml --records replay.jsonl --output window-audit.json
```

The audit orders committed requests by session and dispatch sequence.
It applies the Router's observed exits and consumed conditions to the
parent rules. A hold reuses the model predicted at the opening. Only a new
served prefix spends a step. The audit checks the recorded action and
step after prediction, then compares both the decision and the model.
Inspect `coverage`, `unknown_reasons`, `actions` and the per-request `rows`.
Use `matched / included` alongside the count of undecidable requests.
Lifecycle exclusions are reported separately. With scoped parent evidence,
the Python `search_tree.build` result includes the audit summary in
`evidence.parent_diagnostics.window_audit`. The `tree`, `state` and `decide`
commands reject insufficient candidate evidence before printing a result.
Use `audit-tool-windows` directly to inspect the parent in that case.

This check covers priority routing with one static model per selected
decision. Missing prefixes, ambiguous order, unsupported selections and
incomplete receipts can leave requests unknown. Supply records from one
recipe and revision. The caller must verify the config revision. For
older captures only, `--legacy-events events.jsonl` accepts the complete
Router stream of `tool_turn_window_held` and
`tool_turn_window_stale_escalation` events keyed by `request_id`. Legacy
mode relies on session IDs, timestamps and turn indices. Missing events
cannot always be detected. Never use a parent's gates to score a modified
policy. Stateless candidate replay still reports `stateful_tool_turn_hold`.

### Replay tool policy candidates

Use this opt-in path for a development parent with two static backends, a
lower-priority fast fallback and positive conversation triggers. Supported
triggers include repeated tool results or replies, timeouts and failures.
Use individual leaves or flat AND or OR rules. The replay evaluates the target
recipe in an isolated local process. It never calls a backend.

[One recipe for work, compaction and recovery](examples/tool-takeover.yaml)
routes a corrective request to the stronger model with tools available. The
next ordinary request follows the existing work rules. See the
[agent signal](../../website/docs/tutorials/signal/heuristic/agent.md) for
explicit hints and the narrow fallback for unmarked recovery requests.

Callers that own the individual turns can use
[`run_turns`](recipe_lab/run/turn_control.py). Supply a callback that accepts
one `Turn`, enforces its timeout and returns `Feedback`. Leave the request
class unset for ordinary work. Pass a nonempty class via the configured
purpose header or metadata key on that request only.

| Confirmed client event | Action for a fresh `recovery` request |
| --- | --- |
| `repeated_text` | `replan` with a different approach |
| `truncated_tool_arguments` | `split_tool` into smaller actions after discarding the partial arguments |
| `reasoning_without_answer` | `answer_now` within the remaining time |

Supply `retry_safe=True` only after closing the stream and confirming no tool
dispatch, partial delivery or external effect. A cancellation, timeout or
length finish alone cannot establish these events. The caller must construct
the changed request, never splice streams or execute incomplete arguments.
`recovery_limit` bounds extra requests across the entire task (default one).
Return `continue` for ordinary progress and `submitted` only on receipt.
Other events stop the loop. A proxy or opaque subprocess cannot opt in on
the client's behalf.

To hold time for finishing, reserve at least two turns. Set `reserve_seconds`
to include checks and explicit delivery within the caller's deadline.
Both reserves default to zero. For example, a caller with a 100-turn,
15-minute budget can invoke the following policy.

```python
from recipe_lab.run.turn_control import run_turns

status = run_turns(execute, steps=100, seconds=900, recovery_limit=1,
                   reserve_steps=2, reserve_seconds=60)
```

The work timeout excludes the reserve. Reaching either boundary preempts
work and pending recovery. Provide an opaque `verified_checkpoint` on
`Feedback("continue", ...)` only for a complete version the caller can
retrieve and check. The client receives that last identifier on `verify`.
Recheck the exact version and return `Feedback("ready", verified_checkpoint=key)`
to permit a `finalize` callback. Both use the explicit `finalization` class.
The callback still controls authorization and delivery. No checkpoint is
automatically restored or sent. Timeouts and unsafe failures stop the loop.
No verified version returns `unverified`. Progress without a delivery receipt
at the last handoff returns `unconfirmed`.

The example gives a schema-invalid call one corrective response without
opening a hold. A new test failure can open a short hold. A successful
unrelated operation cannot clear an unresolved test. The fast guard
requires an explicit failure batch with no repair candidate. A single
unexplained nonzero return is insufficient to open the hard lane. The
count for `invalid_tool_call` is local to the latest batch, so raising
its threshold requires more invalid calls in that batch.

For repeated work the example tracks revisits with unchanged results and
cycles of multiple operations with varying feedback. Both are advisory.
The threshold edits move both ends of an equality predicate together.
Search the trigger, its count and the repeat decision's hold independently.
Calibrate on ordinary exploration and legitimate polling as well as stalls.

Tool edits preserve higher-priority branches bound to a single agent signal
matching `compaction`, `auxiliary`, `recovery` or `finalization`. They may bind either static
model and optionally disable tool definitions while preserving tool history.
Replay includes these calls in model usage and excludes them from main-task
handoffs. Main decisions can opt into generation limits as described below.
Other plugins, model-backed signals, dynamic selectors and nested guards
remain unsupported. Replay measures possible delivery changes. A different
dispatch cannot establish whether a correction or summary would succeed.

**Tune a generation limit.** [The tool takeover recipe](examples/tool-takeover.yaml)
inherits the client's budgets. It adds no per-decision caps or provider
deadline. Existing client, context-window and backend constraints still apply.
To run a **separate** 4K thinking / 8K total experiment, place the following
on the chosen static decisions of a copy and measure that copy independently.
The backend must support vLLM Chat thinking budgets.

```yaml
plugins:
  - type: request_params
    configuration:
      reasoning_budget_tokens: 4096
      max_tokens_limit: 8192
      default_max_tokens: 8192
```

The total includes reasoning. `max_tokens_limit` clamps an existing output
bound. `default_max_tokens` fills a missing bound. Neither increases a
smaller client limit. A provider's `total_timeout` separately bounds the
whole stream, including useful work after the first token.

To start from an unmodified parent, pass
`--tool-search examples/generation-search.yaml` to `replay-tool-policies`.
The optional `generation` section can coexist with `standby` and `structures`.
It names the editable decisions and the only fields and values to consider.
For example, to tune just the output cap on one decision, use

```yaml
generation:
  decisions: [hard]
  max_tokens_limit: [8192, 16384, 32768, inherit]
  max_candidates: 4
```

Each field accepts up to eight distinct positive integers or `inherit`.
For an absent field the search tries the listed integers in order. For a
configured field it tries removal if allowed and the nearest valid lower
and higher values. Removal drops that key and removes the plugin if empty.
It restores the caller or backend policy for that field. Other keys remain
in force. Each proposal changes one field on one decision. The search
visits each site before its next alternative and caps the entire generation
inventory at `max_candidates` (default 16, maximum 32), separate from
`max_extra`. Neither joint routing edits nor combinations of caps are
generated. Fixed side decisions and mixed plugins stay out of scope.
Only decisions with vLLM backends can gain a new reasoning cap.

Without this section the original search only adjusts explicitly set
reasoning and output caps. It halves or doubles one bound and uses a
midpoint when the other cap would be crossed. Defaults stay fixed.

Replay records the served limits in `cost_accounting.generation` as
`reasoning_budget_tokens` and `output_limit`. Compare provider-reported
`cost_accounting.reasoning_tokens` and `completion_tokens` with
`reasoning_budget_reached`, `truncated` and `no_answer`. A tool call counts
as output. Missing terminal flags are unknown. The flags record separate
observations, so hitting a thinking budget need not truncate the answer.

With generation search enabled, native replay binds numeric caller bounds
from each full Chat prefix to its request. This distinguishes an omitted
limit from missing evidence. A tighter bound needs recorded consumption
at or above that bound. Loosening or removing a binding limit needs a
recorded hit or truncation at the parent limit and room for an increase.
Unknown or partial usage cannot establish a new exposure. A same-model
budget edit counts as a policy change without adding or removing strong
calls. Exposure seconds measure the original calls. Only independent task
grades and timings can establish gains.

With explicit generation search, `generation.max_uncertain_candidates`
limits how many edits per parent may compete solely on incomplete evidence
(default 1, 0 disables probes, at most `max_candidates`). Only a tighter
effective bound qualifies. Prefer recorded reasoning without an answer,
then a held stream, then a verified cancellation with unknown progress.
The declared order breaks ties. An answer already in progress or missing
usage alone cannot open a probe. The preview reports `generation_probe`
and `uncertain_generation` separately from observed changes. The allocator
reserves no evaluations for probes. Uncertain rows contribute no changed
calls, exposure seconds or predicted savings. The limit does not exclude
edits supported by other requests with measured usage.

To try a source that the measured parent did not declare, pass
`--tool-search search.yaml` to `replay-tool-policies`. This optional file
belongs to Recipe Lab. Leave the deployed parent and its hash intact.

```yaml
standby: [tool_failure_event, recent_tool_error]
structures: [operator, branch, pair]
max_extra: 12
```

Sources are ordered, distinct members of `TRIGGERS` in
`recipe_lab/actions/tool_search.py`. New `invalid_tool_call` and
`unresolved_test_failure` sources start at a count of one. Pattern sources
start with a single crossing. Other new sources use existence checks.
Existing sources keep their predicates and
existing unused signals remain eligible for the regular trigger editor.
The cap applies to extra candidates before replay (default 16, maximum 32).
The verified packet carries these options through planning and signatures.
Omitting the file keeps the original inventory.

The optional `structures` list enables independent alternatives. `operator`
switches one multi-condition strong rule between AND and OR. A `branch`
adds a single standby source and a `pair` requires two standby sources
together. Both insert one new strong decision without a hold, one priority
above the fast fallback, only if that priority is free. A new branch
copies the common request parameters from the editable strong decisions.
With no such decision or with differing budgets, the lab skips new branches
(`shared_branch_budget: false`). The lab skips used
or ambiguous sources when building branches. It does not renumber rules.
Structure edits and standby attachments take turns under the same cap.
Each candidate changes one rule or adds one branch. There is no product
with hold lengths or other edits. A promoted branch can be tuned on a
subsequent stage with new parent evidence.

### Inspect response progress and shadow judgments

From `tools/recipe-lab`, inspect a single model's replay export. Supply a
provider token total only for exactly the same batch, time window and model.

```bash
python -m recipe_lab.evidence.stream_progress replay.jsonl \
  --model premium --first-answer-ms 120000
```

This offline threshold measures time after the first reasoning delta.
Late answers and streams still unanswered at the threshold are separate.
Old records without decoded events remain unknown. Offsets in this report
start at dispatch. Optional `--generated-tokens` reports the signed gap
against known completion counts, including partial counts. The gap stays
at batch level. A cancellation alone cannot identify a client idle timeout.

To preview eligible semantic questions on complete development prefixes,
build the local extractor once and run the command below.

```bash
(cd ../../src/semantic-router && go build -o /tmp/replay-tool-progress \
  ../../tools/recipe-lab/examples/agent-signal-ablation/replay_tool_progress/main.go)
python -m recipe_lab.evidence.semantic_shadow \
  --signals signals.json --prefixes prefixes.jsonl --public vllm-sr/auto \
  --fallback work --progress-bin /tmp/replay-tool-progress
```

The default preview makes zero model calls. To ask an already running local
System One server, add `--local-model MODEL --port PORT`. Bound the state
with `--max-bytes`, the call with `--timeout` in seconds and the accepted
choice with `--min-confidence`. Use a dedicated main fallback. Only eligible
OpenAI Chat prefixes are considered. New instructions reuse the repository
role question and, when a previous plain answer is available, the feedback
question. Tool review accepts one ambiguous paired result. It skips
incomplete, schema-invalid, repeated and already classified results.
The report contains labels and timings without prompts. `would_review`
counts explicit negative feedback or a tool failure on the fallback.
It is a hypothesis for review. This command never edits routing, grades,
replay signatures or promotion evidence.

### Review tool search coverage and generate candidates

Inspect `tool_search` in the replay report for active triggers, unused
signals, missing sources, the branch priority slot and whether the cap
truncated generation. The preview has no grades. After `search-stage`,
`coverage.tool_search` compares eligible edits with the same stage without
the extensions. A behavior reachable by both counts only once. Review
`newly_reached_failures` alongside each class's `passed_tasks`,
`failed_tasks` and `strong_call_delta` before spending evaluation budget.
These are dispatch changes on fixed development requests, not predicted
successes or savings.

For unchanged tasks, `coverage.by_task.*.parent_trigger` distinguishes no
observed strong trigger (`no_match`) from observed leaves whose edits
didn't move traffic (`matched`), fixed side calls, no strong rule, or
missing readings (`unknown`). A matching leaf does not imply that its
decision won. Check `status` for a lack of eligible edits. No conclusion
about unobserved future requests follows from an unchanged replay.

Use the same `global.router.routing_input` class sources and
`allow_request_extension_fields` as the measured deployment. Keep metadata
and opaque extensions in the original request. Unlisted extensions still
fail decoding. A committed window carries the normalized class header when
present. Without windows, supply `request_class_header` on that prefix when
the caller used the configured header. Never include a raw header map.

Build the helper from the same revision as the measured Router. From
`tools/recipe-lab`, with `$WORK` an absolute workspace path, run

```bash
(cd ../../src/semantic-router && go build -o "$WORK/replay-tool-windows" \
  ../../tools/recipe-lab/replay_tool_windows/main.go)
python -m recipe_lab.cli signal-evidence --records "$WORK/parent.jsonl" \
  --output "$WORK/signals.json"
python -m recipe_lab.cli replay-tool-policies --config "$WORK/parent.yaml" \
  --public-model "$PUBLIC" --strong "$STRONG" --fast "$FAST" \
  --signal-evidence "$WORK/signals.json" --prefixes "$WORK/dev-prefixes.jsonl" \
  --replay-bin "$WORK/replay-tool-windows" --output "$WORK/tool-evidence.json" \
  --report "$WORK/tool-report.json"
python recipe_lab/loop.py --workspace "$WORK" decide \
  --parent "$PARENT" --fast "$FAST" --signal-evidence "$WORK/tool-evidence.json" \
  > "$WORK/decision.json"
python recipe_lab/loop.py --workspace "$WORK" propose --base "$PARENT" \
  --decision-receipt "$WORK/decision.json" --out "$WORK/child.yaml"
```

Only propose an executable selection. Respect a measurement request or stop.
Keep the raw prefix file local. Each line contains the full request at one
dispatch. Set `request_id` to the signal packet's nonempty `replay_id` when
available, otherwise use its `request_id`. Use `protocol` equal to `openai`
(default, Chat Completions) or `anthropic` (Messages).

```json
{"request_id":"r1","protocol":"openai","request":{"model":"chat","messages":[{"role":"user","content":"Check the result"}]}}
```

Include every dispatch in each session from sequence 1 in order. The
parent's committed window provides the session and sequence. If the parent
has no holds, include an opaque `session` and integer `sequence` on each
line. Use development data only. Keep separate packets for distinct
parents. The tree requires exact coverage of its measured scope, including
any additional baseline prefixes. Supply a fresh packet when the scope
changes. A declaration or pinned manifest may restrict this search to a subset of
the native inventory on that parent. Unrelated edits and legacy comparisons
are rejected. Ordinary signal packets retain the stateless checks.

For an enrolled stage, pass the same packet to `search-stage` and
`signature --signal-evidence`. Save the allocator's selected
`proposal.space` as the space file. Supply its `proposal.value` to
`signature --value`, including `apply` for a joint edit. The structural
signature checks the typed edit, candidate bytes and complete request
scope against the pinned native replay. Its per-task hit counts refer to
strong-model deliveries. Added and removed count the two switch directions.
Use the resulting signature, space and signal packet on the v3 card.
The scheduler rechecks the signature before assignment. Only measured
task outcomes contribute to reward.

The helper commits a separate history per candidate and session. It checks
the parent decision, model and window diagnostics before releasing evidence.
The report includes single edits and joint step/exit edits. Integer fields
use adjacent positive values. A hold also has a disabled value, `0`, which
removes the entire block. This can expose previously suppressed repeats.
Removing the trigger instead leaves other triggers intact. Changing one
shared signal's threshold is skipped when it would affect multiple rules.

In `examples/tool-takeover.yaml`, the repeat decision has two independent
thresholds. Ordinary repeats stay within the current instruction. The
optional `resumed_tool_repeat` counts earlier identical pairs only when
the first fresh call after a text interruption returns the same result.
It cannot identify who wrote the message. Disable that trigger if repeated
checks across user turns are intentional. With `exit: repair` a different
observation alone does not release the model. A confirmed recovery can
release it early, and `steps` bounds the additional calls. Search the
thresholds, trigger membership, step budget and exit mode independently.

The separate `sweep` decision looks for the same nonempty feedback while
one argument varies. The first call is the reference. Three changes mean
four distinct calls. The example sets both `gte` and `lte` to 3 so only
that count triggers, even with no hold. Recipe Lab moves equal integer
bounds together and leaves wider ranges alone. A plain `gte` stays a lower
bound. In an explicit session the Router remembers the dispatched sweep
trigger for that decision. An overlapping pair with the same instruction,
argument position and feedback keeps it consumed even if the history slides
or the hold ends. This cannot extend a hold. A new instruction, changed
feedback or missing overlap allows fresh evaluation. Without session
continuity a lower bound can match every later call.
Tune `tool_turn_hold.steps` separately, including 0 for no follow-up.
With `exit: progress`, fresh feedback can end the hold early.

To search from an existing policy, include `tool_argument_sweep` in
`tool_search.standby`. A new declaration starts at three changes. To set
a different initial count, declare an unused signal in the recipe.
Polling and bulk acknowledgments can produce the same observation.
Review fixed-prefix coverage and actual task outcomes before adopting it.

Two optional standby sources use the same threshold edits as the sweep.
`tool_feedback_plateau` tracks growing arguments with identical output,
coordinated substitutions with a terse response and near-identical retries
with a changing identifier. `tool_result_cycle` starts at one after two
complete copies of an operation and result sequence containing at least
two different operations. Ordinary polling and repeated searches can
match either source. Both inspect at most 64 recent calls. They never
establish that a repair worked. Keep a negative control of useful
exploration and check where each proposed policy actually changes delivery.

For non-periodic returns to earlier operations, add `tool_revisit_run`
to the same standby list. With stable full results, A B C B A C produces
counts 0, 0, 0, 1, 2, 3. A new operation or adjacent duplicate resets the
count. A changed result for a known operation, recovery or verification
also clears the remembered operations. The same 64-call limit, threshold
edits and hold controls apply. Distinct new operations with identical
acknowledgments do not count. Repeated monitoring can still match.

Use `tool_failure_candidate` in `tool_search.standby` to test excluding
explicit access and availability errors. A lane with a single unqualified
`exists` test for `tool_failure_event` gets a replacement candidate when the
new source is undeclared. The other leaves, operator and hold stay intact.
This costs one edit under `max_extra`. The original event remains available.
No candidate can infer a missing status from an error message. If delivery
never changes on the recorded prefixes, there is no measured saving.

For an existing hold, Recipe Lab also proposes independent edits to
`retry_steps` from zero (off) up to the remaining budget of `32 - steps`.
This one-time reserve requires the opening test to remain failed or the
same operation to fail again within the window. Native replay recomputes
that evidence from paired calls. A parent audit uses `retry_pending`
before checking the dispatched step and limit. No reserve is added to a
served recipe unless an edit enables it.

For each policy, inspect `strong_calls`, `opens`, `holds`, `held_steps`,
`exits` and the directions of delivery changes. `repeat_on_return` counts
repetition already visible at handback, including a fresh matching
result after an interruption. This reports observations regardless of
the candidate's trigger threshold. `repeat_after_return` counts repeats
at the next recorded request in the same instruction, when observed.
`sweep_on_return` and `sweep_after_return` separately count visible argument
changes with unchanged feedback, independent of the chosen threshold.
These requests still come from the original execution. Identical model
sequences share one behavior class for this packet. A new packet can
separate them. The exploration preview has no measurement history and
does not authorize a trial. The ledger and allocator govern the next step.
Only actual graded executions can establish quality and elapsed time.

### Compare matched continuations

After a replay identifies a changed dispatch, an external runner can fork the
same development snapshot and execute both policies under the same budget.
Have the adapter audit actual deliveries and grade each resulting state
independently. Keep those grades out of the agent history. Compare the
adapter's JSON export with the following command.

```bash
recipe-lab compare-continuations --evidence pairs.json --output report.json
```

Use `schema: recipe-lab-continuations-v1`, `split: dev`, positive integer
`max_calls`, optional positive integer `max_us` and the SHA-256 fields
`protocol_sha256`, `parent_config_sha256` and `candidate_config_sha256`.
Freeze time accounting, stop rules, budgets, environment, cache restoration
and sampling settings in the protocol. The configurations must differ.
`pairs` is a nonempty array of objects with a unique `id` and two receipts
named `parent` and `candidate`. Each receipt has the following fields.

| Field | Meaning |
|---|---|
| `config_sha256`, `protocol_sha256` | The corresponding policy and common protocol digests |
| `snapshot_sha256`, `request_sha256`, `checks_sha256` | Shared starting state, first request with tools, and independent grader with its check definitions |
| `initial` | Identical map of check IDs to `pass`, `fail` or `unknown` at the fork |
| `stop` | `natural_stop`, `call_limit`, `time_limit` or `interrupted` |
| `steps` | Ordered responses with a full map of the same checks after each response |

For example, one element of `steps` might look like this.

```json
{
  "elapsed_us": 1352000,
  "strong": false,
  "input_tokens": 4100,
  "output_tokens": 95,
  "checks": {"existing": "pass", "target": "fail", "slow": "unknown"}
}
```

`elapsed_us` is strictly increasing cumulative time from the fork through
the response and its tools. Exclude setup and offline grading. Token counts
and the observed backend flag refer to that call only. Record a timed-out
check as `unknown`. Record a cut-off tool or generation as `interrupted`.
Do not substitute zero for unknown usage. The adapter owns the underlying
trace and grading provenance. The Lab checks the reported bindings, per-call
costs, check identities and stop conditions.

- `LOCAL_PROGRESS` requires a final strict gain over both the start and the
  other branch, preserving all passes and the same unknown set. A transient
  improvement remains visible in `first_improvement`.
- `DELIVERY_TIME` compares two natural stops with every check passing.
  Positive `delivery_savings_us` favors the candidate. Equal times give
  `TIE`.
- Interrupted or time-limited observations, incomparable grades and unchanged
  call-limited pairs stay `INCONCLUSIVE`. Observed cost remains available
  even when comparable delivery time is unknown.

These diagnostics never enter the search ledger or replace whole-task grades.
Keep the input and report separate.

### Screen development runs

For repeated development loops, screen existing runs for routing opportunities
and expensive mandatory work before picking tasks. Use the same development
matrix format, with one or more fixed arms. Supply DSH start-to-exit time in
`seconds` and copy `termination` from the solver receipt. When available,
supply `model_requests` and `model_request_union_seconds` together. The
union counts overlapping model requests once within each episode.

```bash
python recipe_lab/loop.py --workspace "$WORK" screen-dev \
  --manifest "$WORK/dev/manifest.json" --max-seconds 600
```

The default reference is 600 seconds. Read `routing_candidates` for same-task
quality contrasts and timing differences on jointly successful repeats across
distinct policies. A slow direct backend and a fast successful recipe make
an informative candidate. Include a reverse contrast or a cheap control to
catch regressions. The output retains the observations behind each contrast;
a single pair is a hypothesis. A long run with only one measured policy goes
to `investigate_slow`. Check long generations, excess model turns and
agent-selected tests before reserving more whole episodes.

Exclusion for fixed cost requires an independent benchmark-adapter audit.
The manifest can map a task in `required_cost_receipts` to a sibling JSON
file using `{"file":"cost-A.json","sha256":"…"}`. The file binds `study`,
`split`, `task` and `controls_sha256` to the matrix. Include a plain-language
`requirement`, the frozen `protocol_sha256`, `required_for_every_attempt: true`,
`stage` (`required_solver_work` or `official_grading`) and `observations`
with distinct `run_sha256` and measured `seconds`. The adapter verifies the
underlying requirement and timings. When even the shortest observed mandatory
work exceeds the reference, the task is listed in `excluded_tasks`. A
successful solution faster than the claimed mandatory solver time flags a
conflict for review. Official grading is timed separately. A full suite
voluntarily launched by DSH is part of the observed strategy.

For a task with an independent grading-cost audit and no solver run, put its
task ID and audited controls hash in the manifest's `unmeasured_controls`
mapping. A manifest containing exclusively unmeasured tasks declares empty
`tasks`, `arms` and `repeats` lists and omits the scores file and hash.
The screen can evaluate the fixed cost while reporting zero solver attempts.

Freeze the chosen development cohort before evaluating candidates. Preserve
each attempt's grade and cost. DSH runs tasks to natural termination.

The fixed-policy comparison counts strict passes first. Among equally accurate
arms it minimizes total time on the cells all tied arms passed. Remaining ties
follow the declared arm order. L0 applies that rule once per task across all
repeats, then measures the hindsight selection against the best fixed arm.
The report lists gained and lost passes, paired wall time on joint successes
and a second L0 calculation constrained to preserve each baseline pass.
Treat these as empirical comparisons over the measured arms. A new recipe
needs an independent evaluation to establish a gain.

Each task includes the observed time range and sample coefficient of variation
over repeats, with a separate coefficient on successes. `--mde-pair` selects
two fixed arms in advance. The pilot latency MDE uses mean paired differences
per independent task and reports approximate seconds per jointly successful
task. Its reporting threshold is eight jointly successful tasks with at least
two joint repeats each and observable between-task dispersion. It imposes no
constraint on running experiments. Repeats improve within-task estimates and
do not increase the number of independent tasks. Stage and request-level
counterfactuals and a time breakdown need additional evidence beyond these
task scores.

### Edit and inspect a tool-result window

Start from a verified development measurement whose recipe already has this
window. Declare the public entrypoint, recipe, decision, bound signals and
allowed inclusive upper limits in a YAML file. For example:

```yaml
schema: recipe-lab-window-space-v1
action: tool_result_window_upper
base_config_sha256: "<SHA-256 of the measured parent config>"
public_model: vllm-sr/real-ab
recipe: speed
decision: early_tool_fast
lower_signal: observed_tool_results
upper_signal: beyond_early_results
allowed_upper: [3, 8]
```

The decision must conjoin the positive lower count signal with the negated
upper count signal. Both count `assistant_tool_cycle`. A window ending at
eight therefore uses `NOT count >= 9`. A shared upper signal, a mismatched
parent or an out-of-range value fails validation. Create the candidate at a
new output path. Use the actual CLI and Go Router validators on that file.

```bash
python recipe_lab/loop.py --workspace "$WORK" propose --base "$PARENT" \
  --space space.yaml --upper 8 --out candidate.yaml
python recipe_lab/loop.py --workspace "$WORK" signature --base "$PARENT" \
  --prefixes "$TRAFFIC" --space space.yaml --upper 8 --candidate candidate.yaml \
  > signature.json
```

`PARENT` identifies the deployed configuration to edit. `TRAFFIC` identifies
one compatible development measurement supplying the observed request
prefixes. They can differ. The report pins both identities and the candidate.
For each task it reports observable and unknown requests, the old and new
predicate hits, and the changed calls. Validate changes in model selection on
the serving gateway using identical requests for both configurations. Record
the effective parameters, selected and returned models, and any refusal or
fallback. A fixture backend can establish what SR sent. Independently graded
whole tasks with the deployed models are needed to measure quality and time.

### Change the model for an existing first-tool decision

Use a measured parent with a static decision for requests that offer tools,
allow tool use and contain no visible assistant history. Declare the deployed
signal names and the tool-capable backend names from the provider registry.
This action accepts the three guards shown by the signal names below as the
direct children of an AND with `on_unknown: no_match`. The recipe must already
enforce declared capabilities and known context limits. Each allowed backend
must declare text and tools (including the Router aliases `chat` and
`tool_use`) and positive context and output limits.

```yaml
schema: recipe-lab-first-tool-space-v1
action: first_tool_model
base_config_sha256: "<SHA-256 of the measured parent config>"
public_model: vllm-sr/real-ab
recipe: speed
decision: first_tool_turn
tools_signal: has_tools
disabled_signal: tool_disabled
assistant_signal: assistant_history
allowed_models: ["strong", "fast"]
```

Run `propose --base "$PARENT" --space opening.yaml --first-tool-model fast --out candidate.yaml`
through the same CLI. It changes the sole static `modelRefs[0].model` on that decision.
The Router sees the history supplied for each request. A resumed client that
omits earlier messages can satisfy the condition again. Validate the candidate
on the installed CLI and Router, then probe with and without tools, explicit
tool disabling and existing assistant history. A smaller destination can be
ineligible for a long request or a large output allowance. Include such a
request when checking the deployment's rejection or fallback behavior.
`signature` and v1 schedule cards verify a tool-result window edit. A structural
edit (decision rank, choice label, projection boundary, direct cutoff,
conversation condition or first-tool destination) uses the same v1 card with a
`recipe-lab-edit-signature-v1` report:

```bash
python recipe_lab/loop.py --workspace "$WORK" signature --base "$PARENT" \
  --prefixes "$TRAFFIC" --space priority-space.json --value 319 \
  --signal-evidence packet.json --fast "$FAST" --candidate candidate.yaml \
  > signature.json
```

The report pins the space, candidate and signal-evidence packet. Its `by_task`
counts only requests that belong to the prefix measurement's tasks; the harness
request log next to the episode supplies the router request IDs that the DSH
receipt omits. Add `"signal_evidence": "packet.json"` to the v1 card so
`schedule` can re-run the same replay. Use `plan-space --prefixes ID` to apply
the same task scoping to the exposure report.
For a candidate supported by `plan-dev`, use its verified report and
a v2 card as described in [planning](#choose-a-configuration-and-development-task-before-starting-dsh).

### Schedule a paired development experiment

Freeze a JSON experiment card with this shape. Paths to the space, candidate
and signature are relative to the card. Use real measurement IDs and hashes.
New trials use a plan-backed `recipe-lab-schedule-v2` card. A v1 card remains
readable as history; `schedule` also requires its real paired `gateway_receipt`
and `gateway_receipt_sha256`, so a window signature alone cannot start a trial.

```json
{
  "schema": "recipe-lab-schedule-v1",
  "study": "tool-window-dev",
  "based_on": "<development parent record ID>",
  "signature": "signature.json",
  "signature_sha256": "<SHA-256 of signature.json>",
  "space": "space.yaml",
  "candidate": "candidate.yaml",
  "signal_evidence": "packet.json",
  "gateway_receipt": "gateway.json",
  "gateway_receipt_sha256": "<SHA-256 of gateway.json>",
  "hypotheses": ["Earlier handoffs reduce elapsed time.", "Handoffs add repair turns."],
  "prediction": "The wider window preserves the solved storage task and helps the planning task.",
  "guard_task": "mvcc-lsm-compaction",
  "target_task": "production-planning",
  "decisions": {
    "advance": "Confirm the gain on further development tasks.",
    "revise": "Review the changed calls and repair turns.",
    "drop": "Retain the parent and record the task regression."
  },
  "budget_episodes": 4,
  "repeats": 1
}
```

Use `recipe-lab-schedule-v2` when the signature comes from a `plan-dev`
report: point `signature` and `signature_sha256` at that report, omit `space`,
and keep `candidate` as the exact generated YAML. Tree-guided studies use
`recipe-lab-schedule-v3`: it adds `mode`, `tree_node` and `allocator_receipt`,
which must agree on the tree hash, the selected class and the
`EXPLORE`/`EXPLOIT` choice. Version 1 remains the card for typed edit spaces
and their window signature.

Run `python recipe_lab/loop.py --workspace "$WORK" schedule --card card.json`.
The first call pins the card and enrolls the study. When the status is
`run`, the adapter saves the returned `next.assignment_id` in the new
run's binding **before launching the worker**, and writes the same assignment,
controls hash, boot ID and monotonic start into `execution-start.json` in the
task run folder. Write the matching `execution-end.json` when the worker exits.
Give the task and exact configuration to the benchmark's normal runner. Let the
agent finish under the task's original conditions. Import the independently graded
run with `record`. For an incremental single-task packet, use the original
frozen task and controls; the measurement must contain exactly the assigned
task, and the card and deployment fingerprint bind it to this experiment.
Return the receipt with `schedule --card card.json
--attempt attempt.json`. For example:

```json
{"task":"mvcc-lsm-compaction","repeat":1,"role":"baseline",
 "assignment_id":"<ID from this slot>","measurement":"<record ID>"}
```

For an audited endpoint, runner or independent grader failure, supply
`invalid_run` (the run root containing `dsh/`) and its physical `arm`
in place of `measurement`. The adapter must capture same-boot start and
end receipts bound to the assignment, frozen controls and worker outcome.
Invalid attempts consume a budget slot. Their elapsed worker time has a
separate timing source from DSH's solve time. The frozen packet is checked for
the development split first, so a holdout receipt cannot charge this budget.
Preserve incomplete evidence for investigation. A retry gets its own assignment
if budget remains.
Reimporting the same receipt is idempotent. The command rechecks the stored
measurements before returning the next slot. Its budget applies to whole
attempts across both configurations.
The paired summary keeps strict wins, losses, joint-success time and total
attempt time distinct. A development advance calls for independent evaluation.

Read back the original card and its audited decision with the same workspace.

```bash
python recipe_lab/loop.py --workspace "$WORK" decision-summary --card card.json
python recipe_lab/loop.py --workspace "$WORK" next --schedule-card card.json
```

Both commands leave the schedule untouched. Before enrollment the summary
shows the prediction and fixed-prefix changes. During a run it reports progress.
After a terminal decision it returns the parent, candidate and evidence hashes,
fresh per-task strict results, paired elapsed time, invalid costs, next action
and conditions for reopening the experiment. Routing counts describe each
observed trajectory. The request-level comparison requires matching body bytes
and one completed backend observation per arm within the same task and repeat.
An empty intersection leaves the backend change unknown.

To investigate a strict failure with runner termination `native_output_limit`,
read `terminal` on the development case or completed schedule attempt. It
identifies the final client call, explicit request limits, finish reason, and
model-reported completion and reasoning tokens. Reasoning is included in the
completion total. An empty `explicit_request_limits` means the receipt has no
usable explicit limit. Missing finish or usage fields and the unobserved
upstream limit appear as JSON `null`. The case reference gives checks to make
before proposing an edit. A length finish alone does not trigger it.

Supply one `--schedule-card` per study to pass completed decisions to the next
proposer. The unpaired list always withholds assignment-bound measurements.
A changed source receipt invalidates readback.

#### Read execution usage

`loop record` saves each task's request usage in `cases[task].usage` and the
arm totals in `execution_usage`. The required `--strong` and optional `--fast`
label observed model aliases. The per-task DSH log counts dispatches, including
unsuccessful calls. For AgentBench, place the original `requests.jsonl` in
`RUN/TASK/` (or `RUN/` for a single task). A sibling `router-replay.jsonl`
adds backend charges and router-model overhead by matching the response replay
ID. The receipt retains the source hashes. Each request must match by ID or,
for older bridges, by a unique combination of selected model, HTTP status and
the exact proxy duration copied into the DSH log. Conflicting or ambiguous
matches leave the original DSH evidence in place.

`loop decision-summary` reports execution usage separately for the parent and
challenger. In a holdout matrix the assignment-bound native run can pin sibling
JSONL files in `usage_receipts` using the usual `file` and `sha256` references.
The keys are `dsh` for dispatch/response events, `native` for AgentBench requests
and `replay` for Router records. `improver-eval` reports one row per attempt
with its policy, task, repeat, duration and termination. Proposal-model tokens
remain in the search method's budget. An unpriced call still contributes its
known tokens. A missing counter or a partially priced arm has a null total
and reports its observed coverage. Cost per solved task-repeat includes failed
attempts and retries and is null when no task-repeat was solved.

### Check whether a matched-budget search comparison can start

Use `search-preflight --protocol protocol.json` through the same CLI before
comparing an existing skill, random search and a guided agent. A protocol
specifies `schema: recipe-lab-search-preflight-v1`, the study, development
parent (`based_on`), prefix record (`prefixes`), sibling space file and its
SHA-256, integer `seed`, and an identical budget for each method
(`episodes` and `proposal_model_tokens`). Proposal tokens measure the
optimizer's work. They do not set limits on the task-solving agent.

A v2 protocol (`recipe-lab-search-preflight-v2`) declares the four methods
including `tree_guided`, an optional frozen `tree`, and one or more
`action_spaces`, each with an inline qualification record. A space without a
passing qualification is excluded and blocks enrollment. Tree-guided studies
use a `recipe-lab-schedule-v3` card whose `mode`, `tree_node` and
`allocator_receipt` must agree with the tree and its allocation.

The `split_plans` object has a `dev` and a `holdout` entry. Set either to
`null` until its split is allocated. A frozen entry supplies a sibling JSON
`file` and its `sha256`. Each split file contains only its
`schema: recipe-lab-search-split-v1`, study, split, the ordered methods
`["existing_skill", "random", "guided"]`, and an `instruction_sha256` array
of unique task fingerprints. Use common allocations for all three methods.
The preflight checks overlap with the named development parent and the other
allocation. The study owner must also exclude tasks used for earlier tuning.

The existing protocol and command remain valid. In report v2 a historical
prefix result with both split plans can reach `protocol_ready`. Top-level
signatures still refer to the original `prefixes` record. Earlier v1 reports
called this paperwork state `ready_for_comparison`.

To measure action differences on the target workload, pass one or more
verified development records and the number of distinct candidates each
method may try. For example, with two trials per method:

```bash
python recipe_lab/loop.py --workspace "$WORK" search-preflight --protocol protocol.json \
  --target-prefixes "$TARGET_DEV_RECORD" --candidate-trials-per-method 2
```

The target receipts must belong to the frozen dev allocation and the exact
parent configuration identified by `based_on`. The historical prefix arm
can retain its original configuration. The report identifies missing tasks,
unknown coverage and the number of distinct new predicate signatures.
Once the target records cover the allocation, the same dev instructions can
serve as their own prefix source. The holdout is checked by allocation hashes.
The seeded representatives in `comparison` then use the target prefixes.
If two trials cover both distinct new actions, all methods can try the same
set. Testing selection among final configurations requires more distinct
choices than trials. An omitted trial count leaves that question open.

When the allocation hashes raw instructions and the solver hashes
rendered prompts, add `--target-dev-manifest PATH` and
`--target-dev-manifest-sha256 SHA` from the independent dev packet export.
Use `schema: recipe-lab-target-dev-manifest-v2`, the same `study`, `split: dev`,
a `template` object with `file` and `sha256`, and a `tasks` list of objects
with `instruction_sha256` and `instruction_file`. All file paths are relative
to the manifest. The UTF-8 template accepts the placeholder `{instruction}`;
it preserves line endings and whitespace in both files. The frozen task packet
must record the same template path and digest in `solver_files`. Preflight
reconstructs and checks each rendered prompt against the measured hash.
The legacy SWE v1 manifest uses `prompt-template.txt` and per-task `repo` and
`statement_file` to reconstruct the original solver's prompts. For solvers
that receive the raw instruction directly, omit the manifest and preflight
compares the instruction hashes directly.

`target_actions_distinguished` describes observed predicates. Use the
study's separate grader receipts and existing budget for execution decisions.
A preflight reports `search_executed: false`. It leaves
`paid_search_authorized` null because budget authorization belongs to the
study owner.

For frozen development objectives, historical skill replay, prospective
three-method enrollment and final scoring see [Search and evaluation](SEARCH.md).

#### Declare acceptance baselines

A `recipe-lab-search-preflight-v3` protocol uses the v2 split and action-space
format. It defaults to one fixed control named `parent`, the configuration
recorded by `based_on`. An explicit nonempty `baselines` list replaces the
default. Each ID is unique across baselines and methods. For example, add
these members to the protocol JSON:

```json
{
  "baselines": [
    {"id": "parent", "source": {"kind": "initial_parent"}, "objective": "deliver"},
    {"id": "all_strong", "source": {"kind": "direct_model", "model": "strong", "use_reasoning": true, "measurement": "rec-..."}, "objective": "save_strong"}
  ],
  "objectives": {
    "deliver": {
      "guards": [{"metric": "lost_passes"}],
      "improve_all": [{"metric": "seconds", "scale": "relative", "min_improvement": 0.05}]
    },
    "save_strong": {
      "guards": [{"metric": "lost_passes"}],
      "improve_all": [{"metric": "seconds"}, {"metric": "strong_requests", "min_improvement": 1}]
    }
  }
}
```

`frozen_recipe` pins another development measurement with a `measurement` ID.
`direct_model` also checks that the public entry routes to one unconditional
static backend and verifies each request's served model and reasoning mode
from its ID-matched Router replay. This control includes gateway forwarding.
A client-to-provider latency comparison requires a run against the provider endpoint.
For the latter, use the [provider endpoint receipt format](RUN_RECEIPTS.md).
Keep the existing `direct_model` source for an unconditional gateway route.

Copy the original AgentBench request log
and sibling Router replay before recording that development measurement. In
the holdout adapter pin both files in the native run's `usage_receipts`.
`reasoning_mode` and `reasoning_effort` can further constrain a direct source.
The protocol pins the deployment configuration, active runtime hashes, task
controls, source measurement and effective settings before search.

Every guard and every metric in `improve_all` must pass. If `improve_any` is
present, at least one of its metrics must also improve. A zero minimum still
requires a strictly positive gain. In the example, the candidate must retain
every pass on each control, cut total task time by at least 5% against the
parent, finish faster than direct strong and save at least one strong request
against direct strong. These margins and control policies are configurable. The default
parent objective requires zero lost passes and either more solved cells or less
wall time on joint successes. `lost_passes` counts task-repeat cells that only
the reference solved. `seconds`, `requests`, `strong_requests` and `amount`
include invalid attempts and retries; `amount` requires a matching `currency`
in the rule and in the charge evidence. Bounds use the metric's units unless
`scale` is `relative`, in which case they are fractions of the reference value.
The built-in goals are `preserve_guards_improve_delivery_or_time` and
`preserve_quality_reduce_strong_usage`.

New v3 searches compare every allocated development task before scoring a
candidate. Set `parent_evaluation` in the search protocol before enrollment.
The guard and target run first, followed by the other tasks in sorted order.

| Parent evaluation | Development assignments | Minimum budget for 12 tasks |
| --- | --- | ---: |
| `reuse_verified` (default) | Candidate only, one repeat | 12 |
| `fresh_paired` | Alternate the order of parent and candidate on each task | 24 per repeat |

Reuse requires a verified development measurement of the current parent,
including a valid grade, duration and matching frozen controls for every
task. A mismatch blocks dispatch. The adapter must fingerprint all relevant
conditions, including the runtime and cache policy. Choose `fresh_paired`
for independent confirmation or multiple repeats. Fixed external controls
still support a single repeat. Older enrollments retain their paired schedule.

The schedule and decision summary identify `reused_parent`. The summary
reports `parent_reference` per task separately from new attempts. Only new
attempts consume trial budget, including invalid runs. Promotion switches
the local reference to the verified new parent. Fixed acceptance baselines
and independent holdout evaluation retain their own evidence.

### Parallel development assignments

Set `"max_concurrency": 4` in a v3 preflight protocol to allow up to four
tasks from **one candidate** at once. The default is 1. Parallel evaluation
requires `reuse_verified` and one repeat. Keep `fresh_paired` serial so the
order of the two policies stays fixed. Record the same positive integer
as `concurrency` in each measurement's frozen controls, along with the
execution and cache policy. An absent width only establishes serial
evidence. Changing the width requires matching baseline measurements
and a new enrollment. Holdout assignments are unaffected.

For width 1, `schedule` retains its single `next` assignment. For larger
widths, a `run` response contains `assignments`, the complete list of
outstanding slots. One coordinator owns the card. Launch only unseen
`assignment_id` values and bind each one before execution. Polling or
resuming returns the same IDs for pending work. Recover existing launches
and receipts before starting workers after a restart. Submit one
`--attempt` per completion in any order. A verified invalid attempt spends
one episode and its retry gets a fresh ID if budget permits.

`spent_episodes + reserved_episodes` never exceeds the effective budget.
On a strict regression, `draining` stops new assignments. Finish and submit
every outstanding slot before closing the trial. Record wall time for the
batch separately from the sum of task durations used by the objective.

### Batch objectives

`penalized_seconds` charges the elapsed time of each successful task and
the full frozen agent budget of each failed task, including an early stop.
Invalid attempts add their actual elapsed time once. Real `seconds` and usage
still include every attempt. The budget comes from `controls.case.author_agent_timeout_s`,
`controls.case.timeout_seconds` or `controls.timeout_seconds`, in that order.
For packets without a deadline, declare a positive `failure_seconds` fallback
on the metric rule before enrollment. Every valid task-repeat pair needs
matching positive budgets. Missing or conflicting evidence cannot establish
an improvement. A holdout native run can provide the same `controls` object
bound by its `controls_sha256` (SHA-256 of canonical JSON).

For a batch objective, declare a guard on `resolved` and require an
improvement in `seconds` for each baseline. A gain on one task can then
offset a loss on another. To protect specific development tasks, set
`protected_tasks` on the v3 protocol. A paired loss on one of those tasks
stops the trial. The default parent objective still protects every pass.
`lost_passes` takes an absolute tolerance. Do not use relative scaling with
a reference count of zero.

Only a policy meeting every declared objective can earn positive credit
or displace a qualified incumbent. For resource improvements, credit uses
fractional savings, taking the best alternative and the weakest required
gain across baselines. An increase in resolved count earns one unit.
Among qualified policies, required improvements rank first in the order
resolved, total seconds, amount, strong requests and requests. Ties use
resolved count then total seconds. Joint-success times use total seconds
for ranking since the shared subset can change. Timing changes within
the card's minimum detectable effect are unscored.

#### Configure the order of qualified policies

V3 supports an optional study-wide `ranking` object. This example requires
at least the reference's pass and submission counts, plus fewer actual and penalized seconds.
The strong-request guard allows up to the reference's usage. Different
baselines may declare different constraints.

```json
{
  "objectives": {
    "delivery": {
      "guards": [{"metric": "resolved"}, {"metric": "submitted"}, {"metric": "strong_requests"}],
      "improve_all": [{"metric": "seconds"}, {"metric": "penalized_seconds"}]
    }
  },
  "ranking": {
    "priorities": ["resolved", "submitted", "penalized_seconds", "strong_requests"],
    "time_tolerance_seconds": 0
  }
}
```

Reference `delivery` by name from a baseline. Enrollment pins this order
for the seed and every trial. The best qualified policy is required at
freeze, including in fixed-root studies. Priorities run left to right.
Maximize `resolved` and `submitted` and minimize each resource. With a positive time
tolerance, retain contenders within that many seconds of the fastest
remaining time and compare the next priority. Exact scores break remaining
ties, then enrollment order. This tolerance compares candidates independently
of a card's minimum detectable effect against its reference.

Use `submitted` for the number of formally delivered task-repeat cells.
An independently graded wrong answer counts as delivered. A budget stop
without submission, including a residual artifact with a post-hoc grade,
does not. Invalid retries add time but never another submission. A paired
`lost_submissions` guard counts previously submitted cells now missing,
even if newly delivered cells offset the loss. It accepts an absolute
tolerance only. Holdout adapters declaring these objectives must supply
a boolean `submitted` in the pinned native or grade receipt. Disagreement
invalidates the receipts. Missing submission evidence leaves the metric
unknown. A pass count alone cannot certify delivery on failed tasks.

A submission priority needs a guard or required improvement just like a
resource priority. With complete receipts, each paired comparison reports
both `lost` and `recovered` under `submission_changes` even if the net
change is zero. The example ranks equal pass counts by deliveries before
time. Remove the priority to enforce the guard alone, or omit both for the
original comparison. Selecting `penalized_seconds` defaults to quality first,
then submissions when required, then penalized
time, then any required `amount`, `strong_requests` and `requests`.
Keep raw `seconds` as a constraint in these studies. A resource priority
needs a guard or required improvement supplying its value, with one currency
for `amount` and one consistent fallback for failure budgets. `resolved`
and raw `seconds` are available directly from the cohort. Pair-dependent
`lost_passes`, `lost_submissions` and `joint_success_seconds` cannot rank policies. Studies
without either new option retain the previous scoring and ranking rules.

In ranked studies the first priority that distinguishes a policy from
the tightest declared reference for that metric supplies the search reward.
A resolved-count improvement earns one unit. A resource improvement earns
the smallest fractional saving across its references. A tolerated regression
earns zero. A tie moves to the next priority. A time gain below the card's
minimum detectable effect is unscored. Metrics outside the priorities still
enforce the declared acceptance rules. In particular, requiring real elapsed
time to improve alongside penalized time keeps a delivery constraint without
rewarding shorter failed attempts. Local-only advancement still earns zero.
Use the same priorities for the entire study. To change them, enroll a new study.

**Cross-stage history.** A new stage excludes previously measured configurations
from exploration, including rejected trials. To compare distinct configurations
with native tool replay, pass `--replay-bin /path/to/replay_tool_windows` to
`search-stage` on promotion. Use the executable that produced both packets.
Recipe Lab checks the model choices on the selected parent's development
requests first. For possible matches it replays both policies on those requests
and the first distinct stage packet, including execution settings and handoff
transitions. Only a match to the same policy on both packets excludes an edit.
One changed request keeps it eligible. The stage saves distances, matches and
exclusions in `evidence.behavior_history`. Without comparable evidence the
check covers exact configuration identities only. A match describes observed
prefixes and does not establish equivalence on unseen inputs.

**Repetitions and sensitivity.** In a ranked v3 staged study with a verified
reused parent, add `"stability": {}` to the preflight protocol. Each task gets
one vote. The final selector averages repeated results for each task and
configuration, including failed repeats and retry costs, then applies the same
baseline requirements and priorities. A policy still needs a qualifying trial
in the current study. The stage reports changes in task outcomes and repeats
the selection with each task omitted in turn. These counts describe sensitivity
to individual tasks. They are not confidence levels or holdout results.

Optional settings inside `stability` include

- `"prior_studies": [{"workspace": "/path/to/lab", "study": "earlier-dev"}]`
  to bind previously closed trials at enrollment. Provide complete studies with
  matching development tasks and execution controls. Recipe Lab verifies their
  receipts and re-scores the individual observations with the current goals.
  Reusing one physical episode twice is rejected. Only byte-identical policies
  share results.
- `"prior_mode": "continue"` (default for new enrollments) also reuses
  verified complete development trials for exploration. Ordinary proposals
  skip configurations already measured in the named studies. Supply
  `--replay-bin` at stage creation for comparison across distinct native
  prefix packets. Set `"prior_mode": "scores_only"` for independent searches
  that combine observations only for scoring. Neither mode imports old rewards,
  stop counters, or trial charges. An old study alone cannot win a new one.
  On the identical parent and packet, all aliases of a measured edit share its
  observed delivery and first-intervention coverage. On different packets,
  exact configuration exclusions still apply. Behavioral exclusions require
  matching replay evidence on two distinct packets.
- `"confirmation_trials": 1` to allow a final slot for a full-cohort repeat
  when omitting a task changes the winner or removes all qualifiers, or a
  task's result has flipped. The default is zero. Confirmations use existing
  slots and episode budgets, leaving at least one exploration slot. A
  requested confirmation takes priority over a local repeat triggered only
  by two non-positive rounds with complete evidence. The receipt records
  the original trial in `measurement.confirmation_of` and the displaced
  trial in `measurement.deferred_repeat`. Stops and evidence repairs still
  take precedence on that branch. Inspect `blocked_confirmation` and
  `blocking_rules` in the portfolio proposals when a gate intervenes.
  For a confirmation, use the
  decision's stage, `receipt.parent` and `receipt.measurement.packet` to
  reproduce the original proposal with fresh executions. The active stage
  stays unchanged.

A staged trial can still advance locally by improving on the current
parent without meeting fixed improvement margins. This earns zero credit
and cannot qualify the policy for freezing. Stage and freeze receipts
distinguish `baseline_qualified` from `initial_parent_fallback`.
New portfolio enrollments compare the immediate parent and candidate using
the declared ranking and time tolerance. Each fixed guard must pass against
its declared reference. Parent guards also apply to the immediate parent.
For example, a required reduction in strong requests against a direct
endpoint does not impose the same reduction against each intermediate
parent. Protected task losses still prevent branch expansion.
A fixed development measurement covers its own
tasks and one repeat; uncovered cells produce `insufficient_evidence`. For a
ledger comparison supply `loop compare --search-study STUDY` to bind this
feedback. For v3 use `recipe-lab-search-selections-v2` without a separate
direct-strong hash. `search-freeze` emits one assignment per declared arm,
task and repeat. `improver-eval` reports `acceptance[METHOD].by_baseline`
and the all-baselines result separately from comparisons between methods.
For a single-method v3 study, the top-level `conclusion` gives that
method's overall holdout acceptance (`conclusion_scope: declared_baselines`).
For multiple methods, it describes the between-method comparison.
Paired runs of the same policy bytes retain their measured deltas. An
improvement objective reports `not_met` with reason `same_policy` for such a repeat.
Existing v1/v2 fixed-protocol studies retain their frozen two-control contract.

## Live verdict against sr-bench runs

`verify` drives sr-bench end to end for one candidate on a frozen split;
`live-verdict` replays the verdict for two runs that already exist. Both
record one live-tier ledger entry whose `bench_refs` cite the sr-bench run
IDs - the evaluation numbers themselves are never copied into the ledger.

```bash
# end to end: preview the routing distribution, then AB/BA pairs
recipe-lab verify --spec spec.yaml --split dev --cases splits/dev.jsonl \
  --candidate candidate.json --ledger ledger.jsonl \
  --srbench-bin vllm-sr --srbench-url http://127.0.0.1:9000 \
  --srbench-store ~/.srbench-store --candidate-targets target-a,target-b

# verdict for two recorded runs (guard floors from spec.gates, A3)
recipe-lab live-verdict --spec spec.yaml --split dev \
  --baseline-run baseline-id --candidate-run candidate-id \
  --candidate candidate.json --ledger ledger.jsonl --json
```

The three-state rule (INCONCLUSIVE > FAIL > PASS): incomplete, timed-out or
hash-mismatched evidence is INCONCLUSIVE; a breached guard floor fails the
verdict even when the objective metric wins; PASS requires the objective
improvement, every declared guard pass, every cost constraint within its
bound, and enough paired samples. `verify_promotion_evidence` replays a
recorded PASS from its ledger record for audit.

### Continue a search from a verified development improvement

For a staged search, use a v3 protocol with `stage_transitions: true` and
`methods: [tree_guided]`. Reserve the trial slots with `search-enroll`.
Set `budget.proposal_model_tokens` to `0` when the allocator and edit
materializer run without a proposer model. Before scheduling a second
trial, write the method's [usage manifest](SEARCH.md#compare-search-methods)
to `search-enrollments/<study>/tree_guided-usage.json` in the workspace.
Use an empty `calls` list for a search with no proposer calls. Include
the final usage manifest when freezing the search.
The split, baseline objectives, trial slots and total episode budget stay
bound to this enrollment. Initialize the stage from measured target-dev
prefixes of the initial policy.

```sh
recipe-lab loop --workspace ledger search-stage --study tune --parent REC \
  --fast FAST_MODEL --signal-evidence packet.json
recipe-lab loop --workspace ledger search-stage --study tune --decide
```

**Optional parent selection.** By default, the search follows one active
parent. To keep multiple parents eligible, add `parent_selection: portfolio`
to the staged v3 protocol above. Use `parent_evaluation: reuse_verified`
and a `ranking`, either explicit or supplied by `penalized_seconds`.
Start with the enrolled measurement covering the full development cohort.
Omitting `stability` enables per-task aggregation with zero confirmation
trials. Any configured confirmations share the trial and episode budgets
with exploration across all branches.

Poll `search-stage --decide` after each closed trial.

- For `status: prepare_parent`, read `parent_search.prepare`. Use its
  `card_path` for `--promote` in the command below and the latest top-level
  `stage_sha256` for `--from-stage`, even when the trial came from an older
  branch. Reuse the trial's paid episodes for `NEW_REC`. This registers a
  possible parent without committing the next trial to it. Poll again.
- For a dispatch, use the decision's `search_stage_sha256`, `receipt.parent`
  as `based_on`, and pinned `packet`. The selected branch can be older
  than the latest stage. Preserve the whole receipt, including the head
  recorded in `receipt.parent_search`.

Inspect `parent_search.comparisons` for local improvements and baseline
qualification. Branches share measured history and exclude exact duplicates
and verified behavior matches. Partial reversions affect priority only.
The allocator compares proposals using evidence available across branches,
such as paired timing, new task coverage and extra strong calls. A paused
branch can re-enter on a later decision. An eligible confirmation or
required measurement takes priority over a new edit.

New portfolio enrollments report `parent_search.repeat_impacts` while
budget remains. For each measured edit, the allocator checks whether one
more result like a previously observed full trial could change qualification,
the winner, or the choice of parent with time left to expand it. These
scenarios preserve the observed tradeoffs between tasks, time and resources.
They are sensitivity checks only and never contribute to the score. A
protected loss remains disqualifying. When the starting policy still leads
or no policy qualifies, a reserved confirmation may test a current challenger
that could win under this check. Optional losing-streak repeats wait behind
fresh proposals and are skipped without evidence of a decision change.
Required repairs and confirmation of sensitive leaders keep their priority.

Use the selected edit and the original allocator receipt in a v3 schedule
card. Set its top-level `search_stage_sha256` to the stage returned by
`--decide`. The scheduler verifies the decision before admitting a new
slot. Re-polling an open slot resumes its existing assignment.

For a staged window edit, use either the verified development plan or the
window signature plus a pinned real paired gateway receipt. The latter
must demonstrate the same route inside both windows and a route change
between the two upper bounds, for widening and narrowing alike.

A window signature counts tool-role messages in identified, hash-bound Chat
Completions dispatches. If no observed target request changes and some counts
are unknown, a new card defers with `insufficient target prefix coverage` and
reports the observed and unknown counts. A fully observed target with zero
changes keeps the `no observed target predicate change` reason. Already enrolled
cards retain their original diagnostic during replay.

To verify the Router's exposure independently on an older development record,
check the SHA-256 of the native request and Router replay logs for each task.
Join the native `x-vsr-replay-id` to the Router `id` and the packet
`replay_id`. Check uniqueness, coverage, the Router request ID, and the
recorded numerical conversation signals. Replay both hash-checked recipes
on these same rows, verifying every parent decision and selected model first.
Count predicate and route changes **per target and guard**. This reconstructs
the Router counterfactual from recorded signals. It cannot recover absent
client message roles or their content hash. A real paired gateway probe
independently checks route execution on its probe inputs.

Register a stage after `advance` in the single-parent workflow or
`prepare_parent` in portfolio mode. Supply the closed card, the latest
stage ID and target-dev prefixes from the measured candidate.
Use `--edit-space` to freeze an explicit legal edit space for the new parent.

```sh
recipe-lab loop --workspace ledger search-stage --study tune \
  --from-stage PREVIOUS_STAGE --promote completed-card.json --parent NEW_REC \
  --fast FAST_MODEL --signal-evidence new-packet.json
```

Each stage freezes its parent, prefix evidence and legal candidates in a
content-addressed `stage.json`. Closed trials update scores and search
history; the stage continues to evaluate exposure on its frozen parent
prefixes. A new staged card using a native signature must use that parent as
its signature's prefix measurement. A structural signature must also use the
stage's pinned signal packet. Re-running the same transition returns its
recorded stage. New prefix episodes count toward the same development budget.
Prefix episodes already paid for in the enrolled trials count once.
The development cohort, controls and repeats stay fixed across stages.

`search-stage --study tune` shows the active parent, verified best, open
slots and remaining budget. For new stages, inspect the
[coverage report](SEARCH.md#check-coverage-before-spending-a-trial)
to identify unreachable development failures before dispatch.
To resume from an ancestor in the single-parent workflow, add
`--from-stage CURRENT --rollback ANCESTOR`. Rollback preserves the verified
best and all consumed slots and episodes. Freeze the best policy for the
independent holdout with the same `search-freeze` entry point.

The stage reports `minimum_trial_episodes` for the enrolled parent evaluation
mode. If the balance falls below that minimum, `--decide`
returns `budget_exhausted` with the unused balance. With no eligible edit
or completed improvement, freeze the initial policy for holdout. A study
with no started trials can do this before opening a stage.

For a `MEASURE` receipt, use `measurement.target` for the candidate and
the paired cases. `propose --decision-receipt` reproduces the target's
bytes when its native edit is available. A graded repeat satisfies the
corresponding deferred request. A confirmed repeat following two scored
losses stops that stage in the single-parent workflow. New portfolios check
for independent delivery changes before stopping a branch after a losing
streak or a failed repeat. Invalid environments and outstanding evidence
repairs retain priority. A local advance clears the branch's losing streak.
The allocator checks all legal exploration and refinement proposals for
new delivery opportunities. It compares task coverage, new first changes,
additional strong calls and reversions on shared evidence. The selected
proposal and its coverage are recorded together in the decision receipt.

### Score one deployed candidate

`score-candidate` scores an authored v0.5 source YAML that is already
deployed against a saved baseline run. A coding agent submits its own
proposal through it (`--proposer agent:<id>`); no spec is needed.

```bash
recipe-lab score-candidate --workspace lab/ \
  --candidate config.yaml --proposer agent:claude-loop \
  --baseline-run baseline-id --baseline-target single \
  --candidate-target recipe --active-runtime-hash <sha256> \
  --guard-case case-17 --min-speedup-pct 5
```

The receipt is one JSON line and is saved under `<workspace>/sr-bench`.
`--candidate-run <id>` re-opens a submitted run instead of dispatching it
again. The exit code is 0 PASS, 1 FAIL, 2 INCONCLUSIVE.

## Reports, manifests and promotion drafts

The ledger is the single replay source for every human-facing artifact: the
same ledger renders byte-identically, and mixed dataset hashes are flagged as
not directly comparable.

```bash
recipe-lab report --ledger ledger.jsonl --output report.md
recipe-lab provenance --ledger ledger.jsonl --output manifest.json
recipe-lab record-draft --ledger ledger.jsonl --output promotion-draft.md
recipe-lab next --spec spec.yaml --ledger ledger.jsonl --output ctx.md
```

`report` also renders explicitly selected receipts from outside the ledger
(`--evidence path.json`, repeat in workflow order, `--background` for the
operator's own context); unknown or malformed schemas are refused and the
output is published atomically - a failed render never replaces an existing
report. `provenance` emits a `recipe-lab-run-v1` manifest whose vocabulary
aligns with the upstream provenance schemas (record IDs, ledger hash,
bench_refs). `record-draft` produces a docs/records draft from the latest
PASS live record for human review; drafts are never merged automatically.
`next` exports the agent context with the untrusted-material header and the
citable refs described above.

## Speed depth receipts

`recipe-lab suggest-depth` prints and saves one
`recipe-lab-sr-bench-depth-v1` receipt: `status` (`proposed` / `keep-parent`
/ `inconclusive`), the run and target identity (`dev_run`, `parent_target`,
`fast_target`), `parent_sha256`, `deployed_source_sha256`,
`parent_runtime_hash` and `output_policy`, the per-case `observations`
(`role` `move` / `protect` / `skip`, both finish reasons, the comparable
opening-request hash and whole-task seconds; case IDs only, never task
text), and when a threshold separates the observations `before`, `after`,
`candidate` and `candidate_sha256`. `report --evidence` renders the receipt
in supplied order; the saved receipt never changes shape even when Markdown
delivery fails (`report_error` on the receipt, evidence still on disk).
