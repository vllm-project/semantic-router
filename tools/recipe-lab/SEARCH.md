# Search and evaluation

Run these commands from `tools/recipe-lab` with the same workspace and installed configuration as the development loop. The benchmark adapter runs the stock agent, obtains independent strict grades and exports evidence. The Lab chooses assignments and verifies the receipt files. The [worked scenarios](SCENARIOS.md) introduce the development loop. Python, PyYAML and pytest are sufficient to run its synthetic regression tests offline.

## Reuse one edit space across rounds

For a first search, `tree` and `decide` can discover edits from the parent
recipe and its development replays. An explicit manifest limits the allowed
edits. Use `propose --decision-receipt` to materialize the choice returned
by `decide`, including a joint edit or a named remeasurement.

Keep the parent's native edit declarations together in a dedicated directory.
`--edit-space` accepts an individual file, a directory (immediate JSON and YAML
files), or a manifest of sibling filenames and SHA-256 hashes. Use the same
manifest with `plan-space`, `plan-dev`, `tree`, `state` and `decide`.

```bash
lab() { python -m recipe_lab.loop --workspace "$WORK" "$@"; }
lab tree --parent "$BASE" --fast "$FAST" --signal-evidence "$PACKET" \
  --edit-space spaces > tree.json
jq '.evidence.edit_spaces.manifest' tree.json > spaces/manifest.lock
lab decide --parent "$BASE" --fast "$FAST" --signal-evidence "$PACKET" \
  --edit-space spaces/manifest.lock
lab propose --base "$BASE" --space spaces/manifest.lock \
  --space-member window.yaml --upper 8 --out candidate.yaml
```

Use a filename and value from your declarations for the last command. Add the
same study cards or `--legacy-comparisons` to both search commands when reading
history. Review the exported file list before freezing it. A manifest verifies
every listed file on reuse. To include a new declaration, regenerate the list.
Separate directories and in-memory inputs cannot produce one sibling manifest.

For a single-parameter study, put the allowed values of that one parameter in
one native edit declaration and pass its **manifest** as the only
`--edit-space` input. Passing the declaration or its directory directly still
allows automatic candidates. Before spending a trial, inspect the staged
candidate list and verify that every edit changes only the intended parameter.

Read `receipt.search_scope.status` when `selected` is null. An unconfirmed
space needs a manifest, missing replay evidence needs additional observations,
and allocation restrictions or a mode gate can prevent selection.
`exhausted_on_declared_space` applies only to the frozen declarations, built-in
classes and evidence for this parent. Check `partial_classes` and `excluded`
for coverage gaps. Explicit request scopes also limit which scores generate
semantic cutoff candidates.

The tree retains both trials when two priority edits induce the same complete
decision ordering, even with partial replay. Inspect `equivalent_classes` for
aliases. Replay-based equivalence requires complete matching destinations.
Each observed class reports `delivery.model_changes`, `same_model_policy_changes`
and `decision_only`. `delivery.exposure_seconds` is the historical duration of
the changed deliveries. A long request can take just as long on its new route.
The allocator uses the fraction of changed deliveries whose recorded demand
exceeds the destination's declared context or output limit. The router's
provider-bound token estimate and the model card must describe the deployment
being studied. Missing limits or demand leave the corresponding check unknown.

### Check coverage before spending a trial

Inspect `coverage` when opening a stage or running
`lab search-stage --study "$STUDY" --decide`. It describes the edits
available when that stage opened, on its fixed development requests.
Promotion recomputes coverage on the new parent. Rollback restores the
ancestor's snapshot. Existing stages without this field still work.

Compare `eligible_edits` with `behavior_classes` to see which edits share
a delivery pattern. `zero_behavior_edits` lists edits pruned on this packet.
Across classes each affected request counts once. A change in model or
delivery policy counts. A decision rename alone does not. Check `by_task`,
`uncovered_failures` and `unchanged_by_seconds` for failures or slow tasks
that none of the eligible edits reached. A missing or ambiguous replay can
leave a task `unknown`. An empty space has its own `no_eligible_edit` status.

`first_intervention_groups` counts distinct sets of first delivery changes
across the measured streams. Inspect each class's `intervention.first` for
the session, dispatch position, model change and target policy fingerprint
when available. Replay uses committed session sequences or the measured
case's ordered call IDs, never request ID sorting. Missing or ambiguous
order leaves this diagnostic unknown. Two edits with the same first change
remain separate candidates when their subsequent behavior differs.

`intervention.cost` separates added and removed strong calls. Check the
per-task distribution, peak, changes on previously passing cases, switch
delta within streams and longest strong run. Input counts use the parent's
recorded usage including cache buckets. Missing inputs leave the total
null and the observed subtotal visible. When both providers declare
comparable prices, `fixed_usage_price_delta` reprices the same observed
token buckets, reporting gross additions and net change. It cannot predict
new outputs, cache reuse, actual bills or the cost of later agent steps.

Treat counts as lower bounds when `partial` is true. `exposure_seconds`
sums recorded request durations and is null when timing is missing. It
cannot predict time saved, later agent behavior or final grades. This
diagnostic uses existing replays and does not change candidate scores.

To include measured single-call timings, pass `--paired-timings FILE` to
`signal-evidence`. A `recipe-lab-paired-prefix-timings-v1` file declares
`split: dev`, the `parent_config_sha256`, and a list of `pairs`. Each pair
identifies the recorded parent request by `parent_request_key`, pins
`candidate_config_sha256` and supplies the raw `candidate_replay` for that
same input. Include `parent_call` and `candidate_call` from the client's
config-bound call details. If the generated runtime hash differs from the
source policy hash, include the corresponding `parent_snapshot` or
`candidate_snapshot`. See the executable example in
[test_prefix_prior.py](tests/test_prefix_prior.py). The normalized packet
omits request bodies.
`delivery.prefix_prior` reports budget counts and the number of paired
deliveries. A timing prior requires measurements for every changed delivery
and complete replay coverage. During exploration, tied unpaired candidates
use new task and first-intervention coverage, then comparable cost and risk
indicators. Unmeasured candidates remain eligible. Extra tool
rounds, task outcomes and end-to-end savings require whole-task measurements.

During automatic joint discovery the tree can remove or change a masking rule
and resample a projection boundary on the newly exposed development traffic.
It replays the parent, both single edits and the pair on the same prefixes.
Prefixes where the second edit restores the original route can prove an
interaction. Only prefixes whose final delivery differs from the parent count
toward affected traffic. A frozen manifest limits the search to its declared edits.

## Freeze a development objective

Before opening development scores, save a `recipe-lab-objective-v1` JSON and its digest. Add `"objective": {"file": "objective.json", "sha256": "…"}` to the development matrix manifest passed to `headroom`. The declaration fixes the study, arm order and policy hashes, per-task controls, target and guard tasks, hashes of held-out task IDs, repeats, baseline, threshold values and any external checks. The report distinguishes thresholds measurable from the matrix and checks that require other evidence. Older matrices remain readable. The [objective fixture](tests/test_headroom.py) gives a complete example.

## Evaluate a skill revision

Casebook `sources` point to repository material for applying or testing a mechanism. The digests in `historical_evidence_sha256` identify the original operator-held reports or configurations. The measured figures retain their original denominators and deployment assumptions.

```bash
python recipe_lab/loop.py --workspace "$WORK" skill-replay \
  --point "$DEV_CARD" 2 --before-skill "$OLD" --after-skill "$NEW" \
  --revision-source "$DEV_COMPARISON" > "$WORK/packet.json"
```

The integer sets how many attempts are visible at the checkpoint. Give each agent its own skill and the same exported point. Each agent chooses `continue` or `keep_parent`. Save both choices in a file with the packet's `packet_sha256` and `choices[study][before|after]`. Each choice records its `choice` and `skill_sha256`. Repeat the command with `--decisions FILE`. The Lab freezes the paired choices before scoring the rest of the verified development history. Read lost advancing candidates and counterfactual remaining episodes separately. This tests one early-stop decision. A new task family provides independent evidence for transfer.

## Compare search methods

To improve one recipe with `tree_guided`, use the v3 staged protocol.
Declare the fixed acceptance baselines before enrollment. Each development
trial compares the challenger to the current parent. New v3 searches reuse
the verified parent measurement by default. Set
`"parent_evaluation": "fresh_paired"` in the protocol to run both policies
on each task. Check `minimum_trial_episodes` before dispatch. An advancing trial can
supply a new parent for the next edit. New enrollments also check every fixed
objective before crediting that advance or recording a new best policy.
When a staged study starts from a measured seed, new enrollments also score
that seed against the declared baselines. A qualifying seed can go directly
to holdout even if the search spends its last trial on a worse candidate.
Read `best.config_sha256` and `selection_status` from the stage status when
freezing. `best.origin` identifies the initial policy or a measured trial.
The allocator's latest `selected` identifies a proposal for a trial.

To evaluate tasks concurrently, set `"max_concurrency": 4` on a new v3
study and measure the baselines under the same conditions. See
[parallel development assignments](REFERENCE.md#parallel-development-assignments).
An adapter can drive one card with
`recipe_lab.evidence.batch.run_batch(plan, prepare=prepare, execute=execute, submit=submit)`.

- Pass the first `schedule --card` response as `plan`. Keep one coordinator
  per card. Leave candidate selection and retry decisions to the scheduler.
- In the `prepare(config_sha256, width)` context manager, verify the policy
  and cold start the participating services once. Keep them alive until all
  workers finish. Record the batch identity, cache policy and width.
- In `execute(resource, slot)`, isolate the session, work directory and
  transport logs by assignment. Use request-level usage for each task and
  keep shared provider counters at batch scope.
- In `submit(slot, result)`, import the evidence, submit the attempt and
  return the new schedule. On a worker error, recover saved receipts and
  reconcile launch IDs before resuming.

The final holdout evaluates the frozen
best policy against every declared baseline. A rerun of identical policy
bytes reports its measured differences and `same_policy`. See the
[baseline configuration](REFERENCE.md#declare-acceptance-baselines),
[stage commands](REFERENCE.md#continue-a-search-from-a-verified-development-improvement)
and [two-stage CLI regression](tests/test_staged_search_cli.py).

### Matched-budget method comparison

Use one workspace for the study. First run `search-preflight` on the common tool-window edit space, development allocation, independent holdout allocation and proposal/episode budgets described in the [command reference](REFERENCE.md#check-whether-a-matched-budget-search-comparison-can-start). Supply `--target-prefixes` for the allocated development tasks and `--candidate-trials-per-method`. Enrollment requires distinguishable options beyond the number one method may try.

1. Run `search-enroll` with the same preflight arguments and `--allocation FILE`. The file declares `schema: recipe-lab-search-allocation-v1`, the study name, the protocol digest and `methods`. For each of `existing_skill`, `random` and `guided`, assign as many unique, ordered trial study names as the common trial limit. This reserves future slots while allowing the method to choose its next candidate after reading the previous result.
2. Use the ordinary `schedule` command under each reserved trial name. The random method follows the seeded representative order from preflight. The first trial registration pins the parent measurement, parent configuration, guard and target tasks, their controls, repeats and per-trial episode cap for the whole study; a later card that differs is refused before an assignment is issued. Finish started trials. Unused slots and studies ending without valid grades are reported separately. Capture each proposer call's provider response ID and usage at execution time. A method can retain the parent when it finishes.
3. Run `search-freeze` with the same preflight arguments and `--selections FILE`. Use `schema: recipe-lab-search-selections-v1`, `protocol_sha256`, `direct_strong_sha256`, `holdout_repeats`, and a `methods` object. Each method declares its `policy_sha256`, ordered `trial_cards` and `usage`. Each file reference is a sibling filename and its SHA-256. A method selecting a changed policy needs an advancing development trial. `direct_strong_sha256` must identify a verified development measurement whose public entry routes directly to the study's strong model; the routed baseline cannot serve as its own direct control. Cumulative proposer usage is checked before each later trial is admitted, and the final total must stay within the enrolled ceiling. Started episodes finish under their normal conditions.
4. Give the adapter the returned `holdout_assignments`. They interleave the three frozen choices, fixed SR and the direct strong model. Before launching a run, write its `assignment_id`, `instruction_sha256`, `policy_sha256` and `controls_sha256` into its execution binding. Capture a distinct episode fingerprint, elapsed time and the independent outcome for every attempt. Keep native receipts and exporter provenance. Freeze scans every measurement already in the workspace, including raw and rendered prompt identities, under the enrollment and ledger locks before it claims the holdout tasks.
5. Run `improver-eval --study NAME --manifest FILE`. Use the audited matrix schema from `headroom`, with `split: holdout`, the `freeze_sha256`, and an explicit `invalid_attempts` array. Every row includes the freeze and instruction hashes plus pinned `binding` and `outcome` files. The outcome has the assignment ID, episode digest, seconds, assessment, pinned `native_run` and, for a valid grade, pinned `grade`; the native receipt must carry the frozen assignment and the independent grade must agree with the exported strict result. An episode already recorded in development evidence is refused. Both evaluation inputs and the stored verdict can be rechecked. A second, different matrix for the same study is rejected. When two methods deliver the same policy, their search costs remain comparable, and the Markdown report renders the guided-versus-method comparisons with independent task and repeat counts.

A fixed-root v2 or v3 comparison with `tree_guided` requires a pinned
`tree` at enrollment. Run `search-stage --study NAME --decide` to allocate
the next tree-guided slot. Each entry in `action_spaces` pins a passing
qualification. Window values indistinguishable on the development prefixes
share one representative. Use unique task names across development packets.
Tree-guided trials use a
`recipe-lab-schedule-v3` card whose `mode`, `tree_node` and
`allocator_receipt` must agree on the tree hash, the selected class and the
allocator decision. `MEASURE` repeats an existing candidate on the same tasks.

The usage manifest has `schema: recipe-lab-search-usage-v1`, `enrollment`, `method` and `calls`. Each call pins a sibling `recipe-lab-proposal-call-v1` receipt containing the enrollment, method, trial study and provider response. The response supplies its ID and prompt, completion and total tokens. A capture with no proposer calls uses an empty list. Completeness of exported calls, runtime timestamps and native grader correctness belong to the adapter.

Before dispatch, update
`search-enrollments/<study>/<method>-usage.json` in the workspace with all
known proposer calls including the current slot. A later slot requires this
file even when empty. Admission records observed calls and freeze rechecks
their digests. Missing or changed receipts invalidate the comparison.

For a synthetic check, declare `wiring_only: true` in the protocol or
evaluation manifest. Inspect `allocator_version`, pairwise `arm_divergence`,
`within_noise`, `unused_episodes` and `pilot_episodes` in the result.
Identical delivered policies cannot establish a quality advantage.
The acceptance experiment in [#8238](https://github.com/vllm-project/semantic-router/issues/8238)
still requires a real matched-budget, three-arm SWE-bench holdout with
frozen selections. Keep the protocol, allocator receipts and report together.

The scheduler checks the chosen configuration and the method's remaining whole-episode budget before dispatch. An invalid attempt consumes a slot in that budget. A task already in progress keeps the agent's normal termination conditions. The proposer or its calling adapter controls token spending while a proposal is generated. Final accounting verifies the exported usage against the enrolled ceiling.

The [CLI regression](tests/test_improver_eval.py) builds the input files, enrolls all three methods, completes their paired schedules, freezes the choices, exports a five-arm synthetic holdout and reads the final result twice. It also covers direct-control verification, prior-task and rendered-prompt overlap, episode reuse, changed grades and per-trial proposer usage. It can be run with `python -m pytest tests/test_improver_eval.py`.

A completed benchmark study is separate evidence from this synthetic fixture. Record the frozen protocol, policy and control identities, sanitized run references and the measured comparison in the study workspace, then cite that record from the PR or release note. The synthetic regression establishes the protocol; it does not replace benchmark-backed results.
