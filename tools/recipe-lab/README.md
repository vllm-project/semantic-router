# recipe-lab

Closed-loop experiments for semantic-router routing recipes (RSI workbench).

This is the first slice of the [recipe-lab umbrella](https://github.com/vllm-project/semantic-router/issues/5404).
It turns "routing accuracy is X%" into a prioritized, executable fix queue:
every wrong outcome on a labeled dataset is classified into an actionable
error class ([#5489](https://github.com/vllm-project/semantic-router/issues/5489)),
and the class distribution decides where the later recipe-lab phases spend
effort. On top of the attribution report this slice closes the smallest
replay-tier loop ([#5490](https://github.com/vllm-project/semantic-router/issues/5490)):
propose candidate configs deterministically, evaluate them through the real
router against a frozen answer bank, and rank the results into an append-only
ledger - no LLM generation anywhere in the replay tier.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
```

## Commands

| command | purpose |
|---|---|
| `plan` | load and validate an experiment spec, print it normalized |
| `hash` | frozen dataset identity: sha256 over the raw bytes (A4) |
| `split` | deterministic group-wise calib / dev / frozen_test split (B) |
| `collect-replays` | pull `router_replay` records from the router management API and join them against the labeled case list (`--unlabeled` emits raw diagnostic rows) |
| `audit-tool-windows` | replay the recorded parent in dispatch order and compare its decisions and models with completed requests |
| `replay-tool-policies` | replay tool triggers, hold limits and exits independently on complete development prefixes and group identical deliveries ([guide](REFERENCE.md#replay-tool-policy-candidates)) |
| `compare-continuations` | compare paired development branches on independent checks and verified delivery times ([guide](REFERENCE.md#compare-matched-continuations)) |
| `signal-evidence` | normalize replay records into one deterministic per-request signal packet (`recipe-lab-signal-evidence-v1`) with explicit coverage exclusions |
| `attribute` | run the E1 / decision_mismatch / E2 / E3 misroute attribution over labeled records |
| `attribute-session` | session-aware agentic attribution: lane_flap / tool_loop_interrupted / selection_failed (sub-issue 6 P2) |
| `bank` | build / apply the per-case, per-model answer bank (`build` / `apply` / `import`) |
| `observe-labels` | C2 legacy path: the domain label each case actually hits, read from the real router's own replay records (seed config + labels + summary) |
| `observe-lanes` | C2 template path: the template lane each case hits, through an observation config the recipes' composer writes with placeholder models in every group |
| `profile` | C3: per-label / per-lane accuracy and token cost for every model, measured by the real model_eval scripts direct to each endpoint |
| `bindings` | C4+C5 template path: capability-aware bindings of the recipe's model groups per lambda, composed by the recipes' composer into validated candidates |
| `bootstrap` | C4+C5 legacy path: the real result_to_config per lambda (scaffold + candidate + sidecar), completed, validated and label-checked |
| `bundle` | C9: package one live PASS final record's evidence into a hash-bound reviewable directory |
| `propose-thresholds` | bounded single-signal threshold perturbations over a base config |
| `propose-rule-thresholds` | move every predicate site of one signal inside a decision's rule at once, with site provenance (C) |
| `diagnose` | label-free distribution diagnosis over unlabeled replay rows: dead/rare decisions, signal distributions, unreachable threshold sites (D) |
| `propose-calibrated` | rule threshold candidates at observed distribution quantiles, each sidecar citing its diagnosis (D) |
| `suggest-depth` | propose a Speed depth cutoff from a captured parent, its direct fast backend and one graded development run |
| `run` | replay-tier evaluation of candidate configs -> RANKED ledger records (A1/A5) |
| `ledger` | inspect or append to the evidence ledger (`show` / `append` / `top`) |
| `cases` | case-file utilities; `to-srbench` renders the labeled case list as an sr-bench dataset, and the printed `srbench_sha256` freezes into the contract's split declaration (X3) |
| `verify` | drive sr-bench end to end for one candidate: Preview routing, `--repetitions` AB/BA pairs, per-pair compare and the shared three-state verdict (I) |
| `live-verdict` | compare two already-recorded sr-bench runs -> PASS / FAIL / INCONCLUSIVE with guard floors from `spec.gates` (A3) |
| `profile-agentic` | AG5: aggregate per-model single-target sr-bench run reports into the agentic profile (recipe-lab-agentic-profile-v1) |
| `bootstrap-agentic` | AG5: generate an agentic candidate from the agent recipe template, the profile and the client identity contract, with per-lane evidence in a sidecar |
| `propose-session-policy` | AG6: cause-keyed one-variable session-protection candidates from a diagnosis or route-replay summary; drift releases and rejected selections come back as handoffs, not knobs |
| `run-agentic` | AG2: drive a real agent client (headless Claude Code) over a task file through one target, one session per task |
| `judge-agentic` | AG2: judge a run-agentic directory with the SWE-bench official harness -> sr-bench-shaped per-task results |
| `draft` | create a dataset-free, fixed-binding derivative of the installed Speed recipe |
| `loop` | drive the development ledger: `record`, `next`, `tree`, `state`, `plan-space`, `plan-dev`, `propose`, `schedule`, `decision-summary`, `headroom`, `screen-dev` and the search commands |
| `next` | export development attribution, casebook references and the next check as JSON |
| `report` | write a Markdown handoff from explicitly selected saved evidence |
| `provenance` | emit the `recipe-lab-run-v1` provenance manifest from a ledger |
| `record-draft` | draft a promotion package from the latest live PASS record |
| `score-candidate` | score one deployed candidate against a saved sr-bench baseline run |

Worked examples with a runnable spec and records live in
[`examples/`](examples/):

```bash
# validate and preview the experiment contract (runs nothing)
recipe-lab plan --spec examples/spec.example.yaml

# pull replay records from a running router and join them to labels
recipe-lab collect-replays --url http://127.0.0.1:8080 \
  --cases examples/cases.example.jsonl --output attribution-input.jsonl

# classify every wrong outcome and write the report
recipe-lab attribute --spec examples/spec.example.yaml \
  --records examples/records.example.jsonl --output-dir out/
```

`attribute` writes `attribution.jsonl` (one row per case; the file path plus
its content hash is the downstream reference - later recipe-lab phases cite
it as `attribution_ref`) and `report.md` (class distribution, E1 breakdowns
per signal family and per failing signal, decision confusion pairs, policy
deviation and per-domain E3 candidates).

## Replay-tier loop

The replay tier re-plays a frozen dataset through the real router for each
candidate config and grades answers by looking them up in the answer bank -
routing decisions always come from the real router, never from a Python
reimplementation, and no generation is invoked. The workflow:

1. **Frozen identity (A4).** The spec's workload pins every split's
   `content_hash`; `attribute`, `run` and the proposers recompute it before
   touching the data and refuse any drift (exit 2).
2. **Splits (B).** `split` cuts a labeled dataset group-wise into
   calib / dev / frozen_test; `frozen_test` is quarantined (replay / propose
   / attribute refuse to touch it) and reserved for the live verdict.
3. **Answer bank.** `bank build` asks each candidate model directly for every
   case once, offline; `bank apply` joins correctness onto replay records by
   (case, routed model). Each bank row must set `answer_ok` to JSON `true`,
   `false`, or `null` (ungraded). A quoted value such as `"false"` raises
   an error with the JSONL line number. Cases routed to a model without a
   saved answer are no-evidence, never wrong; a candidate above the coverage
   threshold is flagged with `coverage_warning`.
4. **Proposals.** `propose-thresholds` perturbs a single decision-signal
   threshold (bounded, clamped, baseline dropped); `propose-rule-thresholds`
   moves all predicate sites of one signal within a decision rule in one
   calibrated step. Both read the canonical v0.5 layout (signals and decisions
   live in `recipes[]`); a document with several recipes takes `--recipe
   <name>` or `--public-model <name>` to name the one to edit. Every
   candidate YAML is accompanied by a
   `<stem>.candidate.json` sidecar (kind / ref / change_summary /
   provenance / sites).
5. **Replay evaluation (`run`).** Each candidate boots the real router with
   the candidate config, the frozen cases are routed, grades come from the
   bank, and one RANKED record per candidate is appended to the ledger with
   the dataset hash and proposer provenance. `--reload hot` keeps one router
   alive and swaps candidates through the management API, falling back to a
   per-candidate restart when the API rejects the change. `--validate`
   pre-flights each candidate with the validator binary; rejected candidates
   never reach the ledger (exit 2 when all are rejected).
6. **Ledger.** `ledger show` filters by round / verdict / proposer, and
   `ledger top --spec` prints the best replay candidate by the spec's
   objective metric. Records are append-only, fingerprinted with stable
   content-derived IDs, and publication is atomic (a killed writer leaves
   the previous ledger intact). Appending the same content again stores
   nothing new, and writers are serialized by a `<ledger>.lock` file next to
   the ledger.

```bash
# cut the frozen dataset into splits (same dataset + args => byte-identical output)
recipe-lab split --cases labeled.jsonl --output-dir splits/

# calibrate a rule-level gate in one step (all difficulty sites 2.5 -> 1.75)
recipe-lab propose-rule-thresholds --base-config config.yaml \
  --signal difficulty --from 2.5 --values 1.75 --output-dir cands/

# a document with several recipes: edit the one a public model serves
recipe-lab propose-thresholds --base-config config.yaml \
  --public-model vllm-sr/software-engineering --signal verification --deltas 0.1 \
  --output-dir cands/

# replay evaluation over the dev split with pre-flight validation
recipe-lab run --spec spec.yaml --split dev --cases splits/dev.jsonl \
  --bank bank.jsonl --candidates cands/ --ledger ledger.jsonl \
  --router-bin build/bin/semantic-router \
  --mock-backend scripts/mock_backend.py \
  --output-dir out/ --validate --reload hot

# ledger
recipe-lab ledger show --file ledger.jsonl --tier replay --json
recipe-lab ledger top --file ledger.jsonl --spec spec.yaml
```

A ledger record example lives at
[`examples/ledger-record.example.json`](examples/ledger-record.example.json).

## Insight references

`run` and `ledger append` accept comma-separated provenance references which
are merged into the record's `candidate.provenance.insight_refs` (dedup);
unverifiable references are rejected (exit 2):

- `rec-<id>`: an existing ledger record ID
- `bench:<run_id>`: a benchmark run ID (format-checked only)
- `attr:<path>@sha256:<hex>`: an attribution artifact; the hash must match
  the file bytes
- `diag:<path>@sha256:<hex>#<anchor>`: a diagnosis artifact anchored at a
  location inside the file

## Diagnosis and distribution calibration (D)

Two label-free commands turn unlabeled traffic into a proposal basis:

- **`diagnose`** runs three checks over `collect-replays --unlabeled` rows:
  dead decisions (never matched) and rare decisions (hit but below the
  `--rare-pct` traffic share; `--expect-rare` whitelists legitimately rare
  decisions such as security containment - reported, never warned), per-signal
  quantiles / histogram / range utilization (`--utilization-warn` flags an
  under-used range, `--min-sample` warns about small samples), and rule
  predicate sites no traffic ever satisfies (unreachable). It writes
  `diagnosis.json` (`recipe-lab-diagnosis-v1`, input-hashed, byte-stable -
  the `next --diagnosis` input) and `diagnosis.md`. The diagnosis reads one
  recipe of the canonical v0.5 document and records it as `inputs.recipe`;
  a document with several recipes takes `--recipe <name>` or
  `--public-model <name>` to name the one to diagnose.
- **`propose-calibrated`** reads one signal's observed distribution from
  `diagnosis.json` and proposes rule threshold candidates at chosen quantiles
  (`--quantiles`) or at a target traffic share (`--target-share`, quantile
  `1 - share`). It delegates to the rule-level proposer, so sites sharing
  (signal, op, value) move together, inside the recipe the diagnosis names.
  Each sidecar cites the diagnosis it came
  from; a diagnosis whose config hash does not match `--base-config` is
  rejected (exit 2). `--from` restricts the move to sites currently at that
  value (the BUG-3 `2.5 -> 1.75` calibration).

```bash
recipe-lab collect-replays --url http://127.0.0.1:8080 --unlabeled --output raw.jsonl
recipe-lab diagnose --records raw.jsonl --config config.yaml --output-dir diag/ \
  --expect-rare local_security_containment,local_privacy_policy
recipe-lab propose-calibrated --diagnosis diag/diagnosis.json \
  --base-config config.yaml --signal difficulty --quantiles 0.75 --output-dir cands/
```

## Speed depth proposal

`recipe-lab suggest-depth` reads one completed sr-bench development run that
contains the captured Speed parent (`capture_recipe: true`) and its direct
fast backend, compares the first comparable opening request of each case,
previews the parent's routing natively (`vllm-sr route preview`), and moves
the observed cutoff below the lowest protected reasoning score:

```bash
recipe-lab suggest-depth --workspace "$WORK" --config "$PARENT_YAML" \
  --public-model "$PUBLIC" --strong "$STRONG" --fast "$FAST" \
  --dev-run "$DEV_RUN" --parent-target "$PARENT_TARGET" \
  --fast-target "$FAST_TARGET" --endpoint "$PARENT_ORIGIN" \
  --out "$WORK/candidate.yaml"
```

`--deployed-config` binds the materialized runtime YAML and its adjacent
`*.provenance.json` instead of the authored parent; `--signal` selects the
SystemOne signal (default `depth`); `--vllm-sr` overrides the CLI binary.
The `recipe-lab-sr-bench-depth-v1` receipt reports `status` (`proposed` /
`keep-parent` / `inconclusive`), the `observations` with their per-case
`role` (`move` / `protect` / `skip`) and both finish reasons, `before` /
`after` / `candidate` / `candidate_sha256` when a threshold separates the
observations, and the identity fields (`dev_run`, `parent_target`,
`fast_target`, `parent_sha256`, `deployed_source_sha256`,
`parent_runtime_hash`, `output_policy`). Candidates are published through
the shared atomic writer; the saved receipt never changes shape even when
Markdown delivery fails. A slower or unsuccessful fast case protects its
score - no proposal without separating evidence, and the returned candidate
is a development proposal that still has to earn a live verdict.

## Development loop

Already have a deployed recipe and independently graded development runs?
`recipe-lab loop` drives the planning and scheduling workflow over one
append-only development ledger:

```bash
recipe-lab loop --workspace "$WORK" record --run "$RUN" --arm speed \
  --config "$CONFIG" --public-model "$PUBLIC" --strong "$STRONG" \
  --hypothesis "Measure tool-result traffic on the strong model"
recipe-lab loop --workspace "$WORK" next > "$WORK/next.json"
recipe-lab loop --workspace "$WORK" tree --parent "$PARENT" --fast "$FAST" \
  --schedule-card card.json --signal-evidence packet.json > "$WORK/tree.json"
recipe-lab loop --workspace "$WORK" state --parent "$PARENT" --fast "$FAST" \
  --schedule-card card.json --signal-evidence packet.json > "$WORK/state.json"
recipe-lab loop --workspace "$WORK" plan-space --config "$CONFIG" \
  --public-model "$PUBLIC" --strong "$STRONG" --fast "$FAST" --anchor "$HAND_TUNED"
recipe-lab loop --workspace "$WORK" plan-dev --base "$PARENT" --fast "$FAST" \
  --anchor "$HAND_TUNED" --out-candidate "$WORK/candidate.yaml"
recipe-lab loop --workspace "$WORK" propose --base "$PARENT" \
  --space space.yaml --upper 8 --out candidate.yaml
recipe-lab loop --workspace "$WORK" schedule --card card.json
recipe-lab loop --workspace "$WORK" decision-summary --card card.json
```

`record` imports one arm behind its fingerprint. Include the predeclared task
IDs as `planned_tasks` in `dsh/frozen.json` to require exactly that denominator.
Keep missing runs and infrastructure failures in the experiment's coverage
report and retry them before recording a complete arm.

### Submission receipts

Endpoint and routed runs use the same terminal evidence. A verified grade
establishes submission even when the answer is wrong. An unfinished artifact,
a canceled request or a missing grade cannot establish submission or a
verified stop. Keep the original `termination` in `result.json`.

For an unsubmitted attempt set `submitted` to `false` in both `result.json`
and `execution-end.json`. The latter must carry the same `termination` and
the SHA-256 of the exact result bytes as `result_sha256`. Omit all grader
fields and `grade/score.json`. Budget stops (`timeout`, `agent_step_limit`,
`max_tokens`) use this pair. Retain any declared task deadline.

Other stops (`interrupted`, `stopped` or the existing `validation_error_loop`)
also require an independently verified `unsubmitted.json` from the producer.
The end receipt pins its bytes as `unsubmitted_proof_sha256` and repeats
its `classification`. For example, an adapter that verified an explicit
client stop can supply the following proof.

```json
{
  "submitted": false,
  "termination": "interrupted",
  "classification": "client_stop",
  "origin": "client",
  "result": "unresolved",
  "result_sha256": "<result digest>",
  "proof": {"stop.json": "<source digest>"}
}
```

Use `client`, `agent`, `policy`, `plugin` or `model` for the observed origin.
Place each source under `proof/` with its single-component name. The producer
checks the meaning of the source events. Recipe Lab verifies the source bytes,
result binding and consistency of the receipts. Producers that seal evidence
before packaging a result can instead bind `native-evidence.json` through
`result.native_evidence_sha256`. This manifest maps source identifiers to
digests. It must cover every proof digest, including the end receipt's
`native_status_sha256`. The measured `terminal_class` preserves the observed
cause separately from the runner's raw reason. Neither field issues a retry.
Missing evidence and infrastructure errors invalidate the measurement.

### Archived native receipts

For an AgentBench task that exhausted its step, time or output budget
or stopped after repeated invalid tool arguments,
the frozen case may include an `undelivered` map. Pin the
SHA-256 of each native receipt copied into the episode's `main/` directory:
`task-result.json` (the original task result), `dsh-run-status.json` and
`model.patch`. Keep the usual prompt, image, expected criteria, declared
timeouts, binding and request evidence. Set the normalized result's
`termination` to the matching `agent_step_limit`, `timeout`, `max_tokens` or
`validation_error_loop` and retain the measured duration. Omit judge fields
and the independent grade file.
The importer requires a failed task, matching native stop evidence,
matching patch presence, byte count and export status, successful request
receipts and, for timeout, elapsed time at least the declared agent deadline.

For `validation_error_loop`, also copy and pin `dsh.stdout.log`. Recipe Lab
supports the single-lead DSH invalid-argument failure. The session, bridge
failure and final turn error must agree. The log must link tool calls to
results by ID and show the same tool and argument error at least four times
in the last eight results. Keep other validation failures in the coverage
report until their evidence can be verified.

Each stop counts as a strict delivery failure with null test counts. An empty
patch has `grade_status: not_run_no_submission`. An exported patch has
`grade_status: not_run_residual_patch` and a `patch_sha256`.

To attach an independent diagnostic grade for an exported patch, pin two
additional files in the same map. Save the original verifier report as
`posthoc-report.json`. In `posthoc.json` supply `instance_id`, `patch_sha256`,
`judge_exit` (zero), `report_sha256` and `score` (the usual `correct` and
`criteria` against the planned tests). The adapter verifies the native
verdict and converts its report to that score. Recipe Lab checks the hashes,
task identity, exit status and complete criteria. Both files are optional
as a pair. A later grade requires a new frozen packet.

`record` stores that result under `posthoc_grade`. For comparisons with
undelivered tasks, `compare` reports strict passes, budget stops, residual patches,
reviewed patches and diagnostic passes for each arm under `delivery`.
An arm with other verified stops also has an `agent_stops` count.
Only strict delivery counts toward wins, losses, paired timings and advancement.
Graded submissions still require the complete independent grade.

`next` exports development attribution with related casebook references and, with
`--memory selective`, the three-part agent context (ancestor path, Pareto
front and recent reflections); `tree`
derives the read-only search tree (root, edit family, equivalence class,
completed study, cross-root ancestry) from the same ledger and cards;
`--signal-evidence` adds each class's changed-request signature and exposure
seconds, prunes zero-behavior classes, and lets `recipe_lab/search/control_map.yaml`
declare and verify every family's ordered flag and direction; `state` turns
that tree into the F1–F7 posture features and a rule-based
`STOP`/`MEASURE`/`EXPLORE`/`EXPLOIT` diagnosis (missing evidence stays `null`;
F1 needs a headroom matrix with `mde.independent_tasks >= 8`);
`plan-space` inventories the deployed recipe and its supported edits;
`plan-dev` ranks candidate probes on verified request prefixes; `propose`
materializes a bounded edit (typed `--space` values or a recipe replacement);
`signature` measures a window edit on observed prefixes; `schedule` and
`decision-summary` run and read back the paired whole-task experiment. The
commands preserve sibling recipes and frozen fields, refuse assigned
measurements without a completed schedule card, and keep report delivery on
stderr. The workflow and its receipts are documented in
[SCENARIOS.md](SCENARIOS.md) and [REFERENCE.md](REFERENCE.md#optimize-a-deployed-v05-recipe).

With a signal packet, `tree.evidence.parent_diagnostics` describes the current
development parent. It groups SystemOne scores, label counts, explicit errors
and timeouts by task and observed stage. Sample request and replay IDs locate
the source record. Inspect its retained request body, the named question in the
parent recipe and any scan-coverage receipt to investigate a concentrated
label. Prompt capture truncation describes the archived text. The exact input
seen by the classifier requires model-side evidence when absent from replay.

Each condition has its own rule path. The report forces that occurrence false
and replays priority selection, recording covering rules, branch transitions,
model switches and same-model execution settings. `impact` is null when any
scoped request lacks the evidence needed for that counterfactual.
`observed_impact` and `evaluated` describe the decidable subset.

## Bring your own recipe and benchmark

Recipe Lab does not run your benchmark. Three roles stay separate:

- **You** deploy the exact recipe and run your own harness, keeping each
  task's selection, transcript and independent grade.
- **The benchmark adapter** launches the stock agent, invokes the grader and
  exports evidence in one of the supported formats. For a scheduled study it
  also writes the assignment ID into the execution binding before launch.
- **Recipe Lab** chooses tasks, verifies receipts, compares results and
  records the decision.

1. **Freeze the parent.** Pick one canonical v0.5 file, record
   `sha256sum "$PARENT"`, and do not edit those bytes during the study. Any
   recipe works, not only Speed; see [custom parent
   requirements](REFERENCE.md#use-your-own-parent-configuration).
2. **Measure in your environment.** Deploy that file and run the stock agent
   with your harness. Keep the frozen task packet, per-task logs and the
   independent grader output.
3. **Export evidence.** If your runner can emit DSH receipts (`frozen.json`,
   per-task `protocol/provider/result/grade/requests` and `bindings`), import
   them with `record`. Otherwise export the audited matrix and read it with
   `headroom` or `screen-dev`. The Lab validates the files; it does not
   convert arbitrary traces. See [runner result
   formats](REFERENCE.md#runner-result-formats).
4. **Import the baseline.** `record` returns one measurement ID; a matrix
   manifest is read in place. `tree` and `state` then derive the read-only
   search tree and posture from the same ledger.
5. **Plan and propose.** `plan-space` inventories the recipe, `plan-dev`
   ranks probes, and `propose --base ... --recipe` submits a hand-edited
   candidate. `capture` and `decide` add live evidence and an allocator choice
   for a tree-guided study.
6. **Run a paired study.** `schedule --card` issues `next.assignment_id`; the
   adapter writes it into the binding, runs the baseline or candidate task,
   and imports the graded result. Then call `schedule --card --attempt` and
   `decision-summary`.

## Custom parent configuration

The parent does not have to be the built-in Speed recipe. Any canonical v0.5
document works if one entrypoint serves the public model you call, the target
recipe is not shared with another public name, the provider cards declare
their capabilities and limits, and the measured bytes stay unchanged. Freeze
and import it with `record` (or the matrix) before planning, then use
`plan-space --config "$PARENT"`, `plan-dev --base "$PARENT_ID"` and
`propose --base "$PARENT_ID" --recipe "$EDITED"`. A comparison requires the
same deployment outside the target recipe; [the parent
section](REFERENCE.md#use-your-own-parent-configuration) lists the exact
requirements and commands.

## Matched-budget search evaluation

To evaluate the optimizer itself, `search-preflight` checks the common search
space and allocations. `search-enroll` reserves each declared method's trial
slots (a v2 protocol adds `tree_guided`). `search-freeze` fixes each selected configuration and the controls
before `improver-eval` scores the held-out tasks. To evaluate a change to the
agent's skill, `skill-replay` compares two versions on the same historical
development evidence. [Search and evaluation guide](SEARCH.md)

## Cold start

No existing config to tune? Two starter paths exist before any dataset is
measured. Without a dataset at all, `draft` derives a two-backend Speed
recipe from the declared provider cards alone (`validate_cards`, native
eligibility, the `recipe-lab-v05-speed-draft-v1` receipt and the
`Serve two models before you have a dataset` scenario); see
[SCENARIOS.md](SCENARIOS.md) and [REFERENCE.md](REFERENCE.md#draft-a-two-model-speed-recipe).
With one labeled MCQ dataset, the cold-start chain generates, validates and
ships a candidate:

```bash
recipe-lab split ...                # freeze calib/dev/frozen_test identities first
recipe-lab cases to-model-eval ...  # C1: model_eval task renderings per split
recipe-lab observe-labels ...       # C2 legacy: domain labels the real router assigns
recipe-lab observe-lanes ...        # C2 template: lane assignments of a routing recipe
recipe-lab profile ...              # C3: per-model accuracy and token costs, direct to endpoints
recipe-lab bootstrap ...            # C4+C5 legacy: scaffold + candidate per lambda
recipe-lab bindings ...             # C4+C5 template: model group bindings per lambda
recipe-lab bank import ...          # C6: dev judged rows become the answer bank
recipe-lab run ...                  # replay ranking on dev (RANKED records)
recipe-lab verify --final ...       # live verdict on frozen_test (the only consumer)
recipe-lab bundle ...               # C9: package the promoted evidence
```

The template path (default; the spec declares `spec.template`) replaces the
legacy 14-domain seed config with an installed recipe template, and the
legacy path stays behind `bootstrap --legacy-domain-template`. `observe-*`
and `bootstrap` start the real router with mock backends; `profile` calls
the real model_eval scripts per model; every candidate passes
`config validate` before it lands on disk. `examples/cold-start/cold-start.sh`
chains every step from environment variables only (no private paths), skips
the stages whose inputs already exist, and stops at the first failure.

The `verify` model_eval driver (workloads with `driver: model_eval`) grades
baseline and candidate arms through their own routers and the S/W reference
arms direct to `spec.models`; `--tasks` must be the contract's declared
rendering (hash and task_id pairing checked), `--labels` rewrites the task
categories from the C2 labels, and the candidate's management endpoint must
confirm the exact `--candidate-config` is active before any arm runs (Y4). A
cost-matched random mix R is derived from the candidate arm's replay records
(C8) and judged beside the arms. `bundle` refuses any record that is not a
live PASS with `final: true`, re-binds every packaged hash (config,
skeleton/bindings, profile, Y2 classification projection) against the
candidate sidecar, and writes a byte-stable reviewable directory - any
mismatch or private-content match exits 2 without writing.

## Record format (attribution input)

One JSON object per line (the `router_replay` adapter emits this shape):

```json
{"case_id": "c1", "truth": "math", "matched_decision": "code", "routed": "local/model-b",
 "family": "d3", "answer_ok": false}
```

- `answer_ok`: `true` / `false` / `null` (`null` = no evidence; by the
  evidence-first rule unknown correctness is never counted as an error).
- `matched_decision` is the decision the router actually matched (renamed
  from the earlier `pred`; reading old records with a top-level `pred` field
  still works).
- `truth` is either the hand-labeled expected decision for that prompt (a
  string), or an object `{"signals": {...}}` carrying per-signal
  ground-truth facts: each fact is a label string (`"domain": "code"`), a
  number (`"difficulty": 3`), or a numeric predicate (`"difficulty": {gte: 3}`).
  Facts drive both the oracle policy's rule evaluation and the E1 signal
  judgment.
- Signal evidence (`signal_values` / `signal_confidences` /
  `decision_tier`) is carried verbatim from the replay record. Keys are
  `<type>:<name>` (e.g. `decision:difficulty`); choice-type decision signals
  store one probability per choice under `decision:<name>:<choice>`, while
  score-type signals keep the numeric score under `decision:<name>`. When
  reading a signal, values fall back per key from `signal_values` to
  `signal_confidences` (matching the router's own lookup).

## Error classes

| class | meaning |
|---|---|
| `correct` | routed as intended and answered correctly |
| `E1_signal` | a truth signal contradicts the record's observed signal evidence (needs signal-level truth: truth = `{"signals": ...}`) |
| `decision_mismatch` | matched decision != expected decision, judged without usable signal-level truth (fallback; with fully verified signal truth a decision miss is `E2_policy`) |
| `E2_policy` | decision or routed model deviates from the oracle-policy expectation, answer wrong |
| `E3_capability` | routing exactly as intended, answer still wrong |
| `suboptimal_routing` | policy deviation but still a correct answer (counted, never an error) |
| `no_evidence` | answer correctness unknown; never an error |
| `policy_gap` | truth (label or signal facts) not covered by the declared oracle policy |

## Oracle policy

The oracle policy is declared in the experiment spec under
`attribution.oracle_policy`; attribution never recomputes it from router
logic. Two forms are supported:

```yaml
attribution:
  oracle_policy:
    # form 1 (legacy): decision label -> intended model
    math: local/model-math
    code: local/model-code

    # form 2: signal-fact rules, evaluated top-down; first match wins
    rules:
      - when: {domain: code, difficulty: {gte: 3}}
        expect: {decision: domain_code_complex, models: [m/pro, m/max]}
      - when: {domain: code}
        expect: {decision: domain_code}
    default: {decision: simple_general}
```

String truths resolve through the label mapping; `{"signals": ...}` truths
evaluate the rules against the truth facts (unmatched and default-less cases
become `policy_gap`). A truth whose signals contradict the record's observed
signal evidence is `E1_signal` (the failing signal and its observed value are
recorded on the row).

## Signal family

`family` on attribution rows is derived from the case's own signal evidence
key type: `classifier:` -> `vela_classify`, `decision:` -> `vela_decisions`,
`projection:` -> `d3`; other key type segments surface verbatim. Records
without signal evidence keep whatever `family` tag the input record carries
(e.g. from `collect-replays --family`).

## Live tier

The replay tier's winner is cheap but not proof: it assumes answers are
routing-independent and knows nothing about real service behavior. The live
tier attaches the loop to sr-bench and adds evidence gates strong enough to
support a keep-or-rollback decision:

1. **sr-bench integration, not a parallel engine.** recipe-lab drives sr-bench
   through a thin `SrbenchCli` wrapper (`experiment` / `preview` /
   `candidate-plan` / `compare` / `report`); the ledger records sr-bench run
   IDs (`bench_refs`) and never copies evaluation results - sr-bench stays the
   single source of truth.
2. **`verify`** drives one candidate end to end: Preview confirms the routing
   distribution first, then `--repetitions` AB/BA pairs (even pairs lead with
   the baseline, odd pairs with the candidate), each pair re-running the
   baseline's frozen manifest and submitting a fresh candidate-plan, with
   per-pair compares and the shared three-state verdict. Reference-arm run
   IDs are cached so repeated invocations do not re-run expensive arms (M4).
3. **`live-verdict`** produces the three-state verdict for two recorded runs:
   INCONCLUSIVE > FAIL > PASS. Timeout or interrupted trials are INCONCLUSIVE,
   never FAIL; a declared guard floor (privacy / jailbreak safety, quality)
   that is breached fails the verdict even when the objective metric wins;
   missing guard evidence is also INCONCLUSIVE. Guard measurements are passed
   as rows (`--guard-measurements`) and never override the spec's floors.
4. **Identity discipline.** Frozen dataset and metric identity is enforced
   (A4 re-hash before touching data; sr-bench runs must bind to the split's
   dataset identity, X3); `frozen_test` is quarantined behind `--final`;
   transfer workloads are final-verify only (M5). AB/BA arm order is paired
   and explicit; paired statistics across repetitions carry an honest
   "statistical significance is not established" note. Cost gates read from
   the contract's objective constraints (E) with explicit cost assumptions.
5. **Promotion evidence replay.** `verify_promotion_evidence` re-checks a
   recorded PASS verdict from its ledger record alone, so a promotion claim
   can be audited without re-running anything.
6. **`score-candidate`** is the agent's own channel: it scores one deployed
   candidate against a saved sr-bench baseline run through the installed
   `vllm-sr benchmark` worker. The candidate plan must reproduce the frozen
   baseline (same cases, profile, seed and subject protocol) and match the
   expected active runtime hash before anything is dispatched. The receipt
   (`recipe-lab-sr-bench-run-v1`) is printed as one JSON line and saved
   under `<workspace>/sr-bench`. Exit codes follow the verdict: 0 PASS,
   1 FAIL, 2 INCONCLUSIVE.

## Reports and context

Reports, the provenance manifest and promotion drafts replay from the ledger
alone - the same ledger renders byte-identically, and a ledger mixing dataset
hashes carries a loud "not directly comparable" warning:

```bash
# run report (ledger-only replay)
recipe-lab report --ledger ledger.jsonl --output report.md

# provenance manifest: recipe-lab-run-v1, aligned with the upstream schemas
recipe-lab provenance --ledger ledger.jsonl --output manifest.json

# promotion draft from the latest PASS live record (a draft, never a merge)
recipe-lab record-draft --ledger ledger.jsonl --output promotion-draft.md

# per-request routing evidence from router replay records
recipe-lab signal-evidence --records replays.jsonl --output signals.json
recipe-lab signal-evidence --management-url http://127.0.0.1:8080 \
  --output signals.json

# next-round context for an agent (same input -> byte-identical output)
recipe-lab next --spec spec.yaml --ledger ledger.jsonl \
  --symptom timeout --output next-context.md
```

`next` opens with an untrusted-reference-material header, summarizes the
contract (objective, constraints, gates, split identities, budget left), the
ledger tail, the best replay candidate (A2: ranked by the shared
`best_replay` selection, matching `ledger top`), the last live verdict and
the latest attribution summary (read through the hash-verified
`attribution_ref`), each with a citable `--insight-refs` string. Optional
`--diagnosis` and `--symptom` inputs join diagnosis highlights and casebook
references - casebook entries are repository reference material, never
measurements of this run. Frozen-test case content is never exported.

`signal-evidence` normalizes router replay records into one deterministic
`recipe-lab-signal-evidence-v1` packet. Per request it keeps the matched
decision, the selected model, the observed duration, the published signal
values (`systemone:<question>` and `systemone:<question>:<label>`) and the
projection scores. A record that did not carry those facts is counted under
`coverage.excluded` with a reason instead of being read as an observed value.

`rule_replay` decides a choice label only when the published values can: a
condition-level predicate reads that option's probability, a two-option
question with a signal predicate is an operating point, and a signal predicate
the option fails proves a non-match. Otherwise the router matches the option
the model chose, and the replay record publishes every option's probability but
not the chosen key, so the condition is reported as unknown rather than guessed.

## Agent-driven loop

The [recipe-lab-loop skill](../agent/skills/recipe-lab-loop/SKILL.md)
packages this workflow for coding agents: read the evidence (`next`), propose
one candidate, evaluate, record the verdict. A candidate the agent authored
itself is submitted like any proposer output - pass the config through
`--candidates` (a directory, a comma-separated list, or a single path) with
`--proposer agent:<id>` (lowercase `[a-z0-9._-]`, e.g. `agent:claude-loop`);
the tag is recorded verbatim in the ledger provenance and is filterable in
`ledger show`.

## Scope of this slice

This checkout owns the replay tier, the live tier and the development loop:
contracts (spec/candidate/gates/budget/constraints), splits, the answer bank,
the deterministic proposers, replay evaluation through the real router, the
ledger, sr-bench integration, the three-state live verdict, and the
development loop (record, planning, paired scheduling, search tree, casebook,
headroom/screening and matched-budget search evaluation). Reports, context
export and provenance manifests are included and described above.

## Tests

```bash
pytest
```

`examples/smoke/calibration-smoke.sh` is fully offline (no GPU, no router):
it walks the synthetic pilot rows through `diagnose` ->
`propose-calibrated` and asserts the candidate matches the BUG-3 golden
result; the same flow is a unit test (`tests/test_calibration_smoke.py`).

`tests/native_srbench_run.py` is opt-in: it drives `score-candidate` through
the installed `recipe-lab` executable against the real sr-bench worker with
local HTTP fixtures, so it needs the Recipe Lab wheel on `PATH`:

```bash
pytest tests/native_srbench_run.py
```

## Configuration Self-Evolution (RSI Control Plane)

`recipe_lab.rsi` provides the live closed-loop control plane driven by a single unified proposer (`d3_stage_bo`: pluggable semantic decision model + multi-constraint STAGE-BO).

```bash
# Create an IntentSpec with one of 4 presets (cost_saver | balanced | quality_first | latency_first)
python -m recipe_lab.rsi.cli init \
  --output .vllm-sr/rsi/intent.yaml \
  --preset balanced \
  --min-quality 0.78 \
  --max-cost-per-1k 4.0 \
  --max-p95-ms 1500 \
  --decision-backend auto \
  --autonomy shadow

# Run one evaluation/proposal round or start the continuous live loop
python -m recipe_lab.rsi.cli autotune --intent .vllm-sr/rsi/intent.yaml --workdir .vllm-sr/rsi --rounds 1
python -m recipe_lab.rsi.cli autotune --intent .vllm-sr/rsi/intent.yaml --workdir .vllm-sr/rsi --every 300 --forever
python -m recipe_lab.rsi.cli rollback --intent .vllm-sr/rsi/intent.yaml --workdir .vllm-sr/rsi
```

Supported `--decision-backend` values: `auto`, `hosted_d3`, `local_d3`, `router_llm`, `openai_chat`, `none`. See `website/docs/tutorials/learning/self-evolution.md` and `examples/rsi-live/README.md` for full details.
