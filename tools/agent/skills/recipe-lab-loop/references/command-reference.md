# recipe-lab command reference

All commands print a single structured JSON document on stdout
(allow_nan=False, UTF-8); progress and logs go to stderr; no command reads
stdin. `live-verdict` and `verify` return the verdict code: `0` PASS, `1`
FAIL, `2` INCONCLUSIVE. Every other command returns `0` success or `2` for a
usage, contract or tool error, so an input error never reads as a FAIL verdict.

A usage error (unknown command, missing or conflicting argument) is itself a
JSON receipt on stdout, so there is always a document to parse:
`{"schema": "recipe-lab-cli-error-v1", "verdict": "INCONCLUSIVE",
"reason": "..."}`, exit 2. Contract and tool errors exit 2 with the reason on
stderr.

## Contract

- `recipe-lab plan --spec S`
  Load and validate the experiment contract and print it normalized; no
  experiment runs. Contract errors exit 2 with the reason on stderr — fix
  the spec and re-run. Every later command re-checks the same contract, so
  a spec that passes this command is the single source of truth for a round.

## Dataset identity and splits (stage 2)

- `recipe-lab hash --file F`
  Frozen dataset identity: `sha256:` + hash of the raw bytes (A4). The spec's
  workload records this hash; every command that touches the dataset re-hashes
  and refuses drift (exit 2).
- `recipe-lab split --cases C --output-dir D [--group-key source_id
  --ratios 0.4,0.3,0.3 --seed 42]`
  Deterministic group-level three-way split (B): `calib.jsonl`, `dev.jsonl`,
  `frozen_test.jsonl`. Same input + same flags -> byte-identical output.
  `frozen_test` is quarantined: only `live-verdict --final` may cite it.

## Case conversion (X3)

- `recipe-lab cases to-srbench --cases C --output O [--benchmark recipe-lab]`
  Deterministically render a cases JSONL as an sr-bench dataset
  (`case_id`->`id`, `prompt`->`messages`, `truth`->`answer`). Same cases ->
  byte-identical output, so the rendered dataset is freezable by hash.
  Signal-fact truths have no sr-bench answer to grade against and exit 2.
- `recipe-lab cases to-model-eval --source S --out O [--dataset D]`
  C1: render an MCQ source as model_eval tasks (`task_id`/`prompt_user`/
  `category` + answer letter; options rendered into the prompt). A cases
  mirror rides along, so `split` works on either file. The rendered file's
  hash freezes into the contract's `model_eval_tasks_sha256` (Y3); `verify`
  refuses a `--tasks` file that is not the declared rendering.

## Evidence intake

- `recipe-lab attribute --spec S [--split calib|dev] --records R
  [--cases C] --output-dir D`
  E1/E2/E3 misroute attribution; writes `attribution.jsonl`, `summary.json`
  (the summarize() result, read by `next`, G3) and `report.md`.
  The split manifest is re-hashed (A4); optional `--cases` verifies the
  attribution input against the split identity. `frozen_test` is refused.
- `recipe-lab attribute-session --records R --output-dir D`
  Session-aware agentic attribution over graded records that carry session
  evidence (`conversation_id` / `turn_index` / `session_action` /
  `selection_reasoning`, plus the record timeline and lifecycle fields).
  Writes `session-report.md` and `session-events.json`; evidence classes are
  `lane_flap` (adjacent model-bearing requests of one conversation on
  different models), `tool_loop_interrupted` (a failed selection after a
  lane switch inside a conversation) and `selection_failed` (a rejected
  selection, the P1 consumption of `lifecycle_state=failed` records, which
  are never deduped away).
- `recipe-lab collect-replays --url http://127.0.0.1:8080
  [--cases C | --unlabeled] --output R --family d3`
  Pulls router_replay records from the management API and joins them with
  labeled cases. Skipped rows are counted (`no_prompt`/`unlabeled`/
  `duplicate_prompt`), never guessed. `--unlabeled` skips the labeled join
  and emits one raw diagnostic row per replay record - the `diagnose`
  input; mutually exclusive with `--cases`.
- `recipe-lab bank build --cases C --models M1,M2 --endpoint U --output B`
  Direct per-case/per-model queries graded by `expected_contains`.
- `recipe-lab bank apply --bank B --records R [--output R2]`
  Joins correctness by (case_id, routed model); missing entries stay
  `no_evidence`.
- `recipe-lab bank import --spec S --profile-dir P --split dev --output B`
  C6: convert the profile's dev `judged.jsonl` into an answer bank without
  hitting any endpoint. Every row carries `case_id`/`model`/`answer`/
  `answer_ok` and the completion token count; duplicate task ids exit 2.

## Diagnosis and distribution calibration (D)

Both commands need no ground truth: they turn unlabeled traffic into
proposals.

- `recipe-lab diagnose --records R --config C [--recipe R | --public-model M]
  --output-dir D [--expect-rare d1,d2] [--rare-pct P] [--min-sample N]
  [--utilization-warn U] [--source "..."]`
  Three checks over replay rows: decisions that never fire (dead) or fire
  under `--rare-pct` traffic share (rare; `--expect-rare` whitelists
  legitimately rare decisions such as security containment - reported,
  never warned), per-signal quantiles / histogram / range utilization
  (`--utilization-warn` flags a signal using less of its known range;
  `--min-sample` warns when the sample count is too small), and rule
  predicate sites no traffic ever satisfies (unreachable). `--records` is
  the `collect-replays --unlabeled` output. Writes `diagnosis.json`
  (recipe-lab-diagnosis-v1, input-hashed, byte-stable - the
  `next --diagnosis` input) and `diagnosis.md`. The diagnosis reads one
  recipe of the canonical v0.5 document (`recipes[]`) and records it as
  `inputs.recipe`; a document with several recipes takes `--recipe <name>`
  or `--public-model <name>` to name the one to diagnose.
- `recipe-lab propose-calibrated --diagnosis D --base-config C --signal S
  [--from V] [--quantiles Q1,Q2 | --target-share F] [--op gte|gt|lte|lt]
  [--lo L] [--hi H] [--output-dir D]`
  Rule threshold candidates at the signal's observed distribution
  quantiles, or at a target traffic share (quantile `1 - share`). Uses the
  rule-level proposer inside the recipe the diagnosis names, so all rule
  sites sharing (signal, op, value) move together; each candidate sidecar
  cites the diagnosis it came from, and a
  diagnosis whose config hash does not match `--base-config` is rejected
  (exit 2). `--from` restricts the move to sites currently at that value
  (the 2.5 -> 1.75 BUG-3 calibration).

## Speed depth proposal

- `recipe-lab suggest-depth --config P --workspace W --out C
  --public-model M --strong S --fast F --dev-run R --parent-target T1
  --fast-target T2 --endpoint U [--deployed-config D] [--signal depth]
  [--vllm-sr BIN]`
  Proposes one Speed cutoff change from a captured parent and its direct
  fast backend over one completed development run: first comparable opening
  requests, a native `route preview` of the parent, fast-backend
  capability/capacity fit, observed scores, protected outcomes and atomic
  candidate publication (`loop.publish_config`). Prints the
  `recipe-lab-sr-bench-depth-v1` receipt; `proposed` carries
  `before`/`after`/`candidate_sha256`, `keep-parent` keeps the parent, and
  every protected reasoning score stays on the strong lane. Exit 0 on a
  usable receipt, 2 when inconclusive.

## Diagnosis and distribution calibration (D)

Both commands need no ground truth: they turn unlabeled traffic into
proposals.

- `recipe-lab diagnose --records R --config C [--recipe R | --public-model M]
  --output-dir D [--expect-rare d1,d2] [--rare-pct P] [--min-sample N]
  [--utilization-warn U] [--source "..."]`
  Three checks over replay rows: decisions that never fire (dead) or fire
  under `--rare-pct` traffic share (rare; `--expect-rare` whitelists
  legitimately rare decisions such as security containment - reported,
  never warned), per-signal quantiles / histogram / range utilization
  (`--utilization-warn` flags a signal using less of its known range;
  `--min-sample` warns when the sample count is too small), and rule
  predicate sites no traffic ever satisfies (unreachable). `--records` is
  the `collect-replays --unlabeled` output. Writes `diagnosis.json`
  (recipe-lab-diagnosis-v1, input-hashed, byte-stable - the
  `next --diagnosis` input) and `diagnosis.md`. The diagnosis reads one
  recipe of the canonical v0.5 document (`recipes[]`) and records it as
  `inputs.recipe`; a document with several recipes takes `--recipe <name>`
  or `--public-model <name>` to name the one to diagnose.
- `recipe-lab propose-calibrated --diagnosis D --base-config C --signal S
  [--from V] [--quantiles Q1,Q2 | --target-share F] [--op gte|gt|lte|lt]
  [--lo L] [--hi H] [--output-dir D]`
  Rule threshold candidates at the signal's observed distribution
  quantiles, or at a target traffic share (quantile `1 - share`). Uses the
  rule-level proposer inside the recipe the diagnosis names, so all rule
  sites sharing (signal, op, value) move together; each candidate sidecar
  cites the diagnosis it came from, and a
  diagnosis whose config hash does not match `--base-config` is rejected
  (exit 2). `--from` restricts the move to sites currently at that value
  (the 2.5 -> 1.75 BUG-3 calibration).

## Speed depth proposal

- `recipe-lab suggest-depth --config P --workspace W --out C
  --public-model M --strong S --fast F --dev-run R --parent-target T1
  --fast-target T2 --endpoint U [--deployed-config D] [--signal depth]
  [--vllm-sr BIN]`
  Proposes one Speed cutoff change from a captured parent and its direct
  fast backend over one completed development run: first comparable opening
  requests, a native `route preview` of the parent, fast-backend
  capability/capacity fit, observed scores, protected outcomes and atomic
  candidate publication (`loop.publish_config`). Prints the
  `recipe-lab-sr-bench-depth-v1` receipt; `proposed` carries
  `before`/`after`/`candidate_sha256`, `keep-parent` keeps the parent, and
  every protected reasoning score stays on the strong lane. Exit 0 on a
  usable receipt, 2 when inconclusive.

## Proposal and replay tier

- `recipe-lab propose-thresholds --base-config C --signal S --deltas=-0.1,0.1
  [--recipe R | --public-model M] --output-dir D`
  Deterministic single-variable threshold candidates (baseline dropped,
  clamped to [--lo, --hi]). Both proposers read the canonical v0.5 layout
  (`recipes[].signals`, `recipes[].decisions`). A document with several
  recipes (the multi-objective ones) needs `--recipe <name>` or
  `--public-model <name>` to name the one to edit; without either, a
  single-recipe document is assumed and several are a usage error.
- `recipe-lab propose-rule-thresholds --base-config C --signal S
  [--from V] --values V1,V2 --output-dir D [--decisions D1,D2
  --allow-partial --op gte --lo L --hi H --list-sites]
  [--recipe R | --public-model M]`
  Moves every rule-level predicate site of one signal to each target value,
  including sites under NOT branches (C; the BUG-3 golden case moves four
  `difficulty gte 2.5` sites to 1.75 in one shot). Each candidate config
  ships a `<stem>.candidate.json` sidecar with kind/ref/change_summary/
  provenance/sites that `run` records in the ledger.
- `recipe-lab run --spec S [--split calib|dev] --cases C
  --bank B --candidates D [--baseline-config B] --proposer P --ledger L
  --output-dir D --router-bin BIN --mock-backend M [--mock-extra-args "..."]
  [--validate [--validate-bin vllm-sr]] [--attribution-ref REF]
  [--insight-refs "..."] [--round N]`
  One router lifecycle per candidate; RANKED records land in the ledger.
  The split identity is re-hashed before any stack work (A4); the trial
  deadline is `budget.max_minutes_per_trial` (A5, timed-out candidates get
  `status=timeout` and never rank). `--validate` pre-flights each candidate
  with `<bin> config validate`; rejected candidates never reach the ledger,
  all-rejected exits 2. `--candidates` accepts a directory, a comma-separated
  list, or a single config path — the agent's own proposal entry: pass one
  config plus `--proposer agent:<id>` so the ledger records who proposed it.

- `recipe-lab cases from-replays --records R --output O [--granularity
  session|prompt|request] [--provenance P] [--duplicate-warn-pct N]`
  AG3: build route-replay cases from router replay records. The default
  granularity is `session` when the records carry conversation identities,
  else `prompt` (the J3 convention). Dedup rules and their effects are
  written into the provenance JSON; a duplicate share above the warning
  threshold (default 50 percent) warns toward a coarser granularity.

## Insight references (stage 2)

`--insight-refs` (comma-separated, on `run`, `ledger append` and
`live-verdict`) merges provenance links into
`candidate.provenance.insight_refs`; unverifiable references exit 2:

- `rec-<id>` - an existing ledger record_id (G1: every record carries one)
- `bench:<run_id>` - a benchmark run id (format-checked)
- `attr:<path>@sha256:<hex>` - attribution artifact, hash-verified
- `diag:<path>@sha256:<hex>#<anchor>` - diagnostic artifact with an anchor

## Live tier

- `recipe-lab live-verdict --spec S [--split dev|calib|frozen_test] --final?
  --baseline-run-id A --candidate-run-id B [--guard-measurements M]
  [--candidate J] [--insight-refs R]
  [--ledger L] [--srbench-bin vllm-sr --srbench-url U --srbench-store P]`
  Compares two sr-bench runs, applies guard floors, records the three-state
  verdict with gates and bench_refs. `frozen_test` requires `--final`
  (the promotion verdict is its only consumer, B).
- `recipe-lab verify --spec S [--split dev|calib|frozen_test] --final?
  (--baseline-run-id A | --baseline-manifest M) --candidate J
  [--candidate-targets T1,T2] [--repetitions N] [--work-dir D]
  [--guard-measurements M] [--insight-refs R] [--attribution-ref REF]
  [--ledger L] [--run-cache C]
  [--srbench-bin vllm-sr --srbench-url U --srbench-store P]`
  Drives sr-bench end to end for one candidate (I): preview routing first,
  then AB/BA repetitions (each pair re-runs the baseline's frozen manifest
  and submits a fresh candidate plan), per-pair compare, and the shared
  three-state verdict; any incomplete pair is INCONCLUSIVE. Exit codes
  follow the verdict (0 PASS / 1 FAIL / 2 INCONCLUSIVE or error). Repeated
  invocations reuse cached reference-arm run IDs (M4). `frozen_test` and
  transfer workloads require `--final` (M5).
- `recipe-lab score-candidate --workspace W --candidate C --proposer P
  --baseline-run A --baseline-target T --candidate-target U
  --active-runtime-hash H [--candidate-run R] [--guard-case ID]
  [--min-speedup-pct X] [--wait-seconds S] [--vllm-sr BIN]`
  Scores one deployed candidate against a saved sr-bench baseline run
  through the installed `vllm-sr benchmark` worker: the agent's own
  proposal, submitted as `--proposer agent:<id>`, with no spec. The plan must
  reproduce the frozen baseline and match the active runtime hash before
  anything is dispatched. Prints one JSON receipt
  (`recipe-lab-sr-bench-run-v1`, also saved under `<workspace>/sr-bench`);
  the exit code follows the verdict.
- Guards (A3): floors come only from `spec.gates`. `--guard-measurements`
  is a JSONL of measurements only - `{"name": "pii-recall-floor",
  "candidate": 0.97, "baseline": 0.96}`; a `floor` key in the file is a
  contract bypass and exits 2. `floor: baseline` in the contract resolves
  against the measured baseline value. A gate without a usable measurement
  is unevaluated (verdict INCONCLUSIVE); undeclared measurement names are
  reported but never veto.
- Constraints (E): `objective.constraints` declares economic conditions
  (`{name, metric, op gte|lte, bound: "baseline"|<number>, tolerance_pct}`);
  distinct from gates, which are safety vetoes. Verified sr-bench compare
  cost fields: `total_spend_usd`, `cache_neutral_cost_usd`, `cost_usd`,
  `evaluation_cost_usd` on the baseline_targets/candidate_targets entries.
  Unknown usage is null -> the constraint is INCONCLUSIVE (never zero).
  Constraint evidence lands in the record's `constraints` field.

## Reporting

- `recipe-lab ledger show|append|top`
- `recipe-lab report --ledger L --output R` - ledger-only replay with a
  consistency check.
- `recipe-lab next --spec S --ledger L [--diagnosis diag/diagnosis.json]
  --output C [--tail N]` - full agent context export (G3), byte-stable for
  the same inputs. Sections: untrusted-material header; contract summary
  (objective, replay_metric, constraints, gates, split names + hashes,
  budget used/remaining); ledger tail; best replay candidate (ranked by
  `objective.replay_metric` through the same `best_replay` selection as
  `ledger top`, A2); last live verdict with reasons, gates, constraints and
  bench_refs; latest attribution summary read through the newest record's
  hash-verified `attribution_ref`; optional diagnosis highlights (dead/rare
  decisions, unreachable threshold sites); and a citable insight-ref list -
  paste those refs verbatim into `--insight-refs` when proposing (step 3).
- `recipe-lab provenance --ledger L --output M` - recipe-lab-run-v1 manifest.
- `recipe-lab record-draft --ledger L --output D` - promotion draft from the
  latest PASS live record (human checklist included).

## Agentic tier (sub-issue 6)

- `recipe-lab profile-agentic --reports R [--reports R2 ...] --output P`
  AG5: aggregate per-model single-target sr-bench run reports into the
  agentic profile (per-model task success / cost / turns / truncation).
- `recipe-lab bootstrap-agentic --spec S --profile P [--template T] --client C
  [--recipe R | --public-model M] [--lambda X] [--local-model M] --out D
  [--validate]`
  AG5: generate the agentic candidate from the agent recipe template, the
  profile and the client identity contract; every lane's choice rides a
  sidecar with its rule and evidence (unmeasured-lane default rule when the
  profile has no lane data). The template is the canonical v0.5 document
  `--template` names; the rewrite edits one recipe
  in `recipes[]` - its decisions take the lane models and the recipe carries
  `candidate_requirements`. A document with several recipes takes `--recipe
  <name>` or `--public-model <name>` to name the one to rewrite.
- `recipe-lab propose-session-policy --config C [--diagnosis D]
  [--replay-summary S] --output-dir D`
  AG6: cause-keyed one-variable session-protection candidates (identity
  headers, stability weight, switch margin, agent identity header); drift
  releases and rejected selections come back as handoffs, not knobs.
- `recipe-lab run-agentic --tasks T --target U --out D [--only ID]
  [--retry-policy P] [--max-turns N] [--timeout-s S] [--env K=V]`
  AG2: drive a real agent client (headless Claude Code) over a task file
  through one target - one working directory and session per task; the
  local proxy journals identity headers and per-request ids.
- `recipe-lab judge-agentic --run-dir D [--judge-command C] [--dataset-name N]`
  AG2: judge a run-agentic directory with the SWE-bench official harness ->
  sr-bench-shaped per-task rows the paired machinery and AG7 gates consume.

## Cold start (sub-issue 8)

From n backend models plus one labeled MCQ dataset to a validated,
hash-bound candidate config. The template path (default) replaces the
legacy 14-domain seed config with an installed recipe template
(`spec.template`); the legacy path stays behind `bootstrap
--legacy-domain-template`. `examples/cold-start/cold-start.sh` chains the
whole flow from environment variables only.

- `recipe-lab observe-labels --spec S --split calib --out D
  --classification-config C --router-bin BIN --mock-backend M`
  C2 legacy path: start the observe seed, route every case through the real
  router and read the domain label each case actually hit from the router's
  own replay records. Writes `labels.jsonl`, `labels-summary.json` and the
  seed config; the seed's `label_coverage` lands in the provenance.
  `--classification-config` is the shared classification source (Y2): the
  seed and every candidate classify identically.
- `recipe-lab observe-lanes --spec S --split calib --out D --router-bin BIN
  --mock-backend M`
  C2 template path: the recipes' composer writes an observation config that
  binds every model group of the template recipe to placeholder models; the
  recipe's decision model assigns the lane, so the mock's answers are
  irrelevant. Writes `lanes.jsonl`, `lanes-summary.json` and the
  observation snapshot (template sha256 and observation config recorded).
- `recipe-lab profile --spec S (--labels D | --lanes D) --splits calib,dev
  --out D2 --model-eval-dir src/training/model_eval`
  C3: measure per-label / per-lane accuracy and per-question token cost for
  every model by driving the real model_eval scripts directly against each
  model's endpoint (no router). Writes `profile.json` (script hashes and
  full commands recorded) plus per-model result and token-cost directories;
  truncated or answer-less runs above the cap exit 2.
- `recipe-lab bindings --spec S --profile P --lambdas 0,0.1 --out D
  [--recipes-root R] [--platform cpu|amd|nvidia]`
  C4+C5 template path: routing-space check first (no headroom -> a
  "no routing space" report and no candidates), then per-lambda
  capability-aware bindings of each model group (weighted over the lanes that
  use it), composed into candidate configs by the recipes' composer; nothing
  lands before `config validate` passes. Provenance sidecars carry the lane
  and group tables and the binding inputs.
- `recipe-lab bootstrap --legacy-domain-template --spec S --profile P
  --model-eval-dir src/training/model_eval --lambdas 0,0.1 --out D
  --validate-bin vllm-sr --classification-config C --router-bin BIN
  --mock-backend M`
  C4+C5 legacy path: run the real `result_to_config.py` per lambda
  (scaffold + completed candidate + provenance sidecar), then the Y2 dev
  label agreement check against the observe seed (below 99% exits 2). The
  silent lambda-degradation warning (missing token costs) is refused.
- `recipe-lab verify --spec S --tasks T --labels L --candidate-config C
  --candidate-management-endpoint U --baseline-router-endpoint U2
  --candidate-router-endpoint U3 --model-eval-dir src/training/model_eval
  --ledger L2 [--final] [--lanes] [--repetitions N] [--python-bin PY]`
  C7 model_eval driver (workloads with `driver: model_eval`): verify
  bypasses sr-bench; each arm is one `multi_benchmark_eval.py` +
  `mcq_judge.py` run - baseline/candidate through their own routers, the S/W
  reference arms direct to `spec.models`. `--tasks` must be the contract's
  declared rendering (hash + task_id pairing checked); `--labels` rewrites
  the task categories from the C2 labels (rare-label merges and uncovered
  cases folded to `other` are recorded); the candidate's
  management endpoint must confirm the exact `--candidate-config` is active
  before any arm runs (Y4). A cost-matched random mix R is derived from the
  candidate arm's replay records (C8) and judged beside the arms; missing
  evidence reports why instead of guessing. `--lanes` switches the graded
  comparison to template lanes.
- `recipe-lab bundle --spec S --ledger L --record rec-... --out D
  --config FINAL.yaml (--skeleton S.yaml | --bindings B.yaml)
  --profile P --candidate-sidecar PROV.json [--private-pattern REGEX]`
  C9: package one live PASS `--final` record's acceptance evidence into a
  byte-stable reviewable directory (`config.yaml`, `config.diff`, `report.md`,
  `ledger.jsonl` excerpt, `provenance.json`, `PROMOTION.md`). Every packaged
  hash is bound: the config must match the record's `config_sha256`, the
  skeleton/bindings and profile must match the sidecar, and the config's
  classification projection must match the sidecar's Y2 hash; any mismatch,
  failed validate or private-content match exits 2 without writing.

## Development loop (sub-issue 9)

`recipe-lab loop --workspace W <command>` drives the development ledger over
independently graded v0.5 gateway runs (same surface as
`python tools/recipe-lab/recipe_lab/loop.py`). All commands print one JSON
document; report delivery goes to stderr.

The Lab consumes evidence; it does not launch the benchmark. `record` accepts
the DSH receipt layout (`RUN/dsh/...`); other runners export the audited matrix
for `headroom`/`screen-dev`. There is no universal trace converter. Any
canonical v0.5 recipe can be the parent: freeze its bytes and pass the same
file to `record --config` and `plan-space --config`.

- `recipe-lab loop record --run RUN --arm A --config C --public-model M
  --strong S --hypothesis H [--split dev|holdout] [--based-on ID]
  [--schedule-card CARD]`
  Import one complete independently graded arm behind its fingerprint
  (`RUN/dsh/frozen.json`, per-task run receipts, bindings). The frozen
  packet's split allocation binds; `--split holdout` seals evaluation data
  away from proposals. `--based-on` checks the parent deployment and, on
  dev, comparability of the frozen task/judge/window controls.
- `recipe-lab loop next [--symptom S] [--schedule-card CARD]
  [--memory selective --parent REC --fast F [--signal-evidence PACKET]
  [--headroom REPORT]]`
  Export development attribution: measurements (with per-case terminal
  details), comparisons, symptoms, excluded measurements and casebook
  references. Assignment-bound dev measurements stay withheld until their
  completed `--schedule-card` releases them. `--memory selective` adds the
  ancestor path (including older roots reached through `based_on`), the global
  Pareto front over same-family signature Jaccard and reward, recent
  reflections, and casebook cards tagged with each reflection's
  `explanation_class`; the export carries the untrusted-material
  `source_handling` notice. The default export is unchanged.
- `recipe-lab loop tree --parent REC --fast F [--schedule-card CARD]
  [--signal-evidence PACKET] [--headroom MANIFEST]`
  Derive the read-only search tree from the verified development parent and
  its completed schedule cards: root, edit families, declared equivalence
  classes and the studies attached to them, with the design reward mapping
  (`advance` / `revise` / `drop`; `defer` and invalid attempts are not
  counted), the cross-root `ancestry` chain, and the `control_map` report that
  verifies each family's ordered flag and direction. `--signal-evidence` fills
  `changed_requests`, `signature`, `exposure_seconds` and `directions` for the
  classes it can replay (including projection boundaries when the packet
  records the mapping source score; partial projection evidence is marked and
  never proves a class inert). Studies with no action predicate are attached
  through the card's pinned edit space and candidate ID. An untried class that
  re-routes nothing is moved to `excluded_classes` with `pruned: true`; this
  requires a complete edit signature on a sufficient packet. Inspect
  `evidence.exposure.parent_choice_profile` for option wins, recorded matches,
  ties and incomplete answers on the parent. An already studied class stays and is marked
  `zero_behavior_on_current_packet`. Window direction is per class, so a wider
  bound points `toward_fast` and a narrower one `toward_strong`. `--headroom` only
  pins the manifest hash for the later state layer. The command never writes
  to the ledger and never dispatches.
- `recipe-lab loop state --parent REC --fast F [--schedule-card CARD]
  [--signal-evidence PACKET] [--headroom REPORT]`
  Turn the same evidence bundle into the F1–F7 posture features and a
  rule-based mode diagnosis (`STOP` > `MEASURE` > `EXPLORE` > `EXPLOIT`).
  Missing evidence is reported as `null` with a reason; F1 only uses an
  activity-start headroom report whose `mde.independent_tasks` is at least 8,
  and the conservative brake turns consecutive non-positive
  exploration/exploitation rounds into `MEASURE`. The command does not
  allocate a candidate or dispatch work.
- `recipe-lab loop plan-space --config C --public-model M --strong S
  --fast F [--anchor A] [--reference R] [--edit-space FILE]
  [--signal-evidence PACKET] [--prefixes ID]`
  Inventory the deployed recipe, provider limits, active routing and the
  supported bounded edits (tool-result window, first-tool model, direct or
  ordered SystemOne depth, decision rank, choice label, projection boundary),
  with candidate/reproducible-reference handoffs. The top level reports
  `supported` and `unsupported_reasons`, so a template with no editable target
  is not read as "nothing to change". A direct SystemOne predicate becomes
  editable only when `--signal-evidence` observed at least two distinct scores
  for that signal; its classes are cutoffs between adjacent scores. The flag
  replays each editable rank, choice, first-tool, projection-boundary and
  direct-cutoff class over the recorded requests and reports
  `changed_requests` with `parent_mismatches`. `--prefixes ID` restricts the
  replay to that development measurement's tasks.
- `recipe-lab loop plan-dev --base ID --fast F [--anchor A] [--prefixes ID]
  [--comparison ID] [--depth-evidence FILE] [--out-candidate C]
  [--probe-receipt R] [--probe-config C]`
  Rank candidate probes over verified development prefixes: per-call
  matching, exposure seconds, token fit and the next check (collect more
  prefixes, probe the public gateway, verify a guard, plan the paired run).
  `--probe-receipt` verifies fixture/real gateway evidence for the emitted
  candidate; the passing report can enter a `recipe-lab-schedule-v2` card.
  `next.mode` exposes the same `STOP`/`MEASURE`/`EXPLORE`/`EXPLOIT` mapping
  used by `loop state` without changing the chosen action.
- `recipe-lab loop propose --base ID (--recipe R | --space S
  [--upper N | --first-tool-model M | --decision-priority N |
  --choice-label KEY | --projection-band VALUE |
  --semantic-cutoff VALUE]) --out C`
  Materialize one scoped edit: replace only the target recipe, or apply a
  pinned edit-space action (tool-result window, first-tool destination,
  decision rank, choice label or projection boundary). A
  `recipe-lab-rule-branch-space-v1` space already names its one SystemOne
  disjunct, so it takes no value flag.
  Sibling recipes, providers and entrypoints are preserved.
- `recipe-lab loop signature --base ID --prefixes ID --space S
  (--upper N | --value V --signal-evidence PACKET --fast F) --candidate C`
  Measure a declared edit on the observed request prefixes of exactly one dev
  measurement: old/new hits and changed calls per task, with both config
  identities pinned. `--upper` produces the window signature; `--value`
  produces a structural signature for decision rank, choice label, projection,
  semantic cutoff, conversation condition, rule branch and first-tool edits. A structural
  v1 card also sets `signal_evidence`, and its `by_task` counts only requests
  that belong to the prefix measurement's tasks.
- `recipe-lab loop schedule --card CARD [--attempt ATTEMPT]`
  Run and resume the paired whole-task study: verify the card's signature
  report, enroll with a prospective `assignment_id`, import each graded
  attempt (idempotent re-delivery; invalid runs consume a slot) and return
  the next slot or the terminal decision. A v1 card for a structural edit
  also names its `signal_evidence` packet; `schedule` re-runs the scoped replay
  before enrolling.
- `recipe-lab loop decision-summary --card CARD`
  Read the verified decision without dispatching work: per-task strict
  passes, joint-success seconds, invalid-attempt cost and the parent/candidate
  evidence hashes. For a `recipe-lab-schedule-v3` card it also reports the
  tree node, the allocator receipt (content plus SHA-256) and the optional
  `prediction_detail`; a v3 card without that detail is marked
  `prediction_detail_absent`. A completed decision writes one reflection card
  to the workspace `casebook.jsonl`, deduplicated by `study + card_sha256`.
- `recipe-lab loop compare --baseline ID --candidate ID
  [--disposition keep-baseline|advance-to-holdout] [--reason R]
  [--schedule-card CARD]`
  Record paired strict wins, losses and joint-success seconds for two
  comparable measurements; the disposition is a recorded conclusion, not a
  dispatch.
- `recipe-lab loop headroom --manifest M --scope dev|retired-holdout
  [--mde-pair BASE OTHER]`
  Read-only task-level analysis of an audited matrix: complementary strengths,
  the fixed-arm paired MDE and the work that would remain mandatory. It does
  not write the proposal ledger.
- `recipe-lab loop screen-dev --manifest M [--max-seconds N]`
  Classify matrix tasks into routing opportunities, quick controls and
  investigate-slow cases; `--max-seconds` is the reference time for a complete
  task, not a solver limit.
- `recipe-lab loop capture --management-url URL --output FILE
  --expect-config-sha256 HEX [--expect-decision-model M] [--config C]
  [--measurement REC] [--min-replay-coverage F]`
  Capture live route evidence from the management API under the pinned
  configuration; use it to supply `--signal-evidence` to `tree`/`state`.
  `--measurement` also requires the packet to cover that record's harness
  replay IDs (95% by default); a record without harness logs is refused.
- `recipe-lab loop decide --parent REC --fast F [--schedule-card CARD]
  [--signal-evidence PACKET] [--headroom MANIFEST] [--edit-space FILE]`
  Return the allocator receipt for a tree-guided study: the selected class,
  `EXPLORE`/`EXPLOIT` mode and the tree identity that a v3 card must repeat.
  `EXPLORE` falls back to an adjacent untried class (`effective_mode:
  EXPLOIT`) when nothing untried remains, instead of repeating a finished
  study; a class that already has a counted study is never allocated again.
  With `--signal-evidence`, the command exits with `signal evidence is
  insufficient: ...` unless the parent contributes request scope, the packet
  covers at least 80% of both the parent and the combined scope, the recorded
  routing agrees with the parent and at least 20 requests survive. When every
  parent case passes and no counted study regresses a guard, strong-lane edits
  remain eligible with a reduced exploration prior. They can shorten a tool loop.

### PR14: multi-family search protocol (v2), card v3 and the casebook

- `search-preflight --protocol P [--schedule-card CARD] [--target-prefixes RX]
  [--candidate-trials-per-method N] [--target-dev-manifest FILE
  --target-dev-manifest-sha256 HEX]`
  v2 protocols declare `schema: recipe-lab-search-preflight-v2`, a
  `methods` list that contains `tree_guided` plus at least one control,
  `tree` (file/sha256 or null) and `action_spaces`. Each space entry is
  exactly `{file, sha256, qualification: {file, sha256}}`; the qualification
  record (`recipe-lab-action-space-qualification-v1`) pins the space, the
  parent config, exposure, class count, headroom and capability. An excluded
  space adds the `excluded_action_space` blocker and prevents enrollment.
  The report carries `qualified_action_spaces`, `excluded_action_spaces`,
  the declared-set `space_sha256` and the qualified-only
  `qualified_space_sha256`, plus `distinct_new_classes` over `class_id`s.
- `search-enroll --protocol P --allocation A`
  Reserves ordered trial slots for every declared method. The allocation
  schema is `recipe-lab-search-allocation-v1`; its `methods` must equal the
  protocol's method list.
- `search-freeze --protocol P --selections S`
  Freezes each method's final candidate and every control before holdout
  grading. The split plans must declare the same method list as the protocol.
- `improver-eval --study NAME --manifest M`
  Scores the frozen study on the independent holdout and reports
  `arm_divergence` (distinct candidates tried per arm),
  `tried_candidates_per_method` (the same counts under an explicit name),
  `unique_final_candidates`, and `conclusion: INCONCLUSIVE` when every arm
  froze the same policy.
- `recipe-lab loop casebook-export --output FILE`
  Validate and export the workspace `casebook.jsonl`; duplicate ids are
  rejected. Cards may carry `predicted_change`, `observed_change`,
  `allocator_receipt`, `tree_node`, `rules_out` and `reopen_if`.
- `recipe-lab loop casebook-merge --input FILE [--cases CASES.json]
  [--apply --expect-sha256 HEX]`
  Dry-run by default. `--apply` requires the expected repository digest,
  rejects duplicate ids inside the input, and never rewrites a reviewed
  repository file without the digest check.
- Card v3 (`recipe-lab-schedule-v3`) keeps every v2 field and adds required
  `mode` (`EXPLORE` / `EXPLOIT` / `MEASURE`), `tree_node` and
  `allocator_receipt`, plus optional `prediction_detail`, `measurement`,
  `fallback: keep_parent` and `mde_seconds`. Validation cross-checks the
  node and the receipt: same `tree_sha256`, same mode, the class must appear
  in the receipt, and `EXPLORE` / `EXPLOIT` must match the allocator's
  `selected` class and family.
- `recipe-lab loop headroom --scope dev|retired-holdout --manifest M
  [--mde-pair BASE OTHER]`
  Offline fixed-policy comparison over a frozen development matrix: oracle
  gains/losses, paired joint-success time, per-task dispersion and the
  predeclared paired-pilot MDE.
- `recipe-lab loop screen-dev --manifest M [--max-seconds S]`
  Screen existing runs for routing candidates, quick controls and audited
  fixed-cost exclusions before reserving whole episodes.
- `recipe-lab loop compare --baseline ID --candidate ID
  [--disposition keep-baseline|advance-to-holdout] [--reason R]
  [--schedule-card CARD]`
  Record the paired strict/task-timing comparison (as in the paired slice).

- `recipe-lab audit-tool-windows --config PARENT.yaml --records REPLAYS.jsonl
  --output AUDIT.json [--recipe NAME] [--legacy-events EVENTS.jsonl]`
  Replay the exact recorded parent with `tool_turn_hold` in session
  dispatch order. Start each session at its first request. Read coverage,
  unknown reasons and mismatches before using the evidence. For older
  records supply the complete Router hold and stale-event stream.
  This audit cannot establish the effect of changing a rule.

- `recipe-lab replay-tool-policies --config PARENT.yaml --public-model MODEL
  --strong S --fast F --signal-evidence PACKET.json --prefixes DEV.jsonl
  --replay-bin BIN --output AUGMENTED.json --report REPORT.json`
  checks the recorded parent and replays each supported static tool policy
  with its own session state. Build the helper from the same router revision.
  Supply the augmented packet to `recipe_lab/loop.py` when running `decide`
  for this development parent.
  The report previews exploration on fixed prefixes. It provides no measured
  quality or time savings. Keep request bodies local and exclude frozen tasks.

- `recipe-lab compare-continuations --evidence PAIRS.json --output REPORT.json`
  compares observed development branches from the same snapshot. Use the
  [paired format](../../../../recipe-lab/REFERENCE.md#compare-matched-continuations).
  A retained check gain is local evidence. Only two fully checked natural
  deliveries have comparable completion times. Leave inconclusive pairs
  unscored. The report never updates the ledger.

- `recipe-lab signal-evidence --records REPLAYS.jsonl --output PACKET.json`
  (or `--management-url URL`) normalizes router replay records into one
  deterministic `recipe-lab-signal-evidence-v1` packet: per request the
  matched decision, the selected model, the duration, the published
  `systemone:<question>[:<label>]` values and projection scores. Records that
  did not carry those facts are counted under `coverage.excluded` with a
  reason, never read as observed values.

## Notes

- Replay tier needs no LLM backend: the router and signal model run on CPU.
- A store with prior sr-bench execution evidence refuses autostart; start it
  explicitly with `SR_BENCH_STORE=<path> vllm-sr benchmark serve`.
- The router's benchmark binding supports `X-SR-Bench-Max-Inference-Calls: 1`
  only (`pkg/extproc/benchmark_config_binding.go`).
