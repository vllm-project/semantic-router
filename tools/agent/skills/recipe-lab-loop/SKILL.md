---
name: recipe-lab-loop
description: Use when improving routing accuracy through the recipe-lab evidence loop - reading misroute attribution, proposing recipe candidates, evaluating through the replay/live tiers, and recording keep/revert decisions in the ledger.
---

# Recipe-lab improvement loop

Drive the closed loop with `tools/recipe-lab/recipe_lab/cli.py` (installed as
`recipe-lab`): attribution -> proposal -> replay-tier search -> live verdict
-> ledger. sr-bench owns evaluation; this loop only orchestrates it. Read
`references/command-reference.md` for the command surface,
`references/evidence-interpretation.md` for reading outcomes, and
`references/red-lines.md` before proposing anything.

## Ground rules

- Never touch a stack you did not start; run `vllm-sr status` first.
- Credentials stay in environment variables, never in YAML, args, or logs.
- frozen-test is quarantined: proposals and agents see calib/dev only.
- A `RANKED` verdict is a ranking, not a conclusion. A `PASS` is a
  recommendation, not a promotion - promotion is human + Standard holdout.
- Change one variable per candidate; re-run the current step after it.
- INCONCLUSIVE and no-evidence are evidence problems: gather more evidence,
  never record a guess.

## Steps

1. Validate the experiment contract: `recipe-lab plan --spec spec.yaml`.
   Success: normalized spec JSON. Failure: fix the spec per the contract error.
2. Read the evidence: `recipe-lab next --spec spec.yaml --ledger ledger.jsonl
   --output context.md` (add `--diagnosis diag/diagnosis.json` when a
   diagnosis artifact exists). Read the untrusted-material header, then the
   contract summary, best replay candidate, last live verdict, attribution
   summary and the citable insight-ref list it exports (G3).
3. Propose one candidate: edit one recipe variable in a config revision and
   cite the motivating evidence with `--insight-refs` in steps 5 and 6, using
   the exact refs from `next`'s citable list (`rec-<id>`, `bench:<run_id>`,
   `attr:<path>@sha256:<hex>`, `diag:<path>@sha256:<hex>#<anchor>`).
   When you authored the candidate config yourself (not a proposer output),
   evaluate it with `--proposer agent:<id>` in step 5; the id is lowercase
   `[a-z0-9._-]` (e.g. `agent:claude-loop`) and is recorded verbatim in the
   ledger provenance.
   For threshold-shaped fixes, ground the proposal in traffic first:
   `recipe-lab diagnose --records <collect-replays --unlabeled output>
   --config <recipe.yaml> --output-dir diag/` (no ground truth needed),
   then `recipe-lab propose-calibrated --diagnosis diag/diagnosis.json
   --base-config <recipe.yaml> --signal <signal> --quantiles ...`.
4. Validate the candidate: `vllm-sr config validate` on the revision.
   Failure: fix the config; never evaluate an invalid candidate.
5. Evaluate in the replay tier: `recipe-lab run --spec spec.yaml --split dev
   --cases <split.jsonl> --bank bank.jsonl --candidates <config>
   --proposer agent:<id> --insight-refs <refs> --ledger ledger.jsonl
   --output-dir out/ --router-bin ... --mock-backend ...` against the answer
   bank. Records land in the ledger.
6. For the final gate: run sr-bench preview/live for baseline and candidate,
   then `recipe-lab live-verdict --spec spec.yaml --baseline-run-id ...
   --candidate-run-id ... --guard-measurements measurements.jsonl
   --candidate cand-001.json --ledger ledger.jsonl` (add `--split frozen_test
   --final` only for the promotion verdict).
7. Read the outcome with `recipe-lab report --ledger ledger.jsonl --output
   report.md`; stop when the objective is met, the budget is exhausted, or
   evidence is repeatedly incomplete.

## Agentic traffic

Multi-turn sessions and tool calls follow the same loop with agentic
evidence units. Read session evidence with `recipe-lab attribute-session
--records <records.jsonl> --output-dir out/session` (lane_flap /
tool_loop_interrupted / selection_failed over conversation × turn), rebuild
replay cases with `recipe-lab cases from-replays --records <records.jsonl>
--output <cases.jsonl>` (session granularity by default), and rank
routing-only candidates with `recipe-lab run --tier route-replay --spec
<spec.yaml> --cases <cases.jsonl> --candidates <configs> --ledger
<ledger.jsonl> --output-dir <out> --router-bin <router-bin> --mock-backend
<mock-backend>` (RANKED or gate-violated records - the recorded history
cannot change quality, so these records never claim a metric). For cold
start without a recipe, `profile-agentic` + `bootstrap-agentic` generate one
from the agent recipe template; `run-agentic` + `judge-agentic` drive a real
coding agent and bind the official harness grade to the run.
Read `references/command-reference.md`'s agentic sections and
`references/red-lines.md` before proposing session-policy candidates
(`propose-session-policy` - one variable per candidate, causes that must not
become knobs come back as handoffs).

## Cold start

No recipe exists yet? Two paths start one. Without any dataset, `recipe-lab
draft` binds a routing recipe's model groups to declared provider cards
(static validation only - gateway behavior and task quality stay unmeasured).
With one labeled MCQ dataset, the measured chain generates candidates: the
template path observes a routing recipe's lanes (`observe-lanes`), profiles
them (`profile --lanes`) and composes capability-aware group bindings with the
recipes' composer (`bindings`); the legacy 14-domain path stays behind
`bootstrap --legacy-domain-template` with the Y2 label-agreement gate. Rank
with `run --proposer bindings` (or `bootstrap`), verify with the model_eval
driver (`verify --tasks/--labels/--lanes` - the candidate's management
endpoint must confirm the exact graded config, Y4) and package with `bundle`
(only a live PASS `--final` record, every hash re-bound). Both paths and the
answer-bank import (`bank import`) are chained by
`tools/recipe-lab/examples/cold-start/cold-start.sh`. Read
`references/command-reference.md`'s cold-start section before driving it.

## Development loop

A deployed recipe plus independently graded development runs drive the
planning workflow through `recipe-lab loop --workspace W next`: import arms
(`record`, fingerprints and split allocation enforced), read the evidence
(`next` - with casebook references for the symptoms it reports), inventory
supported edits (`plan-space`), rank probes on verified request prefixes
(`plan-dev`, including the depth-evidence bridge and `--probe-receipt`
gateway readback), materialize one scoped edit (`propose --space`), measure
a window edit on recorded prefixes (`signature`), then run and read back the
paired whole-task study (`schedule` / `decision-summary`). Assigned dev
measurements stay invisible until a completed `--schedule-card` releases
them; invalid attempts consume budget slots; a guard regression drops the
candidate. Offline sizing comes from `headroom` (frozen objective matrix)
and `screen-dev`. Read `references/command-reference.md`'s development-loop
section and the red-lines before proposing anything; the live acceptance
walkthroughs live in `tools/recipe-lab/SCENARIOS.md`.

The Lab consumes evidence; it does not launch the benchmark. `record` accepts
the DSH receipt layout (`RUN/dsh/...`); a runner that cannot emit that layout
exports the audited matrix for `headroom` / `screen-dev`. There is no universal
trace converter, so keep the adapter responsible for the grades and
fingerprints. Any canonical v0.5 recipe can be the parent, not only Speed:
freeze its bytes, pass the same file to `record --config` and
`plan-space --config`, and keep the deployment identical outside the target
recipe. See `tools/recipe-lab/REFERENCE.md` for the format table and the
custom-parent requirements.

## Search and skill evaluation

To evaluate the optimizer itself, the same loop adds four commands:
`search-preflight` checks the common search space, split allocations and
budgets; `search-enroll` reserves each declared method's trial slots
(`existing_skill`, `random`, `guided`, and `tree_guided` in a v2 protocol);
`search-freeze` fixes each selected configuration and the controls before any
holdout grade is revealed; `improver-eval` reads the final paired grades
against the baseline recipe and the direct strong model. A v2 protocol
(`recipe-lab-search-preflight-v2`) declares `methods`, an optional frozen
`tree`, and one or more `action_spaces`, each with an inline qualification
record; a space without a passing qualification is excluded and blocks
enrollment. Tree-guided studies use a `recipe-lab-schedule-v3` card whose
`mode` / `tree_node` / `allocator_receipt` must agree with each other (same
`tree_sha256`, class present in the receipt, `EXPLORE` / `EXPLOIT` equal to
the allocator's selection). Completed decisions land in the workspace
casebook, which `casebook-export` / `casebook-merge` review and merge with
explicit digest checks. For a change to this skill, `skill-replay`
binds both versions' decisions to the same recorded development prefix and
reports lost advancing candidates and the counterfactual episodes saved.
See [Search and evaluation](../../../recipe-lab/SEARCH.md) and the
[matched-budget checks](../../../recipe-lab/REFERENCE.md#check-whether-a-matched-budget-search-comparison-can-start).

Run `make check` after changing recipe-lab code; skill changes follow the
`tools/agent` structure checks and public-skill sync tests.
