# Looper fixed-budget experiments and paired reports

This package implements the offline foundation of [issue #2858](https://github.com/vllm-project/semantic-router/issues/2858).
It validates inputs, freezes a reproducible matrix and compares recorded results
offline. It does not call providers, download datasets, execute algorithms,
replay panels or grade answers. Its fixtures are synthetic contract examples,
never benchmark evidence.

## Run from the repository root

Only Python 3.8+ and the standard library are required:

```bash
python -m bench.looper_tts validate --config bench/looper_tts/testdata/synthetic.json
python -m bench.looper_tts plan --config bench/looper_tts/testdata/synthetic.json --code-revision <evaluated-revision> --output /tmp/looper-tts-plan
python -m unittest discover -s bench/looper_tts -t . -v
```

Replace `<evaluated-revision>` with the exact evaluated code revision; the
planner records this supplied value without claiming to verify a clean checkout.
The output directory receives `manifest.json`; an existing manifest is never
overwritten. No credentials or provider endpoints belong in these artifacts.
After installing the `bench` package, use `looper-tts` or
`python -m looper_tts` with the same arguments.

## Version 1 input contract

`testdata/synthetic.json` is the complete minimal example. Objects use exact
field sets: missing or unknown fields, duplicate JSON keys, unknown versions,
nonfinite numbers, and booleans used as numbers are rejected. Public validation
functions raise `ContractError`; CLI validation errors exit with status 2.

| Object | Contract |
| --- | --- |
| Experiment | `schema_version`, unique local `id`, dataset, models, arms, budgets, scorer, nonempty unique integer seeds |
| Dataset | ID and revision, `synthetic` or `benchmark` evidence kind, evaluation items, disjoint calibration IDs |
| Item | Unique ID, exact rendered prompt, lowercase SHA-256 of its UTF-8 bytes |
| Model | Local ID, provider/model/revision, temperature and top-p, dated USD input/output prices per million tokens |
| Arm | Unique ID, algorithm, ordered model IDs, algorithm-specific parameters |
| Budget | Unique ID, positive call and total-token ceilings, `stop_and_record` exhaustion policy |
| Scorer | ID, revision, SHA-256 of the external scoring protocol |

The matrix requires Direct, Confidence, ReMoM and Fusion, plus at least two
distinct budget ceilings. Every arm crosses every budget and seed. Direct has
one model; Confidence records threshold and calibration revision; ReMoM records
positive round breadths; Fusion names panel, judge and synthesis models. Fusion
stage references must exactly cover its declared model IDs. Model IDs cannot
reference undeclared models. Repeated sampling and voting will extend the arm
contract alongside their future executors.

Prompts are embedded so a saved manifest contains the exact evaluated inputs.
Dataset and model revisions and scorer protocol digests are declared provenance;
this offline tool does not resolve or authenticate external versions. Calibration
overlap is checked by supplied IDs within this dataset, not semantic similarity.
No secret or restricted dataset material should be placed in committed examples.

Ceilings describe planned constraints, not proof of runtime enforcement or equal
actual spend. The executor phase must reserve concurrent budgets and charge all
generation, verification, judge, synthesis and retry calls. Configuration
validation deliberately does not assert that any real algorithm fits a budget.

## Frozen identity

`manifest.json` contains the complete config, config digest, evaluated revision,
planner source digest, experiment ID, reproduction command argument vector and
expanded matrix. Each cell identifies an arm, budget and seed and lists its
evaluation items. Status is always `planned`.

Hashes use SHA-256 of UTF-8 canonical JSON (sorted object keys, compact separators,
Unicode preserved, no NaN). Prompt hashes use raw UTF-8 bytes instead. Object key
order does not matter; array order and numeric representation do matter.
Experiment identity includes the config, supplied code revision and hashes of
the package's top-level Python source, including its contract tests. Commands
and output paths are recorded but excluded from experiment identity. There is
no timestamp, so identical inputs and source generate identical plans.

Evidence validation first revalidates the saved config, config digest, experiment
identity and complete matrix, including cell IDs and item lists. The saved planner
digest participates in identity; it is not replaced by the current checkout's
digest. These checks establish internal consistency, not authenticity: a trusted
external experiment ID is still needed to detect replacement of an entire plan
and its evidence with a newly hashed experiment.

## Evidence contract

`validate_records(bundle, plan)` validates a complete normalized JSON bundle:

- `schema_version`, `experiment_id`, `evidence_kind`, `calls`, `results`;
- calls have unique IDs, experiment/cell/item coordinates, stage, model ID,
  one-based attempt number, status, usage, latency, raw-output reference, error
  and cache identity;
- results have unique IDs and coordinates, terminal status, final answer,
  normalized score, scorer ID, call references, candidate scores, optional panel
  digest, budget status and error.

Allowed stages and models are bound to the declared algorithm:

| Algorithm | Stage and model roles |
| --- | --- |
| Direct | `generate` using its single model |
| Confidence | `generate` or `verify` using its declared model pool |
| ReMoM | `generate` or `synthesize` using its declared model pool |
| Fusion | `generate` using panel models, `judge` using the judge model, `synthesize` using the synthesis model |

`select` has no declared model role in this version and is rejected. Call statuses
are `success`, `error`, `cached`. Result statuses are `success`, `error`,
`budget_exhausted`. A successful result may remain ungraded (`score: null`).
Scores are normalized to [0, 1]; benchmark-native outputs remain in raw artifacts.
Failed results retain null scores. Reports retain the full planned cohort and
apply the quality policy below without changing the records.

There must be exactly one terminal result per planned cell/item and every call
must belong to exactly one matching result. Missing, orphaned or cross-cell calls
are rejected. A failed request can have no output, and a budget-exhausted result
can have no calls. Retries are separate call records with their attempt number.

Unknown usage, prices, latency and ungraded scores use JSON `null`, never zero.
Provider total tokens are preserved, not silently recomputed from input/output.
When all three usage fields are known, the total must be at least the sum of
prompt and completion tokens; additional provider token classes remain valid.
Cached calls retain original candidate usage and a cache artifact SHA-256 but
have null live latency. Cache identity is distinct from the optional whole-panel
digest. Runtime writers must save raw artifacts; this structural validator does
not dereference or verify their existence. The fixture uses `fixture://` references.

## Offline paired report

Choose a reference arm ID before looking at outcomes. Supply the original plan
and its complete records bundle together. For a self-contained contract check
from the repository root, generate both inputs with the synthetic fixture.

```bash
out=$(mktemp -d)
python -m bench.looper_tts plan --config bench/looper_tts/testdata/synthetic.json \
  --code-revision fixture --output "$out"
python - "$out" <<'PY'
import sys
from pathlib import Path
from bench.looper_tts.fixture import fixture_records
from bench.looper_tts.validation import load_json, write_json

root = Path(sys.argv[1])
plan = load_json(root / "manifest.json")
write_json(root / "records.json", fixture_records(plan), exclusive=True)
PY
python -m bench.looper_tts report --manifest "$out/manifest.json" \
  --records "$out/records.json" --baseline direct --output "$out" \
  --seed 0 --resamples 5000
```

The command writes `report.json` exclusively. Its Python equivalent is
`report.build_report(plan, bundle, baseline, seed=0, resamples=5000)`.
Both call `validate_records` first. Missing terminal rows, duplicate coordinates,
incorrect call references and mismatched experiments invalidate the report.
Missing measurements within valid rows are allowed. The example has one item
and no prices, so its intervals and priced call estimates are unavailable.

### Reading a comparison

Each entry in `budgets` contains the frozen limits, `planned_per_arm`, arm
summaries and `comparisons` keyed by the other arm ID. Each comparison joins
on **item ID and seed** within that budget. Two configurations of the same
algorithm remain distinct. A matched ceiling says nothing about enforcement
or equal actual expenditure.

The declared model pool includes all roles, identified by provider, model and
revision. Each comparison identifies `same_model`, `same_mixed_pool` or
`different_pools`. Keep those results separate. A change of pool confounds
algorithm effects. Even with matching identities, check the recorded sampling
settings and role assignments before interpreting a difference.

- Arm summaries count graded and ungraded successes, errors, budget exhaustion,
  cached calls and failed attempts. Each metric has a known count and a mean
  over those observations. Call durations also have p50, p95 and maximum.
- Paired metrics partition the planned rows into `pairs`, `baseline_only`,
  `arm_only` and `neither`. Each metric uses its own jointly observed rows for
  both means and `mean_delta` (arm minus baseline). Positive deltas mean higher
  quality or more resource use. With no pairs the means and interval are null.
- Quality uses the recorded normalized score. Errors and budget exhaustion
  yield zero utility even when the other side succeeds. An ungraded success
  stays unknown. For example, a missing score against a baseline of 0.6
  contributes a possible difference of −0.6 to 0.4. Averaging the lower and
  upper endpoints over **all** planned rows gives `planned_delta_bounds`,
  a sensitivity range for missing grades separate from sampling uncertainty.

### Resource measurements

`full_*` counts all referenced calls including original cached generation.
`live_*` excludes cached calls and measures new work on this run. Both include
failed attempts and retries. Each included record counts once regardless of
cache or panel digest. With no included calls, call count, tokens and estimated
spend are zero. A missing measurement makes that result's corresponding sum
unknown, preserving other fields independently.

| Field suffix | Per-result measurement |
| --- | --- |
| `calls` | Number of calls across all stages |
| `prompt_tokens`, `completion_tokens`, `total_tokens` | Separate sums of the provider fields, with no inferred totals |
| `estimated_usd` | Sum of prompt and completion tokens times their respective per-model USD rates divided by one million. Requires both counts and prices for every included call. Extra provider token classes are unpriced. |
| `call_ms` | Sum of reported durations. Unknown for no calls or any missing duration, including cached calls in the full view. Parallel calls can overlap. v1 carries neither end-to-end nor first-token latency. |

`incremental` divides mean quality change by mean additional **full** resource
use per thousand completion tokens, estimated dollar or cumulative call-second.
Each descriptive ratio uses only pairs with both quantities observed on both
sides. Scores, prices and durations use decimal arithmetic through paired
aggregation so equal spend cancels before division. Nonpositive or unknown
additional use yields null.

### Uncertainty and reproducibility

`delta_ci95` is a pointwise percentile bootstrap interval for a paired mean
difference, conditional on observed pairs and the frozen seeds. Each pair
has equal weight. Draw as many item IDs with replacement as there are distinct
contributing items, keeping all matched seeds together for each draw. Divide
the sum of drawn differences by the drawn pair count. Fewer than two items
give a null interval even with many seeds. The interval can collapse for
constant differences. Inference assumes independently sampled items and can
be unreliable for small samples, selective missingness or multiple comparisons.

Each metric starts a local Python `Random` with the same nonnegative seed
(default 0) and uses `choices` in sorted item order. Use at least 1,000 draws
(default 5,000). Percentiles interpolate linearly at `(n - 1) * p`, with
`p = 0.025` and `0.975` for the interval.

Archive the input files, report command, Python version and reporting revision
together. The `looper-tts.report.v1` artifact records the evaluated revision,
experiment, configuration and planner identities, dataset, evidence kind,
scorer, models, arms, seeds and analysis settings. `records_sha256` hashes the
canonical bundle after sorting the two top-level record lists by ID. The report
omits prompts, answers, error messages and raw artifact locations.

## Deterministic fixture

`fixture_records(plan)` accepts only a synthetic plan and creates examples for
all cells: success, provider error, exhausted budget, unknown usage, zero output
tokens and cached candidates. These are hand-authored states, not a simulated
implementation of each algorithm. Unit tests round-trip and validate the bundle,
check bad references and states, and exercise all three commands without network
access. Run `make test-looper-tts` for the contract and report suites.
