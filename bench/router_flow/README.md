# Router Flow Evaluation

This directory contains three evaluation paths for Router Flow.

- `flow_eval.py` is a lightweight development harness for comparing several
  model arms on the same local prompt set.
- [`real_eval/`](real_eval/README.md) runs maintained EvalScope adapters and is
  the path for benchmark scores intended for external comparison.
- [LLMRouterBench](#llmrouterbench-performance-cost) audits candidate coverage,
  prepares held-out requests and validates decisions for independent scoring.

The lightweight harness is useful for prompt, output-contract, timeout, and
trace regression checks. Its bundled prompts are proxies; they must not be
reported as official SWE-bench, TerminalBench, LiveCodeBench, GPQA, or other
benchmark results.

See [`SIGNAL_DECISION_EVAL_PLAN.md`](SIGNAL_DECISION_EVAL_PLAN.md) for the
durable signal, decision, and evaluation design rules used by benchmark-specific
recipes under `configs/`.

## Run a development comparison

Start an OpenAI-compatible endpoint that exposes the model aliases named in
the command, then run each arm against the same prompt file:

```bash
python bench/router_flow/flow_eval.py \
  --dataset bench/router_flow/frontier_proxy_prompts.jsonl \
  --base-url http://127.0.0.1:8899/v1 \
  --arm auto=vllm-sr/auto \
  --arm single=worker-model \
  --limit 5 \
  --output-dir bench/router_flow/results/local-smoke
```

Without a judge, the harness records responses and request metrics but does not
claim answer quality. To score answers, provide a separate OpenAI-compatible
judge and name the environment variable that contains its key:

```bash
export ROUTER_FLOW_JUDGE_KEY='<set outside shell history when possible>'
python bench/router_flow/flow_eval.py \
  --dataset bench/router_flow/frontier_proxy_prompts.jsonl \
  --base-url http://127.0.0.1:8899/v1 \
  --arm auto=vllm-sr/auto \
  --arm single=worker-model \
  --judge-base-url https://judge.example.com/v1 \
  --judge-api-key-env ROUTER_FLOW_JUDGE_KEY \
  --judge-model judge-model \
  --limit 5 \
  --output-dir bench/router_flow/results/local-judged
```

For a local Qwen endpoint whose default chat template hides final answer text,
pass the endpoint-specific option explicitly:

```bash
--request-extra-json '{"chat_template_kwargs":{"enable_thinking":false}}'
```

Use `--judge-request-extra-json` for the same adjustment on the judge. These
options change the evaluated request and must be recorded with the result.

Each run writes:

- `samples.jsonl`, containing per-item responses, grades when present, latency,
  token usage, and the Router's x-vsr-trace;
- `summary.json`, containing aggregate counts and metrics by arm and category.

## Render a development report

```bash
python bench/router_flow/render_report.py \
  --results bench/router_flow/results/local-judged \
  --reference-json bench/router_flow/public_reference_scores.json \
  --output-dir bench/router_flow/results/local-report
```

The renderer creates Markdown and CSV tables, SVG charts, and metadata. Values
loaded from `public_reference_scores.json` are contextual references, not
locally reproduced results. Preserve that distinction in titles, legends, and
external write-ups.

`bench/router_flow/results/` is ignored by Git. Review prompts, responses, and
headers for credentials or private data before sharing an artifact.

## LLMRouterBench Performance-Cost

Use [the official guide](https://llmrouterbench.github.io/?track=cost&guide=1)
to prepare a separate benchmark checkout at
`811df08b1b37646064eeb8cb6acfd498bf99885a` and its Python environment.
Use the [data release](https://huggingface.co/datasets/NPULH/LLMRouterBench/tree/374c617392605287a451c308a6042e758a651f41)
from the guide and verify the archive checksum before extracting it.
The benchmark's splitter imports other adaptors and their dependencies.
Keep them out of the Router environment.

### Audit coverage without inference

Start with the [coverage report and reproduction steps](LLMROUTERBENCH_COVERAGE.md).
From the Router repository root, point `LRB` at the pinned benchmark checkout
and `DATA` at the extracted `bench-release` directory. Use a fresh output path.

```bash
PYTHONPATH="$LRB${PYTHONPATH:+:$PYTHONPATH}" python -X utf8 -m bench.router_flow.llmrouterbench audit \
  --data "$DATA" --output bench/router_flow/results/lrb/audit.json
```

The audit runs without a Router, model weights or API calls. All three
commands that read the release (`audit`, `prepare` and `export`) check the
source split, number of original IDs and model set per ID before any
partitioning. The pinned track has 129 dataset/split/model combinations.
Only `tau2` lacks `gpt-5-chat`. If the loader skips a required file, check
the archive and extraction before continuing.

The audit counts all five seeds, including questions where the policy has
no eligible candidate. The JSON lists totals, a breakdown by seed and
dataset, exceptions and excluded training variants. Compare `binary_eligible`
and `coverage_aware_eligible` with `held_out`. Actual selections and fallback
rates require Preview receipts.

### Frozen binary policy

[The Preview recipe](configs/llmrouterbench_d3_lite.yaml) binds the official
binary pair by exact ID. It uses the reasoning-depth question from the
[Recipe Lab smoke example](../../tools/recipe-lab/examples/smoke/smoke-config.yaml)
with the pinned CPU deployment of `vllm-sr/d3-lite`.

| System One result | Decision | Model |
| --- | --- | --- |
| `depth >= 0.6` | `cloud_frontier_reasoning` | `gpt-5` |
| `depth < 0.6` | `local_standard` | `qwen3-235b-a22b-2507` |
| Unknown | Fail the request | None |

Both named decisions count as `selected`. Only a native `fallback` to the
configured default counts as a fallback. The loopback backend addresses
are placeholders. This recipe requires neither candidate inference nor a
token renderer. Preview reads the prompt and calls the decision model.

### Check the wiring

Run the offline tests from the repository root with pytest and PyYAML.
They use synthetic records and a loopback HTTP server. They require no
Router, model weights or benchmark checkout.

```bash
python -m pytest -q bench/router_flow/test_llmrouterbench*.py
```

For a **model-backed** run, serve the recipe on a dedicated local Router
with `vllm-sr serve --config bench/router_flow/configs/llmrouterbench_d3_lite.yaml --platform cpu`.
This step can download and load D3-Lite. Confirm the intended deployment
and record the `active_runtime_hash` from `GET /api/v1/config/hash` when
`activation_status` is `active`. Set `CONFIG_HASH` to that digest for the
entire run. The client uses `127.0.0.1:8080`. Supply `--port` for another
local management port and `--token-env VSR_MGMT_TOKEN` for bearer auth.

Start with the first five training questions from seed 42. Run the Bash
commands below with `LRB` and `DATA` set as in the coverage audit.
Preparing even a sample reads the entire track to preserve the official split.
The limit bounds Preview calls. Use fresh output paths for every run.

```bash
export PYTHONPATH="$LRB${PYTHONPATH:+:$PYTHONPATH}"
run=bench/router_flow/results/lrb
track=(--data "$DATA" --models gpt-5 qwen3-235b-a22b-2507)
python -X utf8 -m bench.router_flow.llmrouterbench prepare "${track[@]}" \
  --training-sample 5 --output "$run/training.jsonl"
python -m bench.router_flow.llmrouterbench_preview \
  --queries "$run/training.jsonl" --config-hash "$CONFIG_HASH" \
  --limit 5 --output "$run/smoke.jsonl"
```

`prepare` checks the 10 datasets and 13 models, then uses the official
70/30 per-dataset prompt split. It preserves loader order and applies the
candidate subset **after** splitting. Each key retains the source record's
`split` field, which can differ from its train/test assignment.

The Preview client posts one prompt at a time to `/api/v1/routing/preview`
with `vllm-sr/auto` and the expected runtime hash. Keys and candidate lists
stay local. Each private receipt records the policy, model, status,
selection method, runtime hash, decision and numeric `systemone:depth`.
Both Preview and export verify the 0.6 threshold for a normal pair
selection (`selection_method=single`). A fallback must name the default
Qwen model, use method `default` and have no matched decision. An invalid
response or a config change aborts the run and removes partial output.

Each receipt also includes `request_sha256`. The client computes it from
the key, exact prompt (including whitespace) and sorted effective candidate
IDs. Export recomputes it from the source data. This detects a stale plan
or swapped prompts even if the selected model is eligible for both. Keep
the fingerprint out of Preview requests and the final CSV. Older receipts
without this evidence cannot be exported. Capture fresh receipts for a
new run.

### Two source IDs with different prompts

The [official splitter](https://github.com/ynulihao/LLMRouterBench/blob/811df08b1b37646064eeb8cb6acfd498bf99885a/baselines/data_loader.py#L336-L449)
groups by dataset and exact prompt. The [guide](https://github.com/llmrouterbench/llmrouterbench.github.io/blob/f1a72674b2f212927a2e95812ef34243d8378796/index.html#L793-L824)
also checks for shared source IDs. In the pinned release, two IDs each
identify two prompts with disjoint model sets.

| Source ID | One prompt | Other prompt |
| --- | --- | --- |
| `arenahard/test/103` | `claude-sonnet-4` only | Remaining 12 models |
| `hle/test/1494` | `gpt-5` only | Remaining 12 models |

We follow the [coverage exception in a verified submission](https://github.com/ynulihao/LLMRouterBench/issues/8).
For each seed, check for exact prompt leakage first. Validate the two model
partitions against the full track before applying any candidate subset.
If a source ID occurs on both sides, exclude its training variant from the
sample and report the exclusion on stderr. Keep every held-out prompt,
including whitespace differences. Other ID overlaps, duplicate models and
unexpected prompt partitions stop the run.

When both variants are held out, keep both decisions with the original
IDs. The selected model identifies the variant within each seed, dataset,
split and index. The variant identity stays local.

### Held-out decisions

Use one frozen configuration across seeds 42, 999, 2024, 2025 and 3407.
Keep training results separate. Preparing without `--training-sample` checks
coverage before running Preview.

**Known binary coverage gap.** The [reported seed 999 split](https://github.com/ynulihao/LLMRouterBench/issues/8)
holds out both ArenaHard 103 prompts. The GPT-5/Qwen pair cannot serve the
Claude-only prompt. Expect the command below to report the missing candidate
and remove the partial plan. Record the gap. Do not borrow another prompt's
models, drop a test row or change the policy during a run.

```bash
python -X utf8 -m bench.router_flow.llmrouterbench prepare "${track[@]}" \
  --output "$run/queries.jsonl"
```

### Coverage-aware policy

The [coverage recipe](configs/llmrouterbench_d3_lite_coverage.yaml) is a
separate setting with three possible outputs. It keeps the binary recipe's
D3-Lite revision, question and threshold. Declare the Claude exception when
reporting this setting. It differs from the paper's strict binary setup.

After each official split, consider every model record for the exact prompt.
Both preparation and export apply the same rules in order.

| Available records | `metadata.lrb_candidates` | Native decision |
| --- | --- | --- |
| Both primary models, with or without others | `pair` | GPT-5 at depth ≥ 0.6, Qwen below |
| Exactly one primary model | `gpt_only` or `qwen_only` | Select that primary |
| Only `claude-sonnet-4` in the entire track for this prompt | `claude_only` | Select Claude |
| Any other set | None | Stop before inference |

In the pinned data the expected exceptions are HLE 1494 (GPT-5 only, seeds
42 and 2025) and ArenaHard 103 (Claude only, seeds 999 and 2025). The other
ArenaHard 103 prompt in seed 999 still uses the pair. These are coverage
checks, not routing inputs. The client sends only the availability tag in
addition to the baseline payload. It verifies the matched metadata signal,
native decision, eligible model and depth. A singleton needs an explicit
`selected` decision. A missing signal or timeout fails the run.

Use a fresh run directory and the active runtime hash of the coverage
recipe. Use `--coverage-aware` at all three stages. It is mutually exclusive
with `--models` because pre-filtering can create a false singleton.

```bash
run=bench/router_flow/results/lrb-coverage
track=(--data "$DATA" --coverage-aware)
python -X utf8 -m bench.router_flow.llmrouterbench prepare "${track[@]}" \
  --output "$run/queries.jsonl"
```

For a smoke check, use `--training-sample 5` during preparation, separate
filenames and `--limit 5` without exporting. Use the same recipe and flag
for the smoke check and the held-out plan.

**Exploratory run only.** The following example sends the entire plan to
one shared Preview instance after the smoke check passes. It may reuse
state across seeds. Reserve this command for local diagnostics.

```bash
python -m bench.router_flow.llmrouterbench_preview --coverage-aware \
  --queries "$run/queries.jsonl" --config-hash "$CONFIG_HASH" \
  --limit "$(wc -l < "$run/queries.jsonl")" --output "$run/selections.jsonl"
python -X utf8 -m bench.router_flow.llmrouterbench export "${track[@]}" \
  --results "$run/selections.jsonl" --config-hash "$CONFIG_HASH" \
  --output "$run/decisions.csv"
```

`export` rebuilds the expected keys from the source data, accepts out-of-order
results and reports counts by seed, dataset, model and status. Coverage mode
also reports eligibility so forced selections and native fallbacks can be
counted separately. The CSV keeps `seed,dataset,index,model,split`. A missing,
extra, duplicate, unresolved, ineligible or mismatched result fails the export.
The benchmark scores the choices independently. Include only the CSV and
reproduction instructions in a submission package. Keep prompts, raw Preview
responses and credentials private.

### Per-seed evaluation

Follow the [official isolation rules](https://github.com/llmrouterbench/llmrouterbench.github.io/blob/f1a72674b2f212927a2e95812ef34243d8378796/index.html#L851-L854)
before considering a submission. Partition the prepared JSONL by `seed`.
For each of 42, 999, 2024, 2025 and 3407, start a fresh Router and decision
model with the same frozen recipe, verify its runtime hash, seed any
method RNGs and write to a distinct receipt file. Keep caches and training
artifacts separate. Check the seed on every receipt before combining the
five JSONL files for a single export. Independently check the exported
choices against each seed's official split.

### Other selectors

Use `export --generic` only for a separate selector that explicitly writes
`policy="generic"`. Include the original key, `selected_model`,
`selection_status`, `config_hash` and the `request_sha256` computed with
`Query.request_sha256()` on the planned question. This mode validates the
join and candidate membership. It cannot certify a D3-Lite decision or be
combined with `--coverage-aware`.
