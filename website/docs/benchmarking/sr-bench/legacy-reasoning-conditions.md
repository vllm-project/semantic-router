---
title: Legacy MMLU-Pro and reasoning conditions
description: Run the legacy MMLU-Pro diagnostic in sr-bench, and compile one native selection into runs for each reasoning condition.
---

# Legacy MMLU-Pro and reasoning conditions

Two opt-in diagnostics reuse the protocols of the legacy `bench/reasoning`
suite in sr-bench. The MMLU-Pro diagnostic runs that suite's plain prompt as its
own benchmark. The condition compiler turns one native selection into a run for
each reasoning condition you request. Both are separate from the published
benchmarks.

## Legacy MMLU-Pro diagnostic

`legacy-mmlu-pro` runs the plain prompt and answer extraction from the
[bench reasoning suite](https://github.com/vllm-project/semantic-router/blob/a00f4b219357fbc77410748f3e4dbdc0a8e59e28/bench/reasoning/router_reason_bench_multi_dataset.py)
through sr-bench's normal request ledger and limits. It is a separate diagnostic,
not the published `mmlu-pro` adapter. Its report has `sr_bench_score: null`;
the published benchmarks and weights are unchanged.

Install `vllm-sr[bench]` on this host, then prepare the pinned MMLU-Pro source:

```bash
vllm-sr benchmark --store ./data/sr-bench dataset prepare --local \
  --benchmark legacy-mmlu-pro --profile smoke > legacy-mmlu-dataset.json
```

Extension preparation currently requires `--local`. It does not use the
shared-worker automatic download flow. The prepared dataset can be run by the
local benchmark service like any other frozen dataset.

For a backend already serving `served-model-name` at
`http://127.0.0.1:8000/v1`, write the run manifest from the prepared dataset:

```python
import json
from pathlib import Path

dataset = json.loads(Path("legacy-mmlu-dataset.json").read_text())
manifest = {
    "version": "sr-bench-1.0",
    "name": "Legacy MMLU plain comparison",
    "mode": "live",
    "profile": dataset["profile"],
    "seed": dataset["seed"],
    "dataset": dataset,
    "targets": [{
        "id": "direct",
        "kind": "single",
        "base_url": "http://127.0.0.1:8000/v1",
        "model": "served-model-name",
    }],
    "cost_policy": "capability_only",
    "limits": {"concurrency": 1, "max_output_tokens": 4096},
    "sampling": {"temperature": 0, "max_tokens": 4096},
}
Path("legacy-mmlu-run.json").write_text(json.dumps(manifest, indent=2))
```

Set the actual endpoint and model identity before running. This example permits
unknown prices and cannot establish cost savings.

```bash
vllm-sr benchmark --store ./data/sr-bench plan \
  --manifest legacy-mmlu-run.json --output legacy-mmlu-frozen.json
vllm-sr benchmark --store ./data/sr-bench run \
  --manifest legacy-mmlu-frozen.json
vllm-sr benchmark --store ./data/sr-bench report RUN_ID \
  --output legacy-mmlu-report.json
```

Preparation uses sr-bench's existing MMLU profile sizes and deterministic
selection, not bench's per-category sampler. To compare runners, freeze the
same source question IDs, option order and reference answers. Use `--source-path`
and `--revision` for a saved native MMLU record file; `--limit` labels a smaller
comparison as a custom subset.

The diagnostic preserves the legacy extractor's precedence, including guesses
from prose that the published grader rejects, and sends a record whose choices
are exactly Yes and No to the legacy Yes/No extractor, as the native runner does.
It still grades only the visible
final channel. Reasoning-only responses do not become answers, and truncated
responses remain output failures. The legacy non-streaming/reasoning-content
fallback, explicit-CoT and reasoning-mode comparisons are outside this
diagnostic's parity claim. The old package, aliases and runners remain available.

## Compile reasoning conditions

The local condition compiler uses one native selection for every requested
condition, including MMLU-Pro. It uses the same pinned `legacy-reasoning`
environment and local source-bundle format described in the Legacy plain
reasoning diagnostics section of
[Prepare reusable tasks and targets](./tasks-and-targets). It does not download
datasets or call a model during export.

Create a run template with a target profile for each condition:

```json
{
  "version": "sr-bench-1.0",
  "profile": "smoke",
  "cost_policy": "capability_only",
  "targets": [
    {
      "id": "standard",
      "kind": "single",
      "model": "Qwen/Qwen3-0.6B",
      "base_url": "http://127.0.0.1:8000/v1"
    },
    {
      "id": "reasoning",
      "kind": "single",
      "model": "Qwen/Qwen3-0.6B",
      "base_url": "http://127.0.0.1:8000/v1"
    },
    {
      "id": "explicit",
      "kind": "single",
      "model": "Qwen/Qwen3-0.6B",
      "base_url": "http://127.0.0.1:8000/v1"
    }
  ],
  "legacy_reasoning_conditions": {
    "version": 1,
    "conditions": [
      {"target_id": "standard", "mode": "standard"},
      {"target_id": "reasoning", "mode": "reasoning"},
      {"target_id": "explicit", "mode": "XC"}
    ]
  }
}
```

Use `api_key_env` when a target needs credentials. Every target must have one
condition; aliases cannot duplicate a mode on the same endpoint/model, whatever
the target's `kind` or `config_hash`. A trailing slash, the case of the scheme
or host, and an explicit default port (`:80` for `http`, `:443` for `https`) in
`base_url` don't make another endpoint, because requests reach the same one.
Keep non-reasoning
request settings equal within that group; a default stated on one target, such
as `temperature: 0`, matches the same default omitted from another.
Those targets must also share `session_mode`, `max_inference_calls`,
`expected_response_model` and `native_limits`, with an omitted `session_mode`
meaning `stateless`; otherwise the export fails rather than comparing a
stateless condition with a session-aware one.

A service that registers its own targets runs the registered target in place of
each submitted one. That target may add settings the export never carried, such
as `api_key_env`, `prices` or `session_mode`, but must agree with every field the
export declared. Each planned condition then takes the registered target, so the
shared settings above are checked on the targets that run and the report follows
their `session_mode`. A skipped condition never runs and stays as exported.

```bash
python -m cli.sr_bench.legacy_reasoning_modes \
  --dataset mmlu-pro --source-bundle sources.json \
  --manifest condition-template.json --output condition-run.json \
  --seed 42 --samples-per-category 1
vllm-sr benchmark plan --manifest condition-run.json
vllm-sr benchmark run --manifest condition-run.json
```

The compiler accepts the 18 native names. `gpqa` is an alias for `gpqa-main`.
`mmlu` is the original MMLU (`cais/mmlu`) and `mmlu-pro` is MMLU-Pro
(`TIGER-Lab/MMLU-Pro`): they are separate datasets, so each needs its own source
in the bundle and produces its own cases and plan. The compiler uses native
category filtering and sampling once, rather than independently preparing each
condition. MMLU-Pro's existing dataset preparation command retains its separate
stratified sampler. Use `smoke` or `quick`; these selections do not establish a
holdout. Exported files are private and refuse overwrite.

| Condition | Prompt | Frozen reasoning control |
| --- | --- | --- |
| `NR` or `standard` | Existing plain case | Native helper's false setting |
| `NR_REASONING` or `reasoning` | Identical plain case | Native helper's true setting |
| `AR` | Existing plain case | Explicit supported control in the target's `request_params` |
| `Router_NR` | Existing plain case | No client override; requires a `mom` target |
| `XC` | Native explicit-CoT formatter | No reasoning override |

The native helper selects Qwen3's `enable_thinking`, DeepSeek's `thinking`, or
GPT-OSS's nested `reasoning_effort` from the requested model name. GPT-OSS's
false/true pair is low/high effort, not proof that reasoning is disabled/enabled.
Unknown native toggles and the legacy OpenAI `reasoning: bool` shape fail
explicitly. An AR profile may use a supported top-level `reasoning_effort` or
native `chat_template_kwargs` control. Controls belong in target profiles, not
shared `sampling`; conflicting or incorrectly typed controls are rejected.
Other options in a shared `sampling.chat_template_kwargs`, such as a fixed date,
are merged under the nested control of an NR, NR_REASONING or AR target rather
than replaced by it.
No adapter overrides frozen generation parameters during execution.

XC runs only when at least one of the first ten selected questions has nonblank
CoT content. Otherwise the frozen contract retains the skipped condition and
reason, without scheduling calls for it. Original MMLU has no explanations, so
XC is always skipped for `mmlu`. A skipped or unrequested XC condition
also leaves its explicit-CoT cases out of the export, so they do not count
toward the 64 MiB output bound; an export over the bound fails rather than
truncating. The compiled plan must also fit the service's 8 MiB request body, as
`vllm-sr benchmark run` sends it, so an export the service would reject fails
when it is written rather than when the run is submitted. The exporter measures
that body without an idempotency key; an export within a few bytes of the limit
can still be refused at submission, before the CLI contacts the service, when a
long `--idempotency-key` pushes it over. An XC-only request with no eligible
questions fails rather than creating an empty run. Once
eligible, XC covers the whole selection, including questions without CoT. Some
native formatters include the supplied explanation; others request steps
without including it. Plain requests never receive the reference explanation.

The native multi-mode runner's XC path sends no toggle even though its nearby
comment suggests false. This compiler preserves the actual request. Its explicit
condition list is a new opt-in contract; it does not repair the native runner's
unused `exec_modes` or CLI `ar_extra_body` options.

Plain adapters retain `bench-reasoning-plain-v1` and
`bench-mmlu-pro-plain-v1`. Explicit-CoT uses separate
`legacy-<configuration>-explicit-cot` adapters with
`bench-reasoning-explicit-cot-v1`. The frozen selection records source content
digests, native order, per-case hashes, eligibility and target bindings.
Later occurrences of a repeated native ID use the same occurrence number across
plain and explicit-CoT cases, including MMLU-Pro. The first plain MMLU-Pro ID
keeps its `legacy-mmlu-pro/<id>` form; a repeat gets a separate case ID without
changing the source question ID. Frozen member validation checks that order;
repeats remain separate planned rows and keep their own results.
A plain MMLU-Pro case keeps its native question's identity in private case
metadata, which is never sent to the endpoint: the fields its prompt is built
from, whether the question has CoT content, and a hash of the source
explanation. The case never reads that text, so it does not carry it.
Validation checks the identity against the frozen selection and rebuilds the
case from it, so an edited prompt or reference answer fails before dispatch.
`execution_cells` prevents a target from receiving another condition's prompt.
The condition report, described under Reasoning-condition measurements in
[Read the results](./results), reads the same saved request and result
evidence.
