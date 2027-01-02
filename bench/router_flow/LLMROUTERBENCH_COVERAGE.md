# Candidate coverage on LLMRouterBench Performance–Cost

[Research issue #10401](https://github.com/vllm-project/semantic-router/issues/10401)
asks whether a frozen Router policy can select an eligible model for every
held-out question. The GPT-5/Qwen pair can cover **at most 18,688 of 18,690
items (99.9893%)**. Two items have a record only for Claude Sonnet 4. Changing
the routing threshold cannot fill those gaps.

A separate [coverage-aware recipe](configs/llmrouterbench_d3_lite_coverage.yaml)
has an eligible candidate for every item. Actual test-set routing coverage,
model mix, fallback rates and benchmark scores remain unmeasured. We recommend
deferring submission until every decision has been verified.

## What the audit measured

An item is one seed, dataset, source split, original index and exact prompt.
A model is eligible if the release contains its record for that prompt.
This counts the same question again each time a seed holds it out. The
source split in the release is independent of the 70/30 assignment.

| Seed | Held out | Both | GPT-5 only | Qwen only | Neither | Training variants excluded |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 3,738 | 3,737 | 1 | 0 | 0 | 2 |
| 999 | 3,738 | 3,737 | 0 | 0 | 1 | 0 |
| 2024 | 3,738 | 3,738 | 0 | 0 | 0 | 1 |
| 2025 | 3,738 | 3,736 | 1 | 0 | 1 | 2 |
| 3407 | 3,738 | 3,738 | 0 | 0 | 0 | 0 |
| **Total** | **18,690** | **18,686** | **2** | **0** | **2** | **5** |

The middle four columns describe availability within the primary pair.
Only two of the ten datasets have exceptions.

- **HLE** has 3,240 held-out items. One version of `hle/test/1494` has
  only `gpt-5` in seeds 42 and 2025. Selecting Qwen would be invalid.
- **ArenaHard** has 1,130 held-out items. One version of
  `arenahard/test/103` has only `claude-sonnet-4` in seeds 999 and 2025.
  Seed 999 also holds out a different prompt at that ID with the other
  12 models. Grouping solely by seed and source ID gives 18,689 keys and
  hides a required decision.

Each of these two IDs has one prompt with a single model and one with the
other 12. The [adapter](llmrouterbench.py) verifies the two disjoint model
sets before applying any subset. When the same ID spans both partitions,
it excludes the training variant and preserves the held-out variant.
When both are held out, the chosen model disambiguates them in the export.
The [JiuwenRouter submission](https://github.com/ynulihao/LLMRouterBench/issues/8)
documents this exception. The maintainers [verified that submission](https://github.com/ynulihao/LLMRouterBench/issues/8#issuecomment-7907857934).

## Reproduce the audit without a model

Use the [pinned release](https://huggingface.co/datasets/NPULH/LLMRouterBench/tree/374c617392605287a451c308a6042e758a651f41)
and [track configuration](https://github.com/ynulihao/LLMRouterBench/blob/811df08b1b37646064eeb8cb6acfd498bf99885a/config/baseline_config_performance_cost.yaml).
The reference check used Python 3.12.10, PyYAML 6.0.3 and Loguru 0.7.3.
It needs no Router, model weights, candidate API or scoring service.

Run the following in Bash from the Semantic Router repository root.
Set `LRB` to a local [LLMRouterBench checkout](https://github.com/ynulihao/LLMRouterBench)
containing the revision below and `ARCHIVE` to the downloaded
`bench-release.tar.gz`. Use a fresh directory. The four upstream files
are enough to run the official loader and splitter in isolation.

```bash
set -euo pipefail
run="$(mktemp -d)"
rev=811df08b1b37646064eeb8cb6acfd498bf99885a
sha=b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1
printf '%s  %s\n' "$sha" "$ARCHIVE" | sha256sum -c -
tar -xzf "$ARCHIVE" -C "$run"
mkdir "$run/upstream"
git -C "$LRB" archive "$rev" baselines/data_loader.py baselines/schema.py \
  baselines/adaptors/common.py config/baseline_config_performance_cost.yaml \
  | tar -x -C "$run/upstream"

PYTHONPATH="$run/upstream" python -X utf8 -m bench.router_flow.llmrouterbench audit \
  --data "$run/bench-release" --output "$run/audit.json"
expected=d283b8fd8b7620c72d119b4a0bd3ad45de5b77b390a243b84359477528d152e8
printf '%s  %s\n' "$expected" "$run/audit.json" | sha256sum -c -
```

The [official split](https://github.com/ynulihao/LLMRouterBench/blob/811df08b1b37646064eeb8cb6acfd498bf99885a/baselines/data_loader.py#L336-L449)
uses loader order, all 13 models, a training ratio of 0.7 and an empty
out-of-distribution list. The audit compares the input records with each
train/test partition, checks prompt isolation, then matches every adapted
candidate to a held-out record exactly once. It uses only source IDs,
prompts and model IDs for that check. It emits no prompts or answers.
The adapter also checks the pinned inventory before splitting. It expects
12,446 original IDs across the ten dataset/split pairs, with all 13 models
at each ID except the 278 `tau2` IDs, which lack `gpt-5-chat`. This check
looks across both variants of each collision. Eligibility is then evaluated
separately for each exact prompt.

The 2026-12-30 check read 161,520 source records. It matched 242,499
held-out model records across the five seeds. To limit temporary storage,
we staged only JSON files whose headers passed the track filters or
required inspection by the official loader. All 50 seed/dataset cells,
four exceptions and five training exclusions matched an earlier independent
count from the official splits. The JSON fields `by_seed_dataset`,
`exceptions` and `excluded_training_variants` expose those checks.

For a minimal example with synthetic data, run the following with pytest
from the repository root. It exercises the collision, the strict policy's
first failure and the audit's ability to count subsequent gaps.

```bash
python -m pytest -q bench/router_flow/test_llmrouterbench.py \
  -k 'test_variant_candidates_come_only_from_held_out_prompt or test_audit_counts_both_variants'
```

## What earlier Router Preview checks established

The [binary recipe](configs/llmrouterbench_d3_lite.yaml) uses the
[Recipe Lab depth question and threshold](https://github.com/vllm-project/semantic-router/blob/74479388cf90d7c25a58f5fd6a46647ee58d9033/tools/recipe-lab/examples/smoke/smoke-config.yaml#L68-L104).
At depth ≥ 0.6 it selects `gpt-5`. Below 0.6 it selects
`qwen3-235b-a22b-2507`. For this evaluation we changed `on_unknown`
from `no_match` to `fail_request` so a missing depth signal cannot look
like an ordinary Qwen selection. Only a native default selection with
`selection_status=fallback` counts as a fallback.

The coverage-aware recipe uses the same question for a pair. It selects
the sole available primary when only one is present. It allows Claude
only when Claude is the **only record across the full track** for that
prompt. The client derives `metadata.lrb_candidates` from available model
IDs. Source IDs, seed, answers and scores stay out of the request.

| Earlier check | Observation | Limit |
| --- | --- | --- |
| Binary training pilot | 28 Qwen and 1 GPT-5 selection, 0 fallbacks | 29 of 30 receipts. One SWE-bench input tripped the host memory guard. |
| Paired policy check | All 7 pairs matched on depth, decision, model and status | Six training controls and the non-singleton ArenaHard 103 variant from seed 999. Only one control crossed 0.6. |
| Four held-out exceptions | 2 explicit GPT-5 and 2 explicit Claude selections | Two distinct prompts repeated across seeds. Repeated requests may have used a cache. |

The 30-question training pilot temporarily increased the server's
`global.services.api.routing_preview.request_timeout_seconds` from 120 to
900 and the client's timeout from 125 to 905 seconds. The threshold and
decision priorities stayed fixed. All 29 completed receipts matched the
adjusted configuration hash
`52673a21e88fc2e46345f68df2a0c709a6980a3e36658570dff7cb9e1fcd100a`.
The longest completed request took 73.44 seconds. The interrupted request
has no recorded completion time.

The pilot's concentration follows from 28 observed depth values below the
threshold. In the paired and exception checks all 18 responses were
`selected`. The five held-out items in those checks served only to verify
eligibility and variant handling. They do not establish a test-set fallback
rate or a performance–cost result.

These checks used the v0.5.0 Router image (local image ID
`sha256:ec2ff450838e5caefbf97e1834319e12e740765f99296cda70a1f17b7fd07c28`)
and `vllm-sr/d3-lite` at `a8d25a91ef75552803f7009d25b7bd435991abd9`
on the native CPU engine with approximate numerics. The
[Preview client](llmrouterbench_preview.py) checks the active configuration
hash and native decision. These historical receipts predate the current
request fingerprint check and cannot be reused for export. The metadata
audit did not repeat inference.

## Submission decision

Keep the strict pair as a documented coverage gap. Treat the coverage-aware
recipe as a separate three-output setting. Before considering submission,
[isolate the five runs and verify their decisions](README.md#per-seed-evaluation)
against all 18,690 held-out items, including both ArenaHard variants.
Independently check the exported keys and report the actual model mix,
missing decisions and fallback rates for every dataset and seed.
