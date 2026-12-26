# Single-device decision regression

Run this from `src/model-runtime` with an installed runtime and a verified local
model directory. Use the same tool revision on both checkouts. Set
`PYTHONPATH` to the checkout being measured. Each invocation starts a new
offline runtime, disables the result cache and uses zero media worker processes.
Only the capture command loads a model. Run one capture at a time on the same
reserved device. Verify the device label, environment and model identity before
comparing.

```bash
# Run once from each checkout with OUT set to a new path, such as /tmp/a.json.
PYTHONPATH=. python tools/single_card.py capture \
  --device npu:0 --model "$MODEL_DIR" --output "$OUT"

python tools/single_card.py compare /tmp/a.json /tmp/b.json \
  --atol 1e-6 --threshold 0.3 --threshold 0.5
```

Use `--device cpu` for a CPU run. The default engine is `native`.
`--engine`, `--max-num-batched-tokens` and `--model-options` (a JSON object)
are optional. Keep their values identical across a pair. No part of the tool
depends on a particular scheduler or executor implementation.

## What a capture contains

For each built-in decisions request the tool first calls `golden_surface` to
obtain the answers in the released split. It then calls `Runtime.call` with
the same body and records the online answers, token usage and other decision
fields such as Vela spans, sets and thresholds. Transient metadata and the
served model name are excluded. The input digest preserves key order.
Snapshots can contain user data, including text extracted from spans.
Keep them outside source control.

To replay an additional panel, pass `--requests /path/to/panel.json` to both
captures. Use an array of single-state decisions bodies, for example

```json
[
  {
    "state": "I was charged twice",
    "questions": {
      "urgent": {"type": "noul", "instructions": "Is this urgent?"},
      "team": {
        "type": "choice",
        "instructions": "Which team?",
        "criteria": {"billing": "Refunds", "tech": null}
      }
    }
  }
]
```

## Interpreting a comparison

- Start with two captures of the unchanged revision to measure natural
  variation. Set `--atol` before comparing two revisions. It defaults to zero
  and applies only to floating-point values. Choice labels, integer span
  boundaries, tokens, dictionary keys and their order must match exactly.
  Threshold crossings use `>=` and fail the comparison even within tolerance.
  `--threshold` can be repeated and defaults to 0.5 if omitted.
- `compatible` compares released against released and online against online.
  The `released_to_online_*` fields describe the gap between the two paths
  within each version. An existing gap is reported separately.
- `online_reference_matched` checks the online outputs of built-in requests
  against the published reference selected at startup, using the runtime's
  original tolerance. It is false without a matching reference. Custom
  requests participate in the version comparison only. A startup check can
  pass while online image batching changes a probability enough to miss
  the published reference.
- A failed capture, invalid input, missing answer, mismatched configuration
  or incompatible pair exits nonzero. Use `--require-online-reference` on
  `compare` to also fail on an unmatched or unavailable online reference.
  Captures leave published references untouched. Replay measures agreement
  and does not establish accuracy on a labeled production corpus.
