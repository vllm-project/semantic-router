# Signal-model adapter training reference

vllm-sr does not train adapters. The RSI agent trains on a GPU node, then
hands a frozen package back to `vllm-sr rsi`.

The signal model is whichever classifier or decision model the router uses.
Its package must provide `signal_config.json` or `vela3_config.json`.

## Freeze

- Keep the signal-model base frozen at the revision pinned in its config.
- Train one gated adapter at a time, for example `decision`, `span`, or `ner`.
- Do not change router source or `config.yaml` in a model-layer campaign.
- Train only on the exported development snapshot. Holdout data stays out.

## Data

Export a snapshot first:

```bash
vllm-sr rsi data export --source labels --input labels.jsonl --out snapshot/
```

Each record is JSONL with `text` and `label`. Replay and sr-bench development
exports are also accepted.

## Output package

Write this directory:

```text
adapter/
  adapter.json
  decision_lora.safetensors
  predictions.jsonl
```

`adapter.json`:

```json
{
  "schema": "vllm-sr.signal-adapter.v1",
  "adapter_name": "decision",
  "base_revision": "<frozen signal-model revision>",
  "weights_file": "decision_lora.safetensors",
  "sha256": "<digest of the weights file>"
}
```

`predictions.jsonl` is the agent evaluation on the same snapshot, one row per
record, with `text` and `prediction`. Rows are matched by `text`, in any order.

See `train_example.py` for the command shape. It checks GPU availability and
the snapshot contract; the agent fills in the actual training loop.

## After training

```bash
vllm-sr rsi adapter load --artifact adapter/ --model-root <signal-model-dir>
vllm-sr rsi adapter qualify --artifact adapter/ --snapshot snapshot/
```

Then let `vllm-sr rsi round` serve the candidate adapter and score the router
with the frozen official sr-bench plan. See `cli/rsi/AGENT.md` for the full
agent loop.
