# Agent RSI loop for a vLLM Semantic Router project

An RSI framework only coordinates the agent. The agent edits or trains.
`vllm-sr rsi` freezes, measures, accepts, and restores. Measurement uses the
official sr-bench 1.0 protocol from `vllm-sr benchmark`.

Stay on this command loop. Do not reverse-engineer CLI internals, install
recipe-lab, or invent a second evaluation protocol. Every command prints a
`vllm-sr.rsi.v1` JSON receipt. Read `status`, `reason`, `accepted`, `workdir`,
and `next_command`.

`init` and `start` freeze source, config, and the sr-bench plan to absolute
paths. Later `baseline`, `round`, and `final` keep using that frozen session
even if the agent changes directory. The default workdir is `.rsi`.

Recipe-lab recipe evolution remains `python -m recipe_lab.rsi.cli`.

## 1. Prepare the official benchmark plan

Follow the same commands as the product README:

```bash
vllm-sr benchmark catalog
vllm-sr benchmark dataset prepare --benchmark mmlu-pro --profile quick
vllm-sr benchmark dataset prepare --benchmark gpqa-diamond --profile quick
vllm-sr benchmark dataset combine <mmlu-pro-manifest> <gpqa-manifest>
```

Write a candidate manifest that references the frozen dataset and the live
router target, then freeze it with the official planner:

```bash
vllm-sr benchmark plan --manifest candidate.json --output .rsi/measure.plan.json
```

`--profile quick` is the default official development profile. Use `smoke` only
for a short protocol check. `standard` is the holdout profile and cannot be
exported for training.

## 2. Open the campaign

```bash
vllm-sr rsi init \
  --output intent.yaml \
  --layer system \
  --backend native \
  --profile quick \
  --manifest .rsi/measure.plan.json \
  --source-root . \
  --config config.yaml \
  --metric latency_p50_s \
  --direction minimize
vllm-sr rsi start --intent intent.yaml --workdir .rsi
vllm-sr rsi baseline --workdir .rsi
```

Layers:

- `recipe` may change `config.yaml`
- `system` may change router source
- `model` may change the signal-model adapter

Everything else, including the frozen sr-bench plan, stays fixed.

## 3. Iterate

Read `vllm-sr rsi status` and `vllm-sr rsi ledger`. Make one candidate change,
then:

```bash
vllm-sr rsi round --workdir .rsi
```

The receipt reports `accepted`, `reason`, and official sr-bench metrics. A
rejected or failed candidate is restored to the last incumbent. Do not keep
rejected source, config, or adapter files.

## 4. Model layer

```bash
vllm-sr benchmark export RUN_ID --output .rsi/official-dev-export.json
vllm-sr rsi data export --source bench --input .rsi/official-dev-export.json --out .rsi/snapshot/
```

Train on GPU with the reference in `cli/rsi/model/reference/TRAINING.md`, then:

```bash
vllm-sr rsi adapter load --artifact .rsi/adapter/ --model-root <signal-model-dir>
vllm-sr rsi adapter qualify --artifact .rsi/adapter/ --snapshot .rsi/snapshot/
vllm-sr rsi round --workdir .rsi
```

`vllm-sr benchmark export` is the official development-matrix export. Holdout
data is rejected.

## 5. Finish

```bash
vllm-sr rsi final --workdir .rsi
```

If the agent LLM requests should also go through the router:

```bash
vllm-sr rsi agent-config --config config.yaml --output optimizer.yaml
```
