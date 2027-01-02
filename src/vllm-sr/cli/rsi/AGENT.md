# Agent RSI loop for a vLLM Semantic Router project

An RSI framework only coordinates the agent. The agent edits or trains.
`vllm-sr rsi` is the campaign kernel: it freezes, measures, accepts, and
restores. It does not write the candidate. Codex, InferRSI, or a human is a
pluggable proposer. Measurement uses the official sr-bench 1.0 protocol from
`vllm-sr benchmark`.

Stay on this command loop. Do not reverse-engineer CLI internals, install
recipe-lab, or invent a second evaluation protocol. Every command prints a
`vllm-sr.rsi.v1` JSON receipt. Read `status`, `reason`, `accepted`, `workdir`,
and `next_command`.

`init` and `start` freeze source, config, and the sr-bench plan to absolute
paths. Later `baseline`, `round`, and `final` keep using that frozen session
even if the agent changes directory. The default workdir is `.rsi`.

Three planes share this loop:

- Routing RSI (`--layer recipe`) evolves `recipes[]`. Continuous search stays
  on `python -m recipe_lab.rsi.cli`. One `vllm-sr rsi` campaign may still
  freeze a recipe candidate.
- System RSI (`--layer system`) mutates router source.
- Model RSI (`--layer model`) mutates the signal-model adapter.

One campaign mutates one layer. When Routing RSI plateaus, run
`vllm-sr rsi ceiling --ledger <recipe-lab-ledger.jsonl>` and open an inner
campaign. After `final` on system or model, resume Routing RSI.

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

Optional quality floors: `--min-accuracy` and `--max-error-rate`.

Layers:

- `recipe` may change `config.yaml`
- `system` may change router source
- `model` may change the signal-model adapter and freezes the base model

Everything else, including the frozen sr-bench plan, stays fixed.
Keep campaign files under `.rsi/`. Config, adapter, data, and the workdir are
tracked on their own and are not part of the source digest.

## 3. Iterate

Read `vllm-sr rsi status` and `vllm-sr rsi ledger`. Diagnose if useful, then
propose and measure one candidate:

```bash
vllm-sr rsi diagnose --summary "what failed" --workdir .rsi
vllm-sr rsi propose --workdir .rsi
# edit or train the candidate; an external proposer can set VLLM_SR_RSI_PROPOSER
vllm-sr rsi round --workdir .rsi
```

`diagnose` is optional. `propose` defaults to the workspace adapter: the
candidate is already on disk. A command proposer reads
`VLLM_SR_RSI_REQUEST` and writes `VLLM_SR_RSI_RESULT`.

The receipt reports `accepted`, `reason`, and official sr-bench metrics. A
rejected or failed candidate is restored to the last incumbent. Do not keep
rejected source, config, or adapter files.

## 4. Model layer

Model commands live on `cli/rsi/model/service.py`. The campaign kernel only
measures the bound adapter. `qualify` checks package coverage on the training
snapshot. `round` still accepts or rejects on the official sr-bench metrics.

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

A Model round is rejected unless the adapter digest changed. `vllm-sr benchmark
export` is the official development-matrix export. Holdout data is rejected.

## 5. Finish

```bash
vllm-sr rsi final --workdir .rsi
```

If the agent LLM requests should also go through the router:

```bash
vllm-sr rsi agent-config --config config.yaml --output optimizer.yaml
```
