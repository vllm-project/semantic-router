# RSI live experiment harness (issue #8428)

Proves RSI can evolve routing configuration **without hand-editing `recipes[]`**.

## Stack

- 4 local OpenAI-compatible vLLM endpoints (tensor-parallel size and device map are set in `launch_models.example.sh`):
  - `Qwen2.5-3B-Instruct` `:8001`
  - `Qwen2.5-7B-Instruct` `:8002`
  - `Qwen2.5-14B-Instruct` `:8003` (swap if your serving image lacks support)
  - `Qwen2.5-32B-Instruct` `:8004`
- `vllm-sr serve` router stack
- Evaluation **only** via `vllm-sr benchmark` (sr-bench) — no new bench

## Models from ModelScope (example)

```bash
# adjust cache root for your site
modelscope download --model Qwen/Qwen2.5-3B-Instruct
modelscope download --model Qwen/Qwen2.5-7B-Instruct
modelscope download --model Qwen/Qwen2.5-14B-Instruct
modelscope download --model Qwen/Qwen2.5-32B-Instruct
```

Use `./launch_models.example.sh` as a template for your accelerator device map (CUDA or ROCm).

## RSI control plane

RSI uses the unified `stage_bo` proposer (pluggable decision model + multi-constraint STAGE-BO) with four built-in presets (`cost_saver`, `balanced`, `quality_first`, `latency_first`).

```bash
pip install -e tools/recipe-lab
pip install -e src/vllm-sr   # or your usual vllm-sr install

# Initialize with a preset, optional hard caps, and decision model backend
python -m recipe_lab.rsi.cli init \
  --output /tmp/intent.yaml \
  --preset balanced \
  --min-quality 0.78 \
  --max-cost-per-1k 4.0 \
  --max-p95-ms 1500 \
  --decision-backend auto \
  --autonomy shadow
# Supported --decision-backend values: auto | local_systemone | hosted_d3 | local_d3 | router_llm | openai_chat | none
# auto asks the live router's System One decision model (Vela, MOBIUS, d3, ...)
# or use the checked-in examples/rsi-live/intent.yaml

python -m recipe_lab.rsi.cli plan --intent examples/rsi-live/intent.yaml \
  --model Qwen/Qwen2.5-3B-Instruct \
  --model Qwen/Qwen2.5-7B-Instruct \
  --model Qwen/Qwen2.5-14B-Instruct \
  --model Qwen/Qwen2.5-32B-Instruct \
  --workdir /tmp/rsi-live

python -m recipe_lab.rsi.cli bootstrap --intent examples/rsi-live/intent.yaml \
  --model Qwen/Qwen2.5-3B-Instruct \
  --model Qwen/Qwen2.5-7B-Instruct \
  --model Qwen/Qwen2.5-14B-Instruct \
  --model Qwen/Qwen2.5-32B-Instruct \
  --workdir /tmp/rsi-live

# feed outcomes / classes as JSONL evidence for diagnose
python -m recipe_lab.rsi.cli run --intent examples/rsi-live/intent.yaml \
  --model Qwen/Qwen2.5-3B-Instruct \
  --model Qwen/Qwen2.5-7B-Instruct \
  --model Qwen/Qwen2.5-14B-Instruct \
  --model Qwen/Qwen2.5-32B-Instruct \
  --evidence examples/rsi-live/evidence.sample.jsonl \
  --workdir /tmp/rsi-live
```

## sr-bench (quality claim)

```bash
vllm-sr benchmark catalog
vllm-sr benchmark dataset prepare --benchmark mmlu-pro --profile quick
# register targets from targets.example.json (worker-reachable URLs)
vllm-sr benchmark plan --manifest /path/to/plan.json --output /tmp/frozen.json
vllm-sr benchmark run --manifest /tmp/frozen.json
vllm-sr benchmark compare BASELINE_ID CANDIDATE_ID
```

Arms: see `arms.json` (A0/A1/A2/A4). A4 must record **zero human recipe edits**.

## Pre-registered success

- Quality non-inferior to A0 within 0.01
- Lower strong-share or cost vs A0
- Graduation rejects premature `auto`
- Canary regression rolls back
