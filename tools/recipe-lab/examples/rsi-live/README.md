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

```bash
pip install -e tools/recipe-lab
pip install -e src/vllm-sr   # or your usual vllm-sr install

vllm-sr rsi init --output /tmp/intent.yaml --autonomy shadow
# or use the checked-in intent.yaml

vllm-sr rsi plan --intent examples/rsi-live/intent.yaml \
  --model Qwen/Qwen2.5-3B-Instruct \
  --model Qwen/Qwen2.5-7B-Instruct \
  --model Qwen/Qwen2.5-14B-Instruct \
  --model Qwen/Qwen2.5-32B-Instruct \
  --workdir /tmp/rsi-live

vllm-sr rsi bootstrap --intent examples/rsi-live/intent.yaml \
  --model Qwen/Qwen2.5-3B-Instruct \
  --model Qwen/Qwen2.5-7B-Instruct \
  --model Qwen/Qwen2.5-14B-Instruct \
  --model Qwen/Qwen2.5-32B-Instruct \
  --workdir /tmp/rsi-live

# feed outcomes / classes as JSONL evidence for diagnose
vllm-sr rsi run --intent examples/rsi-live/intent.yaml \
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
