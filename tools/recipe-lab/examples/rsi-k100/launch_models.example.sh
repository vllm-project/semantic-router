#!/usr/bin/env bash
# Example: four Qwen2.5 Instruct tiers on 8 DCU/GPU cards (TP=2 each).
# Edit MODEL_ROOT / IMAGE / serve flags for the local vLLM DCU image.
set -euo pipefail

MODEL_ROOT="${MODEL_ROOT:-/data/models}"
IMAGE="${IMAGE:-harbor.sourcefind.cn:5443/dcu/admin/base/vllm:0.11.0}"

launch() {
  local name="$1" model="$2" port="$3" devices="$4"
  docker run -d --name "rsi-${name}" --network host \
    -e HIP_VISIBLE_DEVICES="${devices}" \
    -v "${MODEL_ROOT}:/models" \
    "${IMAGE}" \
    vllm serve "/models/${model}" \
      --host 0.0.0.0 --port "${port}" \
      --tensor-parallel-size 2 \
      --served-model-name "${model}"
}

launch qwen3b  Qwen/Qwen2.5-3B-Instruct  8001 0,1
launch qwen7b  Qwen/Qwen2.5-7B-Instruct  8002 2,3
launch qwen14b Qwen/Qwen2.5-14B-Instruct 8003 4,5
launch qwen32b Qwen/Qwen2.5-32B-Instruct 8004 6,7

echo "Started four vLLM endpoints on :8001-:8004"
