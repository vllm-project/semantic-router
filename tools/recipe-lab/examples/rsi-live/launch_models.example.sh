#!/usr/bin/env bash
# Example: four Qwen2.5 Instruct tiers served by vLLM, one container per tier.
# Hardware neutral: set IMAGE to a vLLM image for your accelerator and
# DEVICE_ENV / DEVICES_* for your device map (HIP_VISIBLE_DEVICES on ROCm,
# CUDA_VISIBLE_DEVICES on CUDA). TP defaults to 1; raise it for large tiers.
set -euo pipefail

MODEL_ROOT="${MODEL_ROOT:-/data/models}"
IMAGE="${IMAGE:?set IMAGE to a vLLM image for your accelerator}"
DEVICE_ENV="${DEVICE_ENV:-HIP_VISIBLE_DEVICES}"
TP="${TP:-1}"

launch() {
  local name="$1" model="$2" port="$3" devices="$4"
  docker run -d --name "rsi-${name}" --network host \
    -e "${DEVICE_ENV}=${devices}" \
    -v "${MODEL_ROOT}:/models" \
    "${IMAGE}" \
    vllm serve "/models/${model}" \
      --host 0.0.0.0 --port "${port}" \
      --tensor-parallel-size "${TP}" \
      --served-model-name "${model}"
}

launch qwen3b  Qwen/Qwen2.5-3B-Instruct  8001 "${DEVICES_QWEN3B:-0}"
launch qwen7b  Qwen/Qwen2.5-7B-Instruct  8002 "${DEVICES_QWEN7B:-1}"
launch qwen14b Qwen/Qwen2.5-14B-Instruct 8003 "${DEVICES_QWEN14B:-2}"
launch qwen32b Qwen/Qwen2.5-32B-Instruct 8004 "${DEVICES_QWEN32B:-3}"

echo "Started four vLLM endpoints on :8001-:8004"
