---
title: vLLM 引擎
sidebar_label: vLLM 引擎
sidebar_position: 7
description: 在 CUDA GPU 上通过 vLLM 的 pooling runner 运行 Decision 2.0 骨干网络。
translation:
  source_commit: "c0f9cd78f2b98a755d35aed97d2bb61c5aa4eadf"
  source_file: "docs/model-runtime/deploy/vllm-engine.md"
  outdated: false
is_mtpe: true
---

# vLLM 引擎 {#vllm-engine}

可选的 `vllm` 引擎在模型运行时的进程内，通过 vLLM 的 pooling runner 运行
Decision 2.0 模型的解码器骨干网络。族的读出仍由运行时自己完成，所以请求和答案的
形式不变。Router 镜像不包含 vLLM，`--engine auto` 也只在 `native` 之后才尝试它，
所以需要按名称选择它。

## 何时使用 {#when-to-use-it}

繁忙的 CUDA 部署、每个请求的问题较少时，选择它。在 Decision 2.0 上，16 和 64 个并发请求时，
它每秒回答的请求数是 `native` 的 1.1 到 2.9 倍。一次只处理一个请求、请求包含很多问题
（`native` 会共享它们的上下文），或答案必须与 `native` 完全一致时，请继续使用 `native`：
vllm 引擎会改变 400 个选择中的 1 到 5 个。

## 支持的模型 {#supported-models}

| 模型 | 骨干网络 |
| --- | --- |
| [Kai-0.6B](../supported-models/decision-2/kai-0-6b.md) | Qwen3 |
| [Eos-0.8B](../supported-models/decision-2/eos-0-8b.md)、[Sol-2B](../supported-models/decision-2/sol-2b.md)、[Nox-4B](../supported-models/decision-2/nox-4b.md)、[Lux-9B](../supported-models/decision-2/lux-9b.md) | Qwen3.5 |

[Vega-27B](../supported-models/decision-2/vega-27b.md) 的骨干网络类型相同，但还没有记录。
其他模型在加载时都会被引擎拒绝：编码器、图像塔、适配器、LoRA、量化检查点，以及 CUDA
以外的设备。

## 安装与启动 {#install-and-serve}

vLLM 固定了自己的 PyTorch 版本，所以请在单独的环境中安装 `vllm` extra：

```bash
pip install "./src/model-runtime[vllm]"
vllm-srun serve vllm-sr/Decision-2.0-Kai-0.6B --engine vllm --device cuda:0 --port 8100
```

- **显存：** 引擎为权重和 vLLM 的缓存预留 GPU 一半的显存。
- **首次启动：** vLLM 会编译骨干网络，并按 GPU 把结果缓存在 `VLLM_CACHE_ROOT`
  （默认 `~/.cache/vllm`）下；之后的启动会复用它。
- **共享上下文：** 关闭。引擎只运行填充后的行，`--enable-shared-context` 会在启动时失败。

## 记录 {#records}

- [与 native 的答案对比](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/cuda-decision2-vllm-parity.md)：400 个选择中有 1 到 5 个改变，
  重跑结果完全相同。
- [与 native 的速度对比](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/cuda-decision2-vllm-performance.md)：单个请求、
  每个请求多个问题，以及 1 到 64 个并发客户端。
