---
is_mtpe: false
title: 下一步
sidebar_label: 下一步
sidebar_position: 5
description: 完成快速开始之后，按目标选择下一步：从设计路由策略，到部署、加固与运维 vLLM Semantic Router。
translation:
  source_commit: "0638639a4a6eeb7241d2d0ebfffe9a221aef169c"
  source_file: "docs/installation/next-steps.md"
  outdated: false
---

# 下一步 {#next-steps}

你已经有一个提供 `vllm-sr/auto` 的 Router，也许还有一个自己的决策模型。按你想做的事选择下一步。

## 设计请求的路由方式 {#shape-how-requests-are-routed}

- [入口与配方](../tutorials/global/entrypoints-and-recipes.md)：发布模型名，以及每个名字背后的策略。
- [信号](../tutorials/signal/overview.md)、[决策](../tutorials/decision/overview.md)和[算法](../tutorials/algorithm/overview.md)：配方读取什么、如何做决定、如何挑选或组合模型。
- [插件](../tutorials/plugin/overview.md)：为路由加上提示词、检索、缓存、脱敏和安全检查。
- [System One](../system-one/get-started/overview.md)：向决策模型提出你自己的问题。

## 配置模型和 Router {#configure-models-and-the-router}

- [配置](configuration.md)：逐节说明配置文件。
- [模型](model-configuration.md)：提供方、后端、上限、超时和回退。
- [选择决策模型](../model-runtime/get-started/choose-a-model.md)：尺寸、硬件和准确率。

## 部署 {#deploy}

- [选择部署方式](deployment-options.md)：Docker、Kubernetes 和网关模式。
- [Kubernetes Operator](k8s/operator.md) 和[网关](k8s/gateways.md)。
- 硬件：[AMD ROCm](amd-rocm.md)、[NVIDIA CUDA](nvidia-cuda.md)、[AMD AI PC](amd-ai-pc) 和 [Ascend NPU](ascend-npu.md)。

## 运维 {#operate}

- [安全加固](security-hardening.md)：密钥、身份，以及每个客户端能看到什么。
- [API 与可观测性](../tutorials/global/api-and-observability.md)：指标、追踪、Router Replay 和花费预算。
- [升级与回滚](upgrade-rollback.md)。
- [故障排查](../troubleshooting/common-errors.md)和[常见问题](../faq.md)。

## 接入 agent {#connect-agents}

- [Agent harness 的 Router 设置](agent-harness-router)和 [`vllm-sr connect` 参考](agent-harness-connect)。
- [用 Agent 安装](agent.md)：让编程 agent 安装并运维 Router。

## 衡量与改进 {#measure-and-improve}

- [基准测试](../benchmarking/overview.md)：在修改配方之前衡量质量、延迟和成本。

问题和想法欢迎发到 [GitHub Discussions](https://github.com/vllm-project/semantic-router/discussions)。
