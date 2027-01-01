---
is_mtpe: false
title: 用 Agent 安装
sidebar_label: 用 Agent 安装
description: 用一条提示词让编程 agent 安装、配置并验证 vLLM Semantic Router，再用专项 skill 运维、诊断、评测和调优它。
translation:
  source_commit: "0638639a4a6eeb7241d2d0ebfffe9a221aef169c"
  source_file: "docs/installation/agent.md"
  outdated: false
---

import CodeBlock from '@theme/CodeBlock'
import {
  AGENT_INSTALL_PROMPT,
  AGENT_SKILL_PATH,
} from '@site/src/data/installation'

# 用 Agent 安装 {#install-with-an-agent}

把这条提示词粘贴给一个能访问目标机器终端的编程 agent：

<CodeBlock language="text">{AGENT_INSTALL_PROMPT}</CodeBlock>

提示词指向 <a href={AGENT_SKILL_PATH}>vLLM SR skill</a>。它带着 agent 从一台装有 Docker 的主机出发，在 CPU、GPU 主机或 Kubernetes 集群上完成安装，直到一个经过路由的请求被验证通过。告诉 agent 要用哪些模型（例如本地的 Ollama、vLLM 服务或托管 API）以及有哪些约束；对服务之外的任何改动，它都会先征求你的同意。Dashboard 和 Playground 检查是可选的。之后，同一个 skill 还能升级服务、迁移配置、诊断故障和调优路由。

:::note 发布渠道
这个 skill 与本文档一样跟随 `main`。当稳定版能读取 v0.5 配置（`vllm-sr config schema` 报告 `"config_version": "v0.5"`）时，它安装稳定版，否则安装开发渠道，并告诉你装的是哪一个。
:::

Router 运行起来后，[接入你的 agent harness](agent-harness)。

## Skill 涵盖的任务 {#what-the-skill-covers}

| 任务 | Agent 做什么 |
| --- | --- |
| 部署 | 安装 CLI，编写并校验配置，在 Docker 或 Kubernetes 上启动服务并检查 |
| 配置 | 用 `config validate`、`config plan` 和 `config apply` 修改模型、信号、决策、插件、配方或入口 |
| 验证 | 预览路由，探测完整路由路径，读取响应头，检查决策模型 |
| 维护 | 升级、迁移到 v0.5、回滚配置版本、备份与恢复、轮换密钥、移除服务 |
| 排障 | 把症状对应到检查项和修复方法 |
| 优化 | 选择决策模型及其硬件，调优配方，衡量质量、延迟和成本 |

首次安装会先做只读的预检（Docker、内存、磁盘、端口、GPU，以及已在运行的服务），选择平台和发布渠道，编写并校验一份配置（一条关键词路由和一条由决策模型判断的路由），启动服务，然后逐项验证：状态、就绪、路由预览、带 `x-vsr-*` 响应头的路由请求，以及路由探测。最后交付版本、配置路径、端点和每项检查的结果。每一步都可以安全地重复执行。

## 专项 skill {#focused-skills}

更聚焦的任务，可以把下面的某个 skill 交给 agent。每个 skill 都不需要仓库检出即可加载。

| 目标 | Skill | 保留的证据 |
| --- | --- | --- |
| 启动本地 Router 或决策模型 | [Serve](https://vllm-sr.ai/install/agent/vllm-sr-serve/SKILL.md) | 配置、平台、状态、就绪情况，以及一次路由或 System One 探测 |
| 解析由模型回答的信号 | [Decision model](https://vllm-sr.ai/install/agent/vllm-sr-decision-model/SKILL.md) | 问题到部署的映射、清单、答案和追踪 |
| 提出工作负载策略 | [Configure recipe](https://vllm-sr.ai/install/agent/vllm-sr-configure-recipe/SKILL.md) | 基线、候选差异，以及 validate 和 plan 的结果 |
| 解释错误的路由或失败的回答 | [Diagnose routing](https://vllm-sr.ai/install/agent/vllm-sr-diagnose-routing/SKILL.md) | 固定的请求、预览、探测、响应头，以及第一个出错的环节 |
| 测量固定的工作负载 | [Benchmark](https://vllm-sr.ai/install/agent/vllm-sr-benchmark/SKILL.md) | 数据集和计划的摘要、运行 ID、覆盖率和报告 |
| 判断 A/B 结果 | [Compare configurations](https://vllm-sr.ai/install/agent/vllm-sr-compare-configurations/SKILL.md) | 兼容的运行 ID、配对用例、不确定性和成本依据 |
| 改进维护中的配方 | [Tune recipe](https://vllm-sr.ai/install/agent/vllm-sr-tune-recipe/SKILL.md) | 诊断用例、守护下限、候选差异，以及前后两次运行 |

上面的提示词加载的是[运维 skill](https://vllm-sr.ai/install/agent/vllm-sr/SKILL.md)。[Skill 目录](https://github.com/vllm-project/semantic-router/blob/main/tools/agent/skills/README.md)还列出了面向贡献者的 skill。

## Agent 依赖的契约 {#what-the-agent-works-against}

Agent 使用与 CLI 和 Dashboard 相同的契约：

| 用途 | CLI 或 Router 契约 |
| --- | --- |
| 发现可用操作 | `GET /api/v1?audience=agent&visibility=primary` |
| 查看某个操作 | `GET /openapi.json?path=...&method=...` |
| 发现配置结构 | `vllm-sr config schema` 或 `GET /api/v1/config/schema` |
| 发现内置配方 | `vllm-sr recipe builtin list` |
| 首次启动 | `vllm-sr config validate`，然后 `vllm-sr serve --config config.yaml` |
| 检查服务 | `vllm-sr status`、`GET /ready` |
| 检查决策模型 | `GET /api/v1/inventory/model-runtime` |
| 规划并应用修改 | `vllm-sr config validate`、`vllm-sr config plan`、`vllm-sr config apply` |
| 列出并恢复版本 | `vllm-sr config versions`、`vllm-sr config rollback` |
| 先测路由逻辑，再测数据路径 | `vllm-sr route preview`，然后 `vllm-sr route probe` |
| 衡量质量、延迟和成本 | `vllm-sr benchmark plan`、`vllm-sr benchmark run` |

管理 API（本地服务的 8080 端口）提供健康检查、发现、配置和 OpenAPI；推理 listener（8899 端口）提供[模型 API](protocol-compatibility)。Agent 应分别发现这两者，而不是由一个推断另一个。

## 安全边界 {#safety-boundaries}

- API 密钥和提供方凭据只放在环境变量中，绝不出现在提示词、YAML、命令参数或日志里。
- 在安装软件包、把端口开放到回环地址以外、停止或升级你在运行的服务、删除数据卷或状态，或动到不是它启动的服务之前，agent 会先征求同意。
- 路由预览只运行信号，不调用模型；路由探测才是经过所选后端的端到端检查。
- 正在运行的 Router 的发现、schema 和 OpenAPI 应答，是其已安装版本的权威依据。

更深入的配置工作，见[配置契约](configuration-contract)和[配置工作流](configuration-workflows)。
