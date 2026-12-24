---
title: 发布说明：内置模型现在是路由配方
description: recipes/ 中的路由配方取代了 MoM V1 模型和 config/recipes/ 下的独立配方。
is_mtpe: false
translation:
  source_commit: "ef9be1449de9b3fa87413beebb022b37920f213b"
  source_file: "docs/release-notes/routing-recipes.md"
  outdated: false
---

# 发布说明：内置模型现在是路由配方 {#release-note-the-built-in-models-are-the-routing-recipes}

本版本用 [`recipes/`](https://github.com/vllm-project/semantic-router/tree/main/recipes) 中的路由配方取代了 MoM V1 模型和 `config/recipes/` 下的独立配方：九个智能体原生配方，每个场景一个，它们的模型以等级（free、fast、general、strong、max）表示，由推荐风格填充。[recipes.vllm-sr.ai](https://recipes.vllm-sr.ai) 列出了它们的模型、风格和支持的 harness。

## 变化 {#what-changes}

- **内置模型。** `vllm-sr/software-engineering`、`vllm-sr/research`、`vllm-sr/business`、`vllm-sr/hardware-engineering`、`vllm-sr/information-technology`、`vllm-sr/operations`、`vllm-sr/sales-marketing`、`vllm-sr/solutions` 和 `vllm-sr/private-assistant` 取代了 `vllm-sr/mom-v1-blend`、`-lite`、`-flash`、`-ultra` 和 `-vault`。目录的默认模型是 `vllm-sr/software-engineering`。
- **启动配方。** `vllm-sr serve --recipe <id>` 启动一个配方，由 Dashboard 的配方设置把它的等级绑定到你的模型。`vllm-sr recipe export <id>` 写出它的配置，以配置即代码的方式管理。`vllm-sr recipe builtin list` 和 `export` 提供这九个 bundle。
- **已退役。** `vllm-sr recipe builtin init`，以及 Dashboard 中为内置配方创建模型的流程，两者都是逐个绑定 bundle 的决策。独立配方以及 v0.4 和 v0.5 目录快照已移除；它们仍可在 [v0.5.0 标签](https://github.com/vllm-project/semantic-router/tree/v0.5.0/config/recipes)中查看。

指名 MoM V1 模型的配置或请求，以及每个已退役的命令，都会被拒绝并给出替代方案。迁移方法以及各类工作对应的配方见[升级与回滚](../installation/upgrade-rollback#built-in-recipes)。
