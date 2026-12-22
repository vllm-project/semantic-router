---
title: 请求参数
description: request_params 是一个路由局部插件，在将 OpenAI Chat Completions 请求正文转发给后端之前进行校验和裁剪。
is_mtpe: false
translation:
  source_commit: "6b78274bb542be21ea909726e72689d8fc6f86ab"
  source_file: "docs/tutorials/plugin/request-params.md"
  outdated: false
---

# 请求参数

## 概览

`request_params` 是一个路由局部插件，在将 OpenAI Chat Completions 请求正文转发给后端之前进行校验和裁剪。

## 主要优势

- 按路由限制昂贵参数（`max_tokens`、`n`）。
- 对不应暴露 token 分布的层级阻止敏感参数，例如 `logprobs` / `top_logprobs`。
- 可以用 `blocked_params: [prompt_cache_key]` 在派发到后端之前移除客户端的 `prompt_cache_key`。
- 当一条路由的所有后端都拒绝 `min_p` 和 `logit_bias` 时（例如运行推测解码的 vLLM），可以用 `blocked_params: [min_p, logit_bias]` 移除它们。若只对某个模型移除，请在[该模型的 `unsupported_capabilities`](../../installation/protocol-compatibility#sampling-controls-a-backend-rejects) 中列出。后端 API 无法携带的可选采样控制（例如发往 Messages 的 `seed`）两者都不需要：Router 会[对该后端省略它](../../installation/protocol-compatibility#optional-sampling-controls)。

## 解决什么问题？

模型路由可以限制由哪个后端服务请求，但客户端仍可通过请求参数放大成本或提取 logits。该插件在决策匹配后对请求正文强制按决策的限制。

## 何时使用

- 某个层级或路由不得请求 logprobs 或多次补全
- 需要对 `max_tokens` 或 `n` 设置与客户端输入无关的硬上限

## 配置

在 `recipes[].decisions[].plugins` 下添加该插件：

```yaml
plugins:
  - type: request_params
    configuration:
      blocked_params:
        - logprobs
        - top_logprobs
      max_tokens_limit: 500
      max_n: 1
```

在 DSL 中，同一插件可以写成：

```dsl
PLUGIN request_params {
  blocked_params: ["logprobs", "top_logprobs"]
  max_tokens_limit: 500
  max_n: 1
}
```

`max_tokens_limit` 限制的是全部输出，思考也算在内。当它把 `max_tokens` 降到 Anthropic `thinking.budget_tokens` 或更低时，预算会降到比上限少一个 token。Anthropic 要求预算至少为 1024，因此上限为 1024 或更低的 Anthropic 路由仍会拒绝思考预算。

`blocked_params` 不能包含 `stream`。客户端请求流式时，路由器才以流式返回答案，因此列出它的配置会在加载时失败。

该插件强制一组有界的 OpenAI Chat Completions 字段。它不是通用 JSON schema 防火墙，也不授权调用方。路由器已经会拒绝客户端线路格式未声明的请求字段，因此该插件没有 `strip_unknown`：仍设置它的配置会在加载时以一行提示失败，`vllm-sr config migrate` 会删除它。完整示例见：
[`config/fragments/plugin/request-params/budget-tier.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/plugin/request-params/budget-tier.yaml)。
