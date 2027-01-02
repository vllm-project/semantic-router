---
is_mtpe: false
title: 接入你的 agent
sidebar_label: 接入你的 agent
sidebar_position: 3
description: 用一条 vllm-sr connect 命令把 Claude Code、Codex、Pi、OpenCode、OpenClaw、DeepSeek Harness 或 Antigravity 接到 Router，检查连接，也可以撤销。
translation:
  source_commit: "0638639a4a6eeb7241d2d0ebfffe9a221aef169c"
  source_file: "docs/installation/agent-harness.md"
  outdated: false
---

# 接入你的 agent {#connect-your-agent}

Agent harness 仍然负责自己的 agent 循环、工具和任务状态；Router 为它的每次调用选择模型。`vllm-sr connect <harness>` 用一条命令把 harness 指向 Router 的入口 `vllm-sr/auto`：先展示要改动的 harness 设置，经你同意后写入，还可以检查连接、撤销改动。

**开始之前，** 需要一个正在运行、每个决策都已绑定模型的 Router，也就是完成[快速开始：Router 模式](quickstart.md)后的状态。如果所选入口需要 API 密钥，先导出它：

```bash
export VLLM_SR_API_KEY='<your entrypoint key>'
```

为 Claude Code 或 Codex 配置 vSR 插件时，`connect` 还会检查插件将调用的本地 System One 模型，默认是所选 listener 发布的第一个模型。即使 Chat 入口公开，该模型受保护时也需要密钥。缺少所需密钥时，`connect` 会在写入设置前停止。使用 `--no-vsr` 可跳过插件设置。插件无法运行 `--key-command`，使用该选项也会跳过插件设置。

Codex 插件优先使用 `VSR_RUNTIME_TOKEN`。如果设置了 `VSR_RUNTIME_MODEL`，`connect codex` 会检查该模型，同时保留 `vsr.json` 中的默认模型。如果运行 `connect` 时 `VSR_RUNTIME_URL` 指向其他服务，`connect` 会跳过本地模型的密钥检查，并清除插件对网关密钥变量的引用。该服务需要密钥时，请为插件设置 `VSR_RUNTIME_TOKEN`。更改运行时地址或模型后，请重新运行 `connect codex`。

## 从配方开始 {#start-from-a-recipe}

```bash
vllm-sr serve --recipe 'https://recipes.vllm-sr.ai/r/software-engineering?style=closed-models'
# 在 Dashboard 中为每个决策绑定模型，然后激活
vllm-sr connect claude-code --check
```

路由配方的配置已经包含每个受支持 harness 对 Router 的需要：会话头、上限，以及它可以接受的协议损失。一个从配方启动的 Router 可以同时服务 Claude Code、Codex 和其他 harness。如果使用自己写的配置，`vllm-sr connect` 会报告其中缺少的设置；完整列表见 [Agent harness 的 Router 设置](agent-harness-router)。

## 受支持的 harness {#supported-harnesses}

| Harness | 接入 | 然后启动 |
| --- | --- | --- |
| [Claude Code](#claude-code-and-codex-cli) | `vllm-sr connect claude-code` | `claude` |
| [Codex CLI](#claude-code-and-codex-cli) | `vllm-sr connect codex` | `codex --profile vllm-sr` |
| [Pi](#pi) | `vllm-sr connect pi` | `pi --provider vllm-sr --model vllm-sr/auto` |
| [OpenCode](#opencode) | `vllm-sr connect opencode` | `opencode` |
| [OpenClaw](#openclaw) | `vllm-sr connect openclaw` | `openclaw gateway restart` |
| [DeepSeek Harness](#deepseek-harness) | `vllm-sr connect deepseek-harness` | `dsh web` |
| [Antigravity](#antigravity) | `vllm-sr connect antigravity` | `agy` |

以上都是 **Supported**：它们通过了 [Agent harness 支持](agent-harness-support)中的十二项检查，从接入一直到在 CI 中回放一段真实会话的录制。[VS Code 和 Copilot CLI](#vs-code-and-copilot-cli) 需要手动接入。

## `vllm-sr connect` 做了什么 {#what-vllm-sr-connect-does}

- **先检查 Router。** 它读取当前目录中的配置（`--config` 可指定其他文件），否则读取本地 Router 当前使用的配置。只要某个决策没有能应答的模型，它就拒绝写入并指出是哪个决策。随后它用 harness 自己的协议，经 Router 发出一次普通回复和一次流式工具调用循环。
- **先展示改动，再写入。** 只改它负责的键，harness 的其他设置保持不变。它把 harness 的上下文窗口设为入口可达模型中最小的那个窗口。
- **`--check`** 还会经 Router 真正运行一次 harness，执行一个需要调用工具的小任务。
- **`--dry-run`** 只展示将写入的内容，不写任何东西。
- **`--launch`** 经 Router 启动 harness 的一次会话，不写入设置（Pi 和 OpenClaw 除外）。
- **`--undo`** 把每项设置恢复成原来的值。
- **`vllm-sr connect status`** 列出每个连接，以及它的网关现在是否应答。

所有选项和每个 harness 文件中的内容，见 [`vllm-sr connect` 参考](agent-harness-connect)。

## Claude Code 和 Codex CLI {#claude-code-and-codex-cli}

<a id="claude-code"></a><a id="codex"></a>

```bash
vllm-sr connect claude-code --check
vllm-sr connect codex --check
codex --profile vllm-sr
```

- **Claude Code** 写入 `~/.claude/settings.json` 的 `env` 块；`--scope project` 改为写入 `.claude/settings.local.json`。
- **Codex** 得到一个自己的 profile `~/.codex/vllm-sr.config.toml`，只有用 `--profile vllm-sr` 启动时才走 Router。`--app` 则把 Router 设为 Codex 的默认，供 Codex 应用使用。

项目自己的设置可能会覆盖 connect 写入的内容，例如设置了模型的 `.claude/settings.json`，或受信任项目的 `.codex/config.toml`。connect 会就此给出警告；在该目录运行 `vllm-sr connect status` 会列出它们。

**Claude Code 和 Codex 的更多功能：**

- <a id="approve-for-me-reviews"></a>**Approve for me 审查：** Codex 的审批审查可以交给单独的模型。见 [Approve for me 审查](agent-harness-features#approve-for-me-reviews)。
- <a id="codex-memories"></a>**Codex 记忆：** 把写记忆的调用交给一个小型本地模型。见 [Codex 记忆](agent-harness-features#codex-memories)。
- <a id="one-gateway-for-claude-code-and-codex"></a>**一个网关服务两者：** 在同一个 Router 上为每个 harness 各设一个入口。见[一个网关服务 Claude Code 和 Codex](agent-harness-router#one-gateway-for-claude-code-and-codex)。
- **使用它们自己的登录：** 订阅 Claude 的 Claude Code 和使用 ChatGPT 登录的 Codex 可以不用 API 密钥就经过 Router。见[使用 harness 自己的登录](agent-harness-router#use-the-harnesss-own-login)。
- **vSR 插件：** 在 harness 中提供 guard、redact 和 shield，同时由 Router 选择模型。见 [vSR 插件](agent-harness-features#the-vsr-plugin)，包括 <a id="tool-timing-in-the-run-view"></a>[运行视图中的工具耗时](agent-harness-features#tool-timing-in-the-run-view)和 <a id="rules-of-your-own-for-guard-and-redact"></a>[为 guard 和 redact 自定义规则](agent-harness-features#rules-of-your-own-for-guard-and-redact)。
- **在两者之间交接任务：** `--delegate` 让两个客户端互相交接任务。见[在 Claude Code 和 Codex 之间交接任务](agent-harness-features#hand-work-between-claude-code-and-codex)。

## Pi {#pi}

```bash
vllm-sr connect pi --check
pi --provider vllm-sr --model vllm-sr/auto
```

connect 在 Pi 的 `models.json`（位于 `~/.pi/agent`）中添加一个 `vllm-sr` provider，与你已有的 provider 并列。它不会成为 Pi 的默认：像上面那样指定 provider，或用 `/model` 选择。Pi 每次都从 `VLLM_SR_API_KEY` 读取密钥；如果 Pi 在 `auth.json` 里为 `vllm-sr` 存了自己的密钥，那个密钥会优先，所以只要它存在，connect 就拒绝接入。

## OpenCode {#opencode}

```bash
vllm-sr connect opencode --check
opencode
```

connect 在 `opencode.json`（位于 `~/.config/opencode`）中添加一个 `vllm-sr` provider，并把 `vllm-sr/auto` 设为默认模型。项目中设置了 `model` 的 `opencode.json` 会在该项目里优先生效，connect 会提示这一点。

## OpenClaw {#openclaw}

```bash
vllm-sr connect openclaw --check
openclaw gateway restart
```

connect 在 `openclaw.json`（位于 `~/.openclaw`）中添加一个 `vllm-sr` provider，并设为默认模型。OpenClaw 的 gateway 重启后才会加载这个 provider。文件中保存的是 `${VLLM_SR_API_KEY}`，而不是密钥本身。

## DeepSeek Harness {#deepseek-harness}

```bash
dsh web    # 先运行一次，让 dsh 创建 web profile
vllm-sr connect deepseek-harness --check
dsh web
```

connect 把 `vllm-sr` provider 写入 `web` profile 的补丁文件 `~/.dsh/profiles/web/cordis.patch.yml`。使用 `--profile headless` 可接入 `dsh headless`。

即使连接公开入口，dsh 也需要密钥。如果未设置 `VLLM_SR_API_KEY`，connect 会为该入口打印带占位值的启动命令，例如 `VLLM_SR_API_KEY=vllm-sr-no-key dsh web`。如果入口需要鉴权，请在运行 connect 前将该入口的密钥导出为 `VLLM_SR_API_KEY`，并在启动 dsh 时保留该环境变量。

## Antigravity {#antigravity}

```bash
vllm-sr connect antigravity --check
agy
```

connect 在 `~/.gemini/config/config.json` 中打开 Antigravity 的网关模式，这样 `agy`、Antigravity 应用及其 IDE 扩展都会把每次模型调用发给 Router，无需登录 Google。它还会添加一个 hook，关闭依赖 Google 搜索的 `search_web`。使用明文 `http://` 时，Router 必须在回环地址上；远程 Router 请使用 HTTPS。

## VS Code 和 Copilot CLI {#vs-code-and-copilot-cli}

<a id="vs-code"></a><a id="copilot-cli"></a>

这两者需要手动接入，处于 **Preview** 阶段：

- **VS Code：** [vLLM-SR 扩展](https://github.com/vllm-project/semantic-router/tree/main/src/agent-harness/vscode)把 Router 的入口放进聊天模型选择器。把 `vllm-sr.gatewayUrl` 设为 Router 的地址。
- **Copilot CLI：** 在 `~/.copilot/providers.json` 中把 Router 添加为自带密钥的 provider，然后运行 `copilot --model vllm-sr/auto`。见[手动设置](agent-harness-connect#settings-by-hand)。

## 故障排查 {#troubleshooting}

| 你看到的情况 | 解决方法 |
| --- | --- |
| `401 invalid_api_key` | 把所选入口当前的密钥导出为 `VLLM_SR_API_KEY`，再运行一次 connect。`vllm-sr connect status` 会说明网关是否接受这个密钥。 |
| "Connection refused"，或 Codex 一直显示 "Reconnecting" | 启动 Router（`vllm-sr serve`），或用正确的 `--config`、`--base-url` 重新接入。 |
| `404 model_not_found` | harness 请求了 Router 没有发布的模型，常见原因是项目自己的设置。见 [harness 自行选择的模型名](agent-harness-router#model-names-the-harness-picks-itself)。 |
| "Prompt is too long"，或 `context_length_exceeded` | 配方的模型变化后重新运行 connect，或传入 `--context-window`。 |
| `vllm-sr connect` 拒绝写入 | 某个决策没有能应答的模型。在 Dashboard 中为它绑定模型并激活。 |

[完整的故障排查表](agent-harness-connect#troubleshooting)还涵盖用命令获取密钥、登录和花费预算等情况。

## 下一步 {#next}

- [Agent harness 的 Router 设置](agent-harness-router)：会话、上限、超时，以及使用 harness 自己的登录。
- [Codex 和 Claude Code 功能](agent-harness-features)：审查、记忆、任务交接和 vSR 插件。
- [Agent harness 支持](agent-harness-support)：每个 harness 如何被检查。
- [快速开始：Engine 模式](../model-runtime/get-started/quickstart.md)：单独运行一个决策模型。
