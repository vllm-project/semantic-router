---
is_mtpe: false
title: 文档指南
description: 文档页面该放在哪里、如何围绕读者的任务来写，以及如何预览、检查、生成和翻译它们。
translation:
  source_commit: "6a387d587e2635de36c7ed5e4c2d513a3ec525a1"
  source_file: "docs/community/documentation.md"
  outdated: false
---

# 文档指南

公开文档在 `website/`。写给要理解或运维系统的读者，而不是记录某次改动怎么实现。

## 放对位置

| 内容 | 位置 |
|---------|----------|
| 概念、使用场景和架构 | `website/docs/overview/` |
| 首次运行、配置、部署和运维 | `website/sidebars.ts` 中对应小节 |
| 信号、投影、决策、算法和插件 | `website/docs/tutorials/` |
| CLI 命令、HTTP API 或 Kubernetes 字段参考 | `website/docs/api/` |
| 贡献者工作流 | `website/docs/community/` 或仓库内权威贡献文档 |

不要为代码已拥有的生成 schema、配置清单或命令再造一份真相源。链到权威参考，或更新它的生成器。

## 按任务写

能力页应按这个顺序回答：

1. 解决什么问题？
2. 读者何时该用它？
3. 最小可用配置或命令是什么？
4. 重要限制、安全含义和依赖是什么？

宁可用一个真实例子，也不要堆几个几乎重复的例子。不要把本地终端记录、一次性测试输出、未限定条件的基准数字或实现记分卡贴进长期用户文档。

标题用句式大小写，代码块标明语言，其他文档页用相对链接。网站图片放在 `website/static/img/`。

## 预览和校验

```bash
cd website
python3 -m pip install -r requirements.txt
npm ci
npm run start
```

提交前：

```bash
cd website
npm test
npm run build:en
```

从仓库根目录运行文档检查，以及与 CI 相同的变更文件路径：

```bash
make docs-content-lint
make check BASE_REF=origin/main
```

构建会把内部断链和失效锚点当作错误。对流程重要的外部链接也要检查，尤其是下载、图表和上游带版本的指南。

## 文档检查 {#docs-lint}

`make docs-content-lint` 检查 `website/docs` 下的每个页面，CI 会在每个 pull request 上运行它。每条结果都会给出页面、行号和规则：

| 规则 | 检查什么 | 如何修复 |
| --- | --- | --- |
| `length` | 页面超过 2,000 词或 350 行时警告；超过 4,000 词或 700 行时失败。词数只计正文，不计代码块。 | 按任务拆分页面，或把参考材料（如很长的选项列表和完整示例）移到参考页并加链接。 |
| `smell:process-talk` | 关于改动如何协调的记录，例如 `READY FOR main`。 | 删除，改为描述产品本身。 |
| `smell:first-person-work` | `we verified`、`I tested` 这类第一人称叙述。 | 直接写出行为或要求。 |
| `smell:timestamped` | `checked at 14:27` 这类工作日志。 | 描述当前行为；日期属于发布说明。 |
| `smell:version-notes` | `This was checked with Codex CLI 0.166.0` 这类逐版本的验证记录。 | 在支持表中统一列出受支持的版本，或交给发布说明。 |
| `smell:pr-history` | 指向 pull request 的链接，以及 `(#1234)` 这样的引用。 | 描述当前行为。只有读者需要了解进展时才链接 issue。 |
| `smell:test-names` | 用户文档中出现内部测试名，例如 Go 测试函数。 | 描述测试保证的行为；贡献者步骤放到“贡献”部分。 |
| `smell:source-commit` | 单次运行的凭据，例如某次冒烟测试的源码提交和摘要。 | 把证据留在产生它的测试或 fixture 里。 |
| `frontmatter:title`、`frontmatter:description` | frontmatter 中缺少 `title` 或 `description` 的页面。 | 两者都加上：页面显示的标题，以及一句用于搜索结果和链接预览的描述。 |
| `headings` | 多于一个 H1，或标题跳级（如从 H2 直接到 H4）。 | 只保留一个 H1 作为标题，并逐级递减。 |
| `orphan` | 没有任何侧边栏列出的页面。 | 把它加入 `website/sidebars.ts`，或删除它并添加重定向。 |
| `link` | 指向不存在的页面或锚点的链接，来源可以是文档页面，也可以是引用 `https://vllm-sr.ai/docs/` 的代码。 | 修正链接。移动或删除页面时，把旧路径加入 `website/docusaurus.config.ts` 的 `movedDocs`；重命名被其他页面引用的标题时，用 `{#old-anchor}` 保留旧锚点。 |
| `duplicate-title` | 警告：两个页面标题相同。 | 让每个标题说清楚它的页面是做什么的。 |

`tools/docs/docs_lint.yaml` 保存阈值和匹配模式，以及某条规则不适用的页面，例如发布说明、设计提案和生成的参考文档。`tools/docs/docs_lint_allowlist.yaml` 列出留待后续处理的结果，每条都写明原因和负责修复的 issue。请修复页面，而不是新增条目：CI 会拒绝 main 中没有的条目；一旦某条目不再对应任何结果，在删除它之前检查都会失败。

## 生成参考

源文件变更应同时提交对应的生成产物。检查命令会重新计算预期内容并与已提交的文件比较，发现过期即失败，不会改写文件；网站构建也不会自动修复过期参考。

| 参考 | 权威源 | 重新生成 | 检查 |
| --- | --- | --- | --- |
| Model Hub 与内置 catalog | `config/catalog/` 和内置 recipe bundles | `make model-catalog-generate` | `make model-catalog-generated-check` |
| [CLI 命令](../api/cli) | `src/vllm-sr/cli/` 中注册的 Click 命令 | `make docs-cli` | `make docs-cli-check` |
| 配置目录 | `config/fragments/` 与能力指南的 **Overview** | `make docs-config` | `make docs-config-check` |
| OpenAPI 与端点索引 | Go API 路由目录与配置 schema | `make api-docs-generate` | `make api-docs-check` |
| Operator 字段参考 | Operator Go API 类型及注释 | `make docs-crd` | `make docs-crd-check` |
| 公开运维 skill | `tools/agent/skills/vllm-sr-agent-operations/` | `make agent-skill-sync` | `make agent-skill-check` |
| GitHub 社区统计 | 生成器、身份信息与带日期的 GitHub 快照 | 在 `website/` 运行 `npm run contributors:rank` / `npm run committers:activity` | `make docs-community-check` |

`make docs-generated-check` 检查 catalog、CLI 参考、配置目录与公开 skill，无需构建 router。每次 PR 和 main 校验都执行该检查，包括只改源文件或文档的情况。`npm run build` 和 `npm test` 也会先执行这些参考检查。它们需要 Python 3.10 或更新版本以及 `website/requirements.txt` 中的依赖；可通过 `VLLM_SR_DOCS_PYTHON` 指定 Python 解释器。

`make generated-contract-check` 还会检查配置 schema、OpenAPI 与 Operator 参考，使用常规的 Go 构建前置条件。`make generated-contract-generate` 按依赖顺序刷新这些公开参考。应修改源文件或生成器，不要手改生成块。

社区统计是外部动态数据的带日期快照。离线检查同时验证生成源和生成内容的摘要，不与持续变化的 GitHub 活跃度比较。修改生成器或身份信息后必须成功刷新；网络失败不能静默复用源文件已过期的快照。

常规开发、构建和部署命令直接使用已提交的社区快照；仅通过上表中的显式命令刷新。

网站在构建时导入模型 catalog。重新生成并提交后，还需要成功发布生产网站。排查网站过期时，可将线上 `/model-catalog/catalog.json` 与目标版本的 `website/static/model-catalog/catalog.json` 比较；Git 内文件一致并不代表该版本已经上线。

## 本地化

英文源页在 `website/docs/`。中文译文在：

```text
website/i18n/zh-Hans/docusaurus-plugin-content-docs/current/
```

译文路径要和英文源路径对齐。若同一 pull request 无法更新译文，就删掉当前版 override，让 Docusaurus 提供当前英文页。历史 `version-v*` 译文保持不动。`make docs-check-translations` 把这种回退当作覆盖信息，但仍会因过期或无效 override 失败。

新增语言时，把它加到 `website/docusaurus.config.ts`，用 `npm run write-translations -- --locale <locale>` 生成语言目录，并校验该语言构建。
