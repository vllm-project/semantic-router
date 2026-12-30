---
title: 多因子选择
description: multi_factor 根据质量、延迟、成本和负载选择一个候选。
is_mtpe: false
translation:
  source_commit: "9562fd866077bf5f82142a31c03fddf0f63182cc"
  source_file: "docs/tutorials/algorithm/selection/multi-factor.md"
  outdated: false
---

# 多因子选择

## 概览

`multi_factor` 根据质量、延迟、成本和负载选择一个候选。硬资格规则先运行；幸存候选再用加权或字典序目标比较。

| 因素 | 来源 | 方向 |
| --- | --- | --- |
| 质量 | 版本化 Overall、能力或运维人员索引 | 越高越好 |
| 延迟 | 成功响应上观测到的 TTFT 或 TPOT，取所选百分位 | 越低越好 |
| 成本 | 按本次请求 token 预算应用的输入/输出定价 | 越低越好 |
| 负载 | 该 Router 进程中当前进行中的请求 | 越低越好 |

质量按候选的确切推理 effort 解析。绝不会借用不同 effort 的分数。覆盖率不属于目标；当最终目标值和智能分数都相同时，以更高的覆盖率作为确定性的平局决胜依据。

设置 `latency_metric: ttft` 优先缩短首字等待时间，设置 `tpot` 优先提高开始生成后的输出速度。省略此设置时，保留原有的 TPOT 优先、缺失时使用 TTFT 的行为。

- **不做替代。** 无论哪种设置，缺失的观测值都保持未知，不会用另一种指标代替。
- **字典序需要完整覆盖。** 只有当前剩余的每个候选都有观测值时，它才比较延迟；否则跳过延迟，继续比较下一个优先级。
- **先收到请求没有优势。** 因此，已测量的模型不会仅因为启动后先收到请求，就排除尚未测量的候选。

### Runtime metrics 中的 PD 池

启用 `runtime_metrics` 时，成功观测中缺失的模型，或既没有健康 regular 副本、也没有完整健康
prefill/decode 池的模型，会被排除。完整且健康的一对 Prefill 和 Decode worker 会让模型保持可用，
但不会提供 regular 副本负载值；当这样的池参与选择时，本次决策会停用负载排序，因为它的负载未知。
`/workers` 的健康状态不包含熔断器可用性、引擎队列长度、KV 占用率或 token 吞吐，因此不能从该观测中推断这些信息。

## 解决什么问题？

模型池里常常同时有更强、更便宜和更快的模型。该选择器让资格保持显式，并把这种权衡变成一条可审计的决策策略。

## 何时使用

当决策至少有两个候选模型，并且必须优化质量/延迟/成本/负载权衡时，使用 `multi_factor`。当顺序本身就是策略时使用 `static`；当延迟是唯一选择信号时，只按延迟为 `multi_factor` 加权，见[按延迟选择](./latency-aware)。

## 配置

### 均衡

默认的 `weighted` 策略对幸存池中每个可用因素做 min-max 归一化，并计算：

$$
S(m)=w_Q\hat Q(m)+w_T(1-\hat T(m))+w_C(1-\hat C(m))+w_L(1-\hat L(m))
$$

```yaml
algorithm:
  type: multi_factor
  multi_factor:
    objective:
      strategy: weighted
    quality:
      index: vllm-sr/coding@1.0.0
      on_missing: exclude
      min_coverage: 1.0
    weights:
      quality: 0.4
      latency: 0.2
      cost: 0.2
      load: 0.2
```

权重归一化后和为一。如果每个配置权重都是零，选择器会恢复为等权。

### 准确率优先

`lexicographic` 按顺序应用优先级。每个阶段保留落在最佳观测值所声明相对容差内的候选，再把该带传给下一阶段。

延迟阶段要求当前候选全部具有观测值。这不会放宽质量资格或成本限制；缺少质量和成本证据时仍遵循各自原有的规则。

只有通过全部优先级筛选的候选才能参与后续自适应、会话防护和派发。这些步骤不能重新引入被先前质量或成本容差排除的模型。记录的分数仍可包含已排除模型，用于解释选择结果。

Preview 通过 `selection_trace` 返回字典序选择过程，Dashboard 的 **Requests** 页面所显示的请求记录在 `route_diagnostics.selection_trace` 中保存同样的结构：

- 执行到和跳过的阶段，以及测量覆盖率和可用值；
- 淘汰原因，以及最终保留的候选。

未知值保持缺失，真实零值保留为零。trace 展示的是 Router Learning 之前基础选择器的候选；实际选中的模型单独报告。

:::note
实时测量可能在 Preview 之后变化，因此 trace 解释的是当时的观测，并不保证之后的路由。
:::

```yaml
algorithm:
  type: multi_factor
  multi_factor:
    objective:
      strategy: lexicographic
      priorities:
        - {factor: quality, tolerance: 0.03}
        - {factor: cost, tolerance: 0.05}
        - {factor: latency, tolerance: 0.05}
    quality:
      index: vllm-sr/intelligence@1.0.0
      on_missing: exclude
      min_coverage: 1.0
```

这会保留质量分数在最佳值 3% 以内的模型，然后在该带内选择更便宜、更快的候选。

### 成本优先并设质量下限

```yaml
algorithm:
  type: multi_factor
  multi_factor:
    quality:
      index: vllm-sr/intelligence@1.0.0
      on_missing: exclude
      min_coverage: 1.0
      min_score: 65
    objective:
      strategy: lexicographic
      priorities:
        - {factor: cost, tolerance: 0.05}
        - {factor: quality, tolerance: 0.03}
        - {factor: latency, tolerance: 0.05}
```

质量下限会在优化前排除低于 65 的模型。目标随后保留成本估计在最便宜值 5% 以内的模型，并在该成本带内选择最佳质量。

`weights` 不能与字典序目标组合。一个优先级因素只能出现一次。

## 质量资格与缺失数据

```yaml
quality:
  index: acme/clinical-quality@1.0.0
  on_missing: exclude
  min_coverage: 0.5
  min_score: 60
```

- `index` 选择版本化的内置或运维人员索引。
- `min_coverage` 在索引自身的缺失数据策略之后应用。它可以让路由比索引定义更严格。
- `min_score` 是索引声明量表上的硬下限，并要求 `on_missing: exclude`。
- `exclude` 会移除没有合格的精确 effort 证据的候选。
- `disable_quality` 保留池，但一个缺失候选会禁用整次比较的质量。它从不为单个模型改权重。
- 选择诊断会报告所选候选的智能分数和覆盖率，或将智能证据标记为不可用；缺失的证据不会显示为零。

内置层级见 [Open Intelligence Index](../../../benchmarking/open-intelligence-index)，运维人员定义的证据见 [Custom evaluations](../../../benchmarking/custom-evaluations)。

## 成本与 SLO {#cost-and-slos}

| 成本部分 | 来源 |
| --- | --- |
| 输入 | 请求在路由前的 token 估计 |
| 输出 | 后端收到的输出上限：有设置时，为应用决策的 `request_params` 之后调用方的 `max_tokens` 或 `max_completion_tokens` |
| 两者都不知道 | 配置的每百万 token 费率 |

同一请求组合同时用于成本因素、`max_cost_per_1m` 和 `cheapest` 回退。没有费率的候选对这三者都没有成本，但未设置 `pricing` 的 Model 可能带有目录中的[标价](../../../installation/catalog-backed-models#list-prices)，三者会像读取其他费率一样读取它。

```yaml
multi_factor:
  slo:
    max_tpot_ms: 200
    max_ttft_ms: 800
    max_cost_per_1m: 5.0
    max_inflight: 50
  latency_percentile: 95
  on_no_candidates: cheapest
```

仅当对应观测可用时，才强制 SLO 上限。如果每个候选都被排除，`on_no_candidates` 选择：

- `cheapest` 或 `first`；
- `fail`，一种严格策略：Router 返回 HTTP 503，绝不会替换成第一个配置的候选。Eval 干跑会对同一请求把选择报告为不可用。

## 缓存亲和性 {#cache-affinity}

提供方的提示缓存属于某一个模型，所以在对话中途切换模型会重新计算整个上下文。在持续的对话中（后续轮次、携带的历史、`previous_response_id` 或 `prompt_cache_key`），加权目标会给为会话之前轮次提供服务的候选加上一个有界的奖励：

- **平局决胜因素。** 它随缓存可复用的请求比例增长，但绝不会压过明显的质量、成本或 SLO 差异。
- **字典序保持不变。** 奖励只在最后一个区间内生效。

## 候选估计 {#candidate-estimates}

`estimates` 针对 SLO 上限内的每个候选，询问决策模型它答对这个请求的可能性有多大、回答会有多长。设计见 [CONCUR 策略路由](../../../proposals/concur-strategy-routing)。

- **`observe`**：只记录估计，选择结果、分数和目标阶段都不变。
- **`apply`**（实验性）：目标用估计来选择。由于这些估计是决策模型自己给出、未经校准的回答，Router 会在加载时记录一条警告。

```yaml
multi_factor:
  estimates:
    mode: observe
    # deployment: estimator   # 默认使用决策模型
    # timeout_ms: 1000
```

决策模型对每个候选回答两个零样本预设：

| 预设 | 类型 | 记录为 |
| --- | --- | --- |
| `candidate_success` | 是/否 | `success_probability`，即回答“是”的概率 |
| `output_length` | 四个区间选一 | `expected_output_tokens`，每个区间的概率记录在 `output_length_probabilities` 中 |

- **精确到候选。** 每个候选是一个独立状态，由模型、描述、adapter 和推理设置描述，因此同一模型的两个推理 effort 会分别估计。所有状态在一次调用中完成。
- **预期输出 token。** 四个区间分别代表 128、640、2,560 和 8,192 个 token。每个值先截断到候选的输出容量（后端收到的输出上限、提供方渲染的预算和模型的 `max_output_tokens` 三者中的最小值），再按概率加权。输出上限是应用决策的 `request_params` 之后调用方的 `max_tokens` 或 `max_completion_tokens`，所以 `max_tokens_limit` 会限制它，实时选择和 Preview 都是如此。该容量记录为 `output_capacity`，离线评估可以据此为其他区间代表值重新计算预期 token 和成本。
- **估计成本。** 请求的输入 token 加上预期输出 token，按模型配置的费率计算。没有费率的模型没有估计成本。
- **未校准。** `success_probability` 是模型自己的回答，`calibrated` 保持为 `false`。

`timeout_ms` 限制整次调用，所以带估计的决策最多会多等这么久。在 `observe` 模式下，估计在选择完成后才询问，因此不会改变选择所读的负载和延迟信号。在 `apply` 模式下，估计先询问，目标在回答到达后再读取这些信号。回答超时的候选记录为 `deadline_exceeded`，模型无法回答的候选记录为 `unavailable` 并附上原因。两者都不会让请求失败。

估计保存在 `route_diagnostics.selection_trace.estimates` 中，并由 Preview 返回，与字典序目标的各阶段并列。加权或 utility 目标记录的 trace 只包含估计。回答估计的部署必须能回答是/否题和选择题。

### 用估计来选择 {#choosing-with-the-estimates}

在 `apply` 模式下，估计只替换目标比较的两个值，其他不变：

| 因素 | 不用估计 | 应用估计后 |
| --- | --- | --- |
| 质量 | 目录索引分数 | `success_probability` |
| 成本 | 按成本预测套用配置费率 | `estimated_cost` |
| 延迟、负载 | 实时信号 | 实时信号 |

- **资格不变**，下面的估计成本上限除外。SLO 上限、质量下限（`quality.min_score`）和 `quality.on_missing: exclude` 仍按目录索引决定哪些候选参与。
- **目标的含义不变。** `weighted` 在池内对估计值做归一化，`lexicographic` 按优先级顺序比较它们。
- **有两个设置只读估计**，没有 `estimates` 时会在加载时被拒绝：
  - `objective.strategy: utility` 配合 `objective.value_per_success`；
  - `slo.max_estimated_cost`。

```yaml
multi_factor:
  objective:
    strategy: utility
    value_per_success: 0.01   # 一次正确回答的价值，以定价币种计
  slo:
    max_estimated_cost: 0.002
  estimates:
    mode: apply
```

**Utility** 选择 `value_per_success * success_probability - estimated_cost` 最高的候选，这是 CONCUR 在准确率和成本之间权衡的规则。它比较原始值，因此一个候选的 utility 与池中还有哪些候选无关。没有应用估计时，utility 目标像 `weighted` 一样按 `weights` 比较。缓存亲和性不作用于它。

### 与 Admit（runtime_metrics）组合

`runtime_metrics` 与 `estimates` 可在同一 `multi_factor` 决策中组合：先 Validity→Admit 去掉不健康或已判定不可行的池（KV/headroom 证据缺失时 Admit 为 Unknown，除非队列过热，否则保留该候选），再对幸存者做 `estimates.apply` + `utility` 排序。候选估计由决策模型部署回答（`estimates.deployment`，默认即路由决策模型）。`weights.kv_pressure` / `headroom` / `queue` / `cache_affinity` 仅为兼容保留，不再参与打分。

```yaml
multi_factor:
  runtime_metrics:
    type: vllm_router
    endpoint: http://fleet-observer:8000
    timeout_millis: 500
    refresh_millis: 1500
    on_error: fail
  objective:
    strategy: utility
    value_per_success: 0.01
  estimates:
    mode: apply
    timeout_ms: 2500
  on_no_candidates: fail
```

有机队压力、仍希望在 Admit 幸存者上使用决策模型估计时，可采用该可选组合。片段默认仍是 `weighted`，见
[`config/fragments/algorithm/selection/multi-factor.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/algorithm/selection/multi-factor.yaml)。
短请求（Demand &lt; 512）跳过 KV/headroom 的 Admit 检查；`QueueHot` 仍可能排除过热池。

### 仅用 utility（决策模型估计）

不配置 `runtime_metrics` 时，不做 Admit，只让决策模型按质量–成本做排序。`estimates.apply` 仍调用决策模型部署得到 `success_probability` / `estimated_cost`；延迟与负载继续用实时信号。

```yaml
multi_factor:
  objective:
    strategy: utility
    value_per_success: 0.01
  estimates:
    mode: apply
    # deployment 默认使用决策模型
    timeout_ms: 2500
  on_no_candidates: fail
```

**估计成本上限**在目标运行前移除 `estimated_cost` 超过上限的候选。配合第一优先级为质量的字典序目标，它会在预算内选出最可能答对的候选。没有候选满足上限时按 `on_no_candidates` 处理：`cheapest` 选估计成本最低的候选，它仍可能超过上限，所以绝不能超出上限的决策应设置 `fail`。

**回退。** 估计值和目录值绝不会在同一个池中混用。只要 SLO 上限内有任何候选缺少可用估计，或者在 utility 或上限场景下缺少估计成本（没有费率的模型），决策就完全按不用估计时的方式选择。此时估计成本上限不生效，`max_cost_per_1m` 仍然生效。

trace 记录基础选择（`base_choice`）、用估计的选择（`estimate_choice`）、估计是否被应用（`applied`），以及未应用时的原因（`fallback_reason`：`estimate_unavailable` 或 `estimated_cost_unavailable`）。在 `observe` 模式下，`estimate_choice` 是目标本会选择的候选，基于与本次选择相同的实时信号，所以切换前可以比较两种模式。之后 Router Learning 和会话策略仍可能在合格候选中另作选择。

## 参数

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `objective.strategy` | `weighted` | `weighted`、`lexicographic` 或 `utility`（需要 `estimates`） |
| `objective.value_per_success` | — | 仅用于 utility：一次正确回答的价值，以定价币种计 |
| `objective.priorities[].factor` | — | `quality`、`latency`、`cost` 或 `load` |
| `objective.priorities[].tolerance` | `0` | 相对最佳值的带，范围 0 到 1 |
| `quality.index` | 目录默认值 | 版本化质量索引 |
| `quality.on_missing` | 显式时为 `exclude` | `exclude` 或池范围的 `disable_quality` |
| `quality.min_coverage` | 索引策略 | 允许的最低证据覆盖率，范围 0 到 1 |
| `quality.min_score` | 关闭 | 索引量表上的硬质量下限 |
| `weights.*` | `0.25` | 均衡的质量、延迟、成本和负载权重 |
| `latency_percentile` | `95` | 观测延迟百分位，范围 1 到 100 |
| `latency_metric` | TPOT，其次 TTFT | 统一使用 `ttft` 或 `tpot` 比较候选 |
| `on_no_candidates` | `cheapest` | `cheapest`、`first` 或 `fail` |
| `slo.max_estimated_cost` | 关闭 | 应用估计时，请求估计成本的上限 |
| `estimates.mode` | 关闭 | `observe` 记录候选估计；`apply`（实验性）用估计来选择 |
| `estimates.deployment` | 决策模型 | 回答估计的部署 |
| `estimates.timeout_ms` | `1000`，或 `systemone` 部署自己的值 | 估计调用的时限，最多 `60000` |

延迟和负载观测是每个 Router 进程本地的。因此副本可能做出不同选择。需要集群级容量时，使用共享遥测或基础设施路由器。

完整片段见：
[`config/fragments/algorithm/selection/multi-factor.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/algorithm/selection/multi-factor.yaml)。
