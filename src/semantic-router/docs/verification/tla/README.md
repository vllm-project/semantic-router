# 隐式状态机清单与 TLA+ 验证

本目录把 `src/semantic-router` 中“没有显式写成状态机、但实际按状态迁移运行”的逻辑
整理成清单，并用 Leslie Lamport 的 TLA+ / TLC 对其中并发与生命周期风险最高的几台
状态机做穷举模型检查。模型检查确认了两处真实逻辑漏洞：outlier 摘除修复随本 PR，
熔断器的 late-success 修复已拆到独立 PR（#8245）并补充回归测试。

## 1. 方法

1. 用状态枚举、`sync.Once`、租约、窗口、`phase/state/status` 字段、CAS 循环等特征
   扫描全部 Go 包，得到候选状态机。
2. 逐文件阅读转移逻辑，记录状态集合、触发事件、关键不变量。
3. 对并发/租约/窗口类状态机写 TLA+ 模型；模型忠实保留代码里的字段和判断顺序，
   而不是写一个“理想协议”。
4. 用 TLC 穷举有界状态空间。先让模型复现已发布代码的行为（`-buggy.cfg`），
   再让同一模型带上修复常量（`-fixed.cfg`）验证不变量成立。
5. 对确认的漏洞修改 Go 代码，补回归测试，重跑 `go test` 与 TLC。

工具版本：`tla2tools.jar` 2026.12.06.053005（TLC）。运行方式见第 5 节。

## 2. 隐式状态机清单

| # | 位置 | 隐式状态 | 触发/转移 | 关键不变量 | 验证 |
|---|------|----------|-----------|------------|------|
| 1 | `pkg/fallback/circuit_breaker.go` | `closed / open / half_open` | `Allow`、`RecordSuccess`、`RecordFailure`、冷却到期 | 打开后只能由半开探针关闭；并发探针 ≤ `HalfOpenProbes` | **TLA+，发现并修复 late-success 漏洞** |
| 2 | `pkg/upstream/outlier.go` | 在轮换 / 已摘除；`backoff` 档位 | 连续 5xx、成功率扫描、定时解除 | 摘除比例 ≤ `max_ejection_percent`；首次摘除不受 cap 限制 | **TLA+，发现并修复“永不摘除”漏洞** |
| 3 | `pkg/upstream/health.go` | `pending / healthy / failed` | 主动探针成功/失败、阈值累计 | 失败阈值与恢复阈值；首次检查前不进入轮换 | 人工审计 + 既有测试 |
| 4 | `pkg/upstream/breaker.go` | `active / waiting / retries` | `acquire`、`release`、context 取消、重试预算 | 不超 `MaxRequests/MaxPendingRequests/MaxRetries`；排队槽位不泄漏 | 人工审计 |
| 5 | `pkg/cache/response_cache_service.go` | 无 flight / leader / follower；open / expired | `LookupExactCoalesced`、`StoreExact`、`ReleaseLease`、定时过期 | 每 key 至多一个 leader；`done` 只关闭一次；旧租约不能结束新 flight | **TLA+，无违规** |
| 6 | `pkg/cache/exact_l1.go` | 存在 / 过期 / 被淘汰 | `get`、`put`、容量淘汰 | TTL、`MaxAge`、容量上限 | 人工审计 |
| 7 | `pkg/cache/hybrid_cache_reclaim.go` | 未启动 / 运行 / 已停止 | ticker、`Close` | 回收协程先退出再释放内存，无 use-after-close | 人工审计 |
| 8 | `pkg/spendbudget/ledger.go` | 预留 / 结算 / 窗口滚动 / 空闲过期 | `Reserve`、`Settle`、`Release`、窗口边界 | `reserved` = 活跃 hold 估计值之和；不超额预留；hold 只结算一次 | **TLA+，无违规** |
| 9 | `pkg/looper/workflows_state_store.go` | 未声明 / 已声明 / 租约过期 / 已提交 | `Put`、`Claim`、`Renew`、`Replace`、`Commit`、`Release` | 同一 state 单写者；过期租约后旧 token 被 fence；CAS 不丢更新 | **TLA+，无违规** |
| 10 | `pkg/sessiontools/store_memory.go`、`store_redis.go` | 不存在 / 活跃 / 过期 | `Load`、`CompareAndSwap`、`Delete`、过期清理 | revision 永不复用；过期重建的 ABA 安全 | 人工审计（代码已按此加固） |
| 11 | `pkg/inflight/tracker.go` | 进行中 / 结束 / 超龄驱逐 | `Begin`、`End`、`Get` | token 单调不复用；漏 `End` 可自愈 | 人工审计 |
| 12 | `pkg/ratelimit/local_provider.go` | 窗口内 bucket / 已剪枝 | `Check`、`Report`、`refund`、`pruneExpired` | 拒绝请求退还已消耗额度；剪枝不丢活跃窗口 | 人工审计 |
| 13 | `pkg/ratelimit/chain.go` | allow / deny / provider error | `Check`、`Report` | 任一 provider deny 即拒绝；默认 fail-closed | 人工审计 |
| 14 | `pkg/configsnapshot/manager.go` | `preparing / active / failed / superseded` | `Install`、`Update`、`Activate` | 更新串行；旧快照 drain；superseded 不激活 | 人工审计 |
| 15 | `pkg/retention/contract.go` | `not_requested / translated / acknowledged / observed / unsupported / failed` | `Resolve` | 不把“已确认”伪报为“已执行”；状态迁移合法 | 人工审计 |
| 16 | `pkg/modeldownload/revision_upgrade.go` | 校验 / 归档 / 回滚 | 下载完成、校验失败 | 校验失败恢复被归档文件 | 人工审计 |
| 17 | `pkg/sessiontelemetry/{last_model,transition,router_memory}.go` | 存在 / 过期 / 被近似 LRU 驱逐 | Record / Get / TTL | 会话数与每会话事件数有界 | 人工审计 |
| 18 | `pkg/routerreplay/recorder.go` + `recorder_outcome_reservation.go` | reserved / scheduled / finished / closed | `TryReserveOutcome`、`Scheduled`、`Finish`、`Close` | 每 reservation 至多 2 个事件；drain 等待 writer | 人工审计 |
| 19 | `pkg/modelruntime/executor.go` | `TaskStatus` | 提交 / 执行 / 完成 | 状态单调 | 人工审计 |
| 20 | `pkg/modelservice/replica_pool.go` | ready / backoff / ejected / timeout-streak | `readyWorkers`、观测、扫描 | 摘除不空池；超时退避递增 | 人工审计 |
| 21 | `pkg/routing/graph/*` | step / loop / parallel / respond；`Round` | 图执行 | 循环有界；并行分支 fork 隔离 | 人工审计 |
| 22 | `pkg/decision/engine.go`、`rule_evaluation.go` | `evaluationState`、`RuleState` | 规则求值 | 求值顺序与短路一致 | 人工审计 |
| 23 | `pkg/startupstatus/status.go` | 启动中各阶段 / ready / failed | 启动推进 | 状态单调、失败可见 | 人工审计 |
| 24 | `pkg/extproc/server_lifecycle.go` | serving / resources 两个 phase | 启动、关闭 | 关闭顺序正确 | 人工审计 |
| 25 | `pkg/fallback/orchestrator.go` | attempt / fallback / commit | `Evaluate`、`SelectNextCandidateIndex` | 不重复访问模型；已提交响应不回退 | 人工审计 |

> 说明：第 3、4、6、7、10–25 项是人工审计 + 既有测试的结论，不是形式化证明；
> 第 1、2、5、8、9 项有本目录的 TLA+ 模型和 TLC 结果。

## 3. TLA+ 模型

| 模型 | 建模对象 | 不变量 | 结果 |
|------|----------|--------|------|
| `specs/CircuitBreaker.tla` | 单 backend 熔断器，并发 attempt | `ClosedImpliesProbe`、`ProbeBound` | `-buggy` 违规；`-fixed` 通过 |
| `specs/OutlierEjection.tla` | 连续 5xx 摘除与比例上限 | `NeverRefuseWhenEmpty`、`CapRespected` | `-buggy` 违规；`-fixed` 通过 |
| `specs/SingleflightLease.tla` | 精确缓存单飞租约 | `ClosedAtMostOnce`、`ActiveIsOpen`、`NoStaleRelease` | 通过 |
| `specs/SpendBudget.tla` | 预算预留/结算/窗口滚动 | `ReservedIsSumOfHolds`、`ReservedWithinAmount`、`SettledDisjoint`、`NoOverAdmission` | 通过 |
| `specs/WorkflowClaim.tla` | 持久化工具状态声明/租约/CAS | `ClaimMatchesValue`、`StaleTokenIsExpired` | 通过 |

TLC 有界参数见各 `*.cfg`（时间上限、attempt 数、entry 数等）。完整日志在
`tlc-output/`。

## 4. 确认并修复的漏洞

### 4.1 熔断器的“迟到成功”会关闭已打开的断路器（修复已拆到独立 PR）

**位置**：`pkg/fallback/circuit_breaker.go`。

**问题**：`RecordSuccess` 无条件把状态置为 `closed`。一个在断路器还是 `closed`
时被 `Allow` 放行的请求，可能在其他请求把连续失败累计到阈值、断路器已经 `open`
之后才成功返回。它的成功会把断路器重新置为 `closed`，于是流量继续打到刚刚越过
失败阈值的 backend。高并发下，熔断器可能永远无法真正拦住故障后端。

TLA+ 反例（`CircuitBreaker-buggy.cfg`）：

```
State 6: cbState = "open", openedEpoch = 1, lastProbeEpoch = 0
State 7: Success -> cbState = "closed", lastProbeEpoch = 0
Error: Invariant ClosedImpliesProbe is violated.
```

**修复**：`open` 状态下忽略成功；只有 `closed` 或 `half_open`（探针在 `Allow`
里已经把状态推进到 `half_open`）的成功才能关闭断路器。

```go
if state.state == StateOpen {
    return
}
```

**回归测试**：`TestBackendCircuitBreakerLateSuccessDoesNotCloseOpenCircuit`。

### 4.2 离群摘除在小集群 + 低比例上限下永不触发

**位置**：`pkg/upstream/outlier.go`。

**问题**：`ejectLocked` 只检查 `100*(ejected+1)/N > MaxEjectionPercent`。
当第一次摘除就超过比例（例如 2 个 endpoint、`max_ejection_percent: 10`），
永远不会有 endpoint 被摘除，离群检测被静默禁用。Envoy 的语义是
“无论比例是多少，至少摘除一个 host”。

TLA+ 反例（`OutlierEjection-buggy.cfg`）：

```
State 3: pending = {1}, ejected = {}
Error: Invariant NeverRefuseWhenEmpty is violated.
```

**修复**：第一次摘除不受比例限制。

```go
if ejected > 0 && 100*float64(ejected+1)/float64(len(c.endpoints)) > float64(spec.MaxEjectionPercent) {
    return
}
```

**回归测试**：`TestOutlierEjectsAtLeastOneEndpointBelowThePercentageCap`。

## 5. 复现

```bash
# TLA+ / TLC（首次会下载 tla2tools.jar；也可用 TLA2TOOLS_JAR 指向已有 jar）
cd src/semantic-router/docs/verification/tla
TLA2TOOLS_JAR=/path/to/tla2tools.jar ./run-tlc.sh

# Go 回归测试
cd src/semantic-router
go test ./pkg/fallback/ -run TestBackendCircuitBreaker -count=1
go test ./pkg/upstream/ -run TestOutlier -count=1
```

`run-tlc.sh` 会断言两个 `-buggy` 配置确实复现不变量违规、其余配置无错误；
任一结果不符合预期都会以非零退出。

## 6. 局限

- TLA+ 模型是代码的抽象：只保留与所验证不变量相关的字段和判断顺序，不建模真实
  时钟、网络分区、存储故障和概率分布。
- TLC 是有界穷举（`MaxTime`、`Ids`、`MaxGen` 等），得到的是有界反例/无违规结论，
  不是无界证明。
- 第 2 节中标注“人工审计”的状态机没有形式化模型，结论来自代码阅读与既有测试。
- 本轮确认并修复 2 个漏洞；其余被建模的状态机未发现反例，不代表对所有输入都已
  证明正确。
