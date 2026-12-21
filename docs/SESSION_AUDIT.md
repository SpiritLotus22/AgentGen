# 比较外部执行器的闭环会话

[SessionDriver](BEHAVIOR.md) 决定下一批事件何时可执行。`agentgen.session_audit` 在运行结束后，独立按执行图检查每个事件，并比较从同一份 [SessionPlan](SESSION_PANEL.md) 起步的两次运行。它适用于执行时间会改变后续到达的会话。独立请求的 Artifact 日志格式见 [RESULTS.md](RESULTS.md)。

## 离线示例

在仓库根目录激活已安装的环境，运行 `python examples/session_audit.py`。[示例](../examples/session_audit.py) 使用 64 个合成会话、224 条请求和两份合成时钟。每组都有 45 条请求的首 Token 晚 2 秒，两组恰好影响不同的请求。两组 TTFT P90 均为 2.5 秒，差为零。按请求配对后，45 条慢了 2 秒，45 条快了 2 秒，134 条不变。去掉一个首 Token 记录后，比较返回 `unavailable`。

## 对接执行器

```python
from agentgen.session_audit import EventTiming, audit_session_run, compare_session_runs

# 由外部执行器逐事件记录。所有时间共用同一原点，单位为整数微秒。
record = EventTiming("call-1", "completed", ready_us=0,
                     finish_us=1_800_000, first_token_us=750_000)

# baseline 和 candidate 都必须覆盖 plan 中所有事件。记录允许乱序。
a = audit_session_run(plan, starts_us, baseline, external_key=shared_key)
b = audit_session_run(plan, starts_us, candidate, external_key=shared_key)
result = compare_session_runs(a, b, threshold_us=1_000_000, estimator="linear")
```

- `starts_us` 按会话顺序给出根时钟。`ready_us` 是依赖满足时刻，包含在 TTFT 起点内的排队时间不能被抹去。多父节点取所有父节点完成加各自边延迟的最大值。完成的工具等待必须等于计划值。
- `external_key` 由调用方为计划之外的共同条件生成，例如候选集合、服务倍率、初始缓存和版本的规范摘要。策略名、结果和由先前完成时间决定的后继到达不放在其中。接口无法验证调用方是否如实填写。`input_key` 还覆盖计划、根时钟、行为与页身份。换序时必须同步调整根时钟。`measurement_key` 另外覆盖实际记录。
- 只传入 `compile_sessions` 或按其规则生成的有效计划。`audit_session_run` 校验事件 ID、依赖、时序与结果，不替代源数据验证。对计划不一致、非法时间和重复记录抛出 `AgentGenError`。缺行也抛出该异常，状态是 `unavailable`。显式给出 `failed` 或 `cancelled` 时，后代必须为 `not_executed` 且不带时间，独立分支继续记录。计划零输出和工具均不允许填写首 Token。
- `report()` 返回聚合计数。出现失败、被阻断事件或正输出完成但缺少首 Token 的请求时，两类分位数都不可用。计划全为零输出时保留完整会话跨度，TTFT 对比仍不可用。直接持有的审计对象保留逐项耗时，分享时只导出报告并注明数据与时钟来源。
- `effects` 统一按候选减基准。`ttft_p90_delta_us` 是两个分布各自的 P90 之差。`paired_ttft_delta` 先按请求求差再算分位数。`paired_session_delta` 比较根时钟到最后完成的整个会话跨度。`slower` 和 `faster` 含恰好达到阈值的请求。分位数默认取经验逆 CDF 的整数秩，`linear` 按 (n−1)p 插值，差值在舍入前计算。统计推断所需的时钟重复和分组由实验方负责。
