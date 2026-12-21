# 从请求的首 Token 看会话进度

两次闭环执行中的同一条请求，可能排队更短，却因为前几轮较慢而更晚返回首 Token。用 `agentgen.session_impact` 按计划身份配对，保留逐事件诊断。只需要匿名汇总时可直接用[闭环核验](SESSION_AUDIT.md)。

## 一次可以手算的汇合

激活环境后在仓库根目录运行 `python examples/session_impact.py`。[合成例子](../examples/session_impact.py) 让两个并行分支都完成才释放后续调用。结果以微秒记录，下表换算为秒。

| 指标 | 基准 | 候选 | 候选减基准 |
|---|---|---|---|
| 分支 A 完成 | 3 | 11 | +8 |
| 分支 B 完成 | 7 | 5 | −2 |
| 汇合请求就绪 | 7 | 11 | +4 |
| 汇合请求本次 TTFT | 3 | 1 | −2 |
| 汇合请求首 Token 时刻 | 10 | 12 | +2 |
| 最后请求完成 | 13 | 15 | +2 |

## 接入

```python
from agentgen.session_impact import trace_session_run, compare_session_traces

base = trace_session_run(plan, starts_us, base_records, external_key=shared_key)
new = trace_session_run(plan, starts_us, new_records, external_key=shared_key)
view = compare_session_traces(base, new)
report = view.report(threshold_us=1_000_000, slo_us=10_000_000, estimator="linear")
if report["status"] == "ok":
    delayed = [v for v in view.requests
               if v.first_delta_us >= 1_000_000 and v.ttft_delta_us <= 0]
```

`plan`、`starts_us`、`external_key` 与记录格式遵循 [EventTiming 约定](SESSION_AUDIT.md)。两个 trace 可重用，后续到达允许随历史完成而改变。`records`、`requests`、`sessions` 和路径保留原始 ID，适合本机定位，分享时只导出 `report()`，避免直接序列化明细对象。外部执行器负责提供真实的时刻和外生条件摘要。

- 正输出请求按 ID 对齐。`first_delta_us = ready_delta_us + ttft_delta_us`。前项是相对共同时间原点的首 Token 时刻变化，右侧两项分别来自依赖释放和本次请求等待。局部达标包含等于 `slo_us` 的请求。慢、快计数包含恰好达到 `threshold_us` 的变化。
- 会话跨度是会话最晚完成减共同根时刻。回溯实际最晚完成的末端，再沿父完成加边延迟最大的分支向上走。平局按事件 ID 升序，只展示其中一条最长路径。零输出请求可以在这条路径中，不计入 TTFT 分母。
- 对每条固定路径，把候选和基准的节点时长分别相加后相减。固定边延迟在差值中抵消。沿基准最长路径得到跨度差的下界，沿候选最长路径得到上界。相同路径时界限相等。两次路径不同也可能只是平局。这个恒等关系可核对时间记录，不能预测移除某条调用后其他队列如何变化。
- 输入不一致、缺行或时刻违法时抛出 `AgentGenError`。失败、取消、正输出缺首 Token 或整份计划无正输出会得到 `status=unavailable`、空明细和完整诊断。只要一侧不完整，就不筛选幸存者报告收益。
