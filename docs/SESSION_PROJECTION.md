# 在全量回放里观察选中的会话

用较小样本估计全量 P90 时，抽样会改变参与统计的请求。只回放样本还会移除其他会话，改变排队、缓存和后继请求的释放时间。`project_sessions` 让这两个因素可以分开测量。

## 可执行示例

从仓库根目录运行 `python examples/projection.py`。示例用 64 条合成 Session 抽取 32 条，独立打乱全量执行顺序。每条 LLM 请求固定服务 0.5 秒且并行数不限。程序逐请求比对两次实际推进的起止时刻，输出事件计数和位置摘要。没有资源竞争时，移除其他会话应得到相同的时刻。接入有排队或共享缓存的消费者后，差异是待测结果。

## 在 Python 消费者里用

已按[会话行为契约](BEHAVIOR.md)编译 `plan`，并按原顺序为每个会话给定非负整数微秒 `starts_us`。也可由 [choose_panel](SESSION_PANEL.md) 选出满足输入约束的 `panel`。

```python
from agentgen.api import SessionDriver
from agentgen.session_panel import select_sessions
from agentgen.session_projection import project_sessions

panel = select_sessions(plan, seed=7001, count=32)
full = SessionDriver(plan, starts_us)
view = project_sessions(plan, panel, starts_us)
solo = view.driver()
print(view.report())
```

全量运行时所有会话参与竞争。消费者把每个测量按 `full.events` 的下标保存。拿到 `ttft_by_event` 后调用 `view.values(ttft_by_event, scope="positive_output")`，只保留样本内有输出的请求，再按同一分位数定义重新计算 P90。使用前先单独检查失败、取消、零输出和未执行计数。缺下标会抛出 `AgentGenError` 并给出 `unavailable` 和缺失数。调用方负责核实测量所属的运行和单位，以及值是否有效。

| 范围 | 分母 |
| --- | --- |
| `events` | 选中会话的完整事件，含工具 |
| `requests` | 所有 LLM 请求，含零输出 |
| `positive_output` | 计划输出长度大于零的 LLM 请求 |

独立运行用 `view.driver()` 重新创建时钟。`session_indices[j]` 和 `event_indices[i]` 分别将局部会话和事件映射到全量执行中的下标。保留原始外生起点，首个入选会话的时间可以大于零。外部消费者应通过这些下标复用候选、随机工时与调度平局顺序。用每次自己的完成时间推进 `complete`，不能把全量运行中的后继时刻强加给新时钟。

## 范围和校验

- 先用原始完整计划挑选样本。传入的全量计划可以重新排列会话，`starts_us` 必须按实际执行顺序提供。选择器如排除了超限会话，`source_count` 仍指筛选前数量。若全量基线也要排除这些会话，请先对共同基线完成过滤并记录排除统计，再在过滤后的计划上选样。
- 当前只映射未经行为变换的整会话。校验来源版本、页粒度、会话数量、选样摘要和选中会话的完整事件图。传入内存计划时应另行固定完整输入。未选中图的内容、服务测量和外部随机字段未包含在 `mapping_sha256` 中。
- `session_key` 对应抽取顺序。`mapping_sha256` 还覆盖所选会话的执行顺序、位置和根时刻。输入特征的分布约束不保证延迟分布或策略排序。每次比较应同时报告抽样比例、竞争流量和未完成的分母。
