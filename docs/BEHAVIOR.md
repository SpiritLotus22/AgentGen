# 会话行为对照

想知道一批多轮会话对工具耗时或前缀复用有多敏感，可以先编译一次，再从同一个 `SessionPlan` 生成对照。每次保留 Session、事件顺序、ISL、OSL 和已有依赖。使用者给出外生启动时刻，后继请求的到达由实际完成时刻决定。

## 先看生成后的分布

以下示例需要一个已准备好的 FreeInference 因果分区和 `report` 依赖。用本机实际的 Corpus 目录替换示例路径。图会写入新文件，已有文件受保护。

```python
from agentgen.api import Behavior, Corpus, compile_sessions, plot_behavior

source = Corpus("data/processed/fi-causal-09")
base = compile_sessions(source, page_tokens=512)
controls = {
    "Tool 0.1s": Behavior(tool_us=100_000),
    "Think 1s": Behavior(think_us=1_000_000),
    "Serial": Behavior(tool_lanes=1),
    "64K": Behavior(prefix_limit_tokens=65_536),
}
report = plot_behavior(base, controls, "outputs/behavior.png")
print(report["source"])
fast = base.vary(controls["Tool 0.1s"])
print(fast.summary()["tool_us"])
```

四幅经验累积分布图分别统计每个工具的耗时、相邻 Turn 的等待、每个含工具 Session 的最大同级工具数、每个有已知页的 Session 内的重复页占比。等待横轴在 0.1 秒以内线性、之外按对数显示。曲线相同时合并图例。`summary()` 中的分位数使用经验逆 CDF，缺少样本时返回 `None`。`repeated_pages` 对整个计划计数，`within_session_repeated_pages` 在每个 Session 内独立计数再求和。两者都按总访问页数减去不同页数计算。它们只衡量潜在复用，实际命中还取决于放置、访问顺序和淘汰。

| 控制项 | 具体改变 | 仍然保持的条件 |
|---|---|---|
| `tool_us` | 所有 `external_tool` 的耗时设为指定微秒数 | `delay`、边延迟、轮间隔与 LLM 服务时间 |
| `think_us` | 相邻 Turn 的等待设为指定微秒数 | 保留前一轮全部 sink 到下一轮所有 root 的汇合关系 |
| `tool_lanes` | 同一轮、相同前驱与边延迟的工具按原顺序轮流分到指定数量的串行队列，增加队内依赖 | 工具数、各自耗时及全部原始边。不增加不存在的分支 |
| `isolate_sessions` | 每个 Session 有独立的页身份空间 | 同一 Session 内的前缀关系 |
| `prefix_limit_tokens` | 上限以内保留已知身份，超过上限的已知页变为逐请求私有。0 表示全部私有 | 路径页数、ISL 和 OSL |

等待取非负整数。队列数为正整数。前缀上限须为页大小的整数倍。可以组合控制项，做单因素对照时只传一项。每个变体都从 `base` 创建，避免反复修改前一个结果。阻止后继的失败规则也作用于新增的队内依赖。

## 接入已有事件循环

`SessionDriver` 只管理依赖。`initial` 和 `complete` 返回 `(事件下标, 最早可开始的微秒时刻)`。把这些释放事件放回外部时钟，消费者可以在释放后任意排队，LLM 的完成时间由消费者回传。下面用固定服务时间检查接口，实际系统可换成异步完成回调。

```python
from heapq import heappop, heappush
from agentgen.api import SessionDriver

starts = [i * 500_000 for i in range(len(base.sessions))]

def run(plan, service_us):
    driver = SessionDriver(plan, starts)
    queue = []

    def schedule(releases):
        for index, ready in releases:
            event = driver.events[index]
            duration = service_us if event.kind == "llm_request" else event.wait_us
            heappush(queue, (ready + duration, index))

    schedule(driver.initial)
    while queue:
        finish, index = heappop(queue)
        schedule(driver.complete(index, finish))
    assert driver.remaining == 0
    return finish

print(run(base, 1_000_000), run(fast, 1_000_000))
```

调用 `complete(index, finish_us, "failed")` 或 `"cancelled"` 会中止后继，独立分支继续。已释放事件只能完成一次。非 LLM 成功完成时必须严格使用计划等待。结束时检查 `remaining` 和 `status`，执行失败时不可只统计完成较快的子集。已有自己的时钟也可以直接消费 `events`、`successors`、`required` 和 `initial`，其中 `successors` 中的下标针对展平后的事件表，`SessionEvent.parents` 中的下标在各自 Session 内局部编号。`turn` 为从零开始的轮次位置。

## 支持边界

- 输入为有界 `Corpus` 或 `CorpusData`，使用完整 Session、明确的根和汇点、`all_sinks` 与轮内 execution 边。缺失等待、截断、外部前驱、显式跨轮依赖、上下文关系或非执行边会被拒绝。复杂初始状态和其他驱动模式仍用 [原有回放接口](USAGE.md)。
- 默认只保留长度，前缀指标为未知。需要前缀时，提供 `prefix-runs` 格式的 Corpus 和 `page_tokens`，页宽须为 16 的正整数倍。只投影以已知累计块结尾的完整页，并保留至少一个输入 Token 用于计算。未知尾部不生成缓存身份。不同计划的稠密页编号不能直接拼接。
- 使用 planned 长度（若存在）或源全长，明确标为非精确的长度需要先指定计划值。ISL 必须为正，OSL 可以为零。使用固定输入，未推断或改写对话内容。观察到的原始服务时间不参与驱动。
- `revision` 指向源 Corpus。`behavior` 记录合成参数，`wait_source` 和 `think_source` 标记来源。新增依赖、私有化页身份仅在内存视图中生效。若另做 Session 筛选、排序或到达采样，消费者需同时记录实际选择、外生时钟、随机算法和版本。该视图不替代完整的 Reference Artifact。

