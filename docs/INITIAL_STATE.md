# 可复现的初始化、预热和测量

`ExecutionProfile.initial_state` 接受版本为 `"1"` 的 `InitialStateRecipe`。JSON 配置位置为 `execution.initial_state`。Artifact 保存它，Canonical 在 `manifest.profile.initial_state` 中保留它，`agentgen replay` 自动使用它。旧 Artifact 没有该字段时保持原有行为，默认 Profile 序列化也不增加空字段。

初始化输入不包含命中率或已缓存字节数。CPU reference consumer 执行已声明的请求/历史，输出完整事件时间线；实际缓存驻留、淘汰和命中由下游消费者根据这些访问计算。

## 四种模式

| mode | 合同 |
|---|---|
| `cold` | 明确从头开始，不允许省略外部 predecessor。可选测量窗口只改变统计范围。 |
| `warmup` | 从头执行完整时间线，`measurement_start_us > 0` 之前的事件标为 warmup。可指定 `primer_request_ids`，它们必须实际成功完成于测量开始之前，否则回放失败。 |
| `session_offset` | 保留并实际执行整个 Session 历史，从指定 Turn 开始计入测量。不能用 offset 跳过服务时间、工具等待或失败。仅支持 session/fixed_active 驱动及非截断的完整 Session。 |
| `explicit_context` | 用于合法切片：指定 `boundary_times` 和已包含在包中的 `context_sequence_ids`。边界必须恰好覆盖外部 predecessor；上下文必须具有内容/符号身份，并且是请求输入或其组合/继承来源。 |

所有时间为非负整数微秒。测量窗口为 `[measurement_start_us, measurement_end_us)`，按请求实际开始时间选取；已经进入窗口的失败、慢请求仍保留，执行排空。整个 Artifact 的有限样本目标包含 warmup 请求；测量子集的数量另在 runtime 记录，不冒充原目标人口。

## Primer / warmup

Primer 是 Artifact 中普通的请求，具有明确输入序列、长度和到达时间。例如 `r-primer` 输入包含待预热 Prefix，`r-measured` 输入复用该 Prefix：

```python
from agentgen.api import ExecutionProfile, InitialStateRecipe

profile = ExecutionProfile(
    profiles=["prefix_open_loop"],
    initial_state=InitialStateRecipe(
        mode="warmup",
        primer_request_ids=["r-primer"],
        measurement_start_us=1000,
        measurement_end_us=5000,
    ),
)
```

外部 starts 仍覆盖全部请求，不能删去 primer。其 service duration 仍由消费者注入；若 primer 在 1000μs 尚未完成或已经失败，不能把这次初始化算作成功。未指定 primer 的 warmup 允许跨测量边界的在途工作，全部事件及完成时间仍被保留。

## Session offset 与冻结的随机选择

显式 `session_turn_offsets={"session-id": 2}` 表示该 Session 的前两个 Turns 用作历史，第 3 个 Turn 开始计入测量。映射必须覆盖每个 Session，位置以 `session.turn_ids` 的顺序为准，且小于 Turn 数量。

```python
profile = ExecutionProfile(
    profiles=["session_dag"],
    initial_state=InitialStateRecipe(mode="session_offset", random_seed=21),
)
```

写 Artifact 时，按 Session ID 排序，以 `numpy.PCG64-session-offset-v1` 为每个 Session 在 `[0, turn_count)` 均匀选择一个合法起始 Turn。保存 seed、算法版本、实际 `session_turn_offsets` 和 `offsets_resolved=true`。读回不重新抽样；未冻结的随机 recipe 不能作为已保存产物消费。直接 Python `replay` 接受未冻结 recipe 时，会先解析一次，并把实际选择写入 runtime metadata。

这一模式执行完整历史，offset **只改变测量成员**，不是从中途凭空开始执行。替换服务时间会改变历史完成时间及后续请求到达时间。历史失败时，后续请求按既有失败政策不执行，并记录 `offset_unexecuted_requests`。

## 显式历史边界与上下文

合法切片例如保留事件 `e-next`，声明外部 predecessor `tool-before`，并保留初始输入的上下文序列 `history-input`：

```python
initial = InitialStateRecipe(
    mode="explicit_context",
    boundary_times={"tool-before": 100},
    context_sequence_ids=["history-input"],
)
```

若依赖边 `tool-before → e-next` 的 delay 为 5μs，外生开始为 0，则 `e-next` 最早在 105μs 开始。边界完成时间是调用方明确提供的实验输入；它不是从原始服务耗时自动推导的未来完成时间。

验证器从每个外部边界后的内部事件出发，穿过工具、barrier 和同 Session 的顺序 Turn 过渡，找到每条路径上的首个 LLM 请求；截断 Session 的首轮入口也按此处理。每个这样的入口请求必须有输入序列，并分别连到至少一个声明的初始上下文。并行两条分支不能只准备其中一条的上下文；无关 Session 的有效输入不能替代缺失分支的输入。

连接可以是输入本身、实际贡献内容的组合片段或保留关系。验证沿多层引用传播实际保留的 Token 区间，只认可这些区间内的内容/身份；例如父序列前2个tokens已知、末1个token未知，仅保留末尾时不能借已被裁掉的已知Prefix通过。零长度 span 不提供初始上下文；只引用 length-only leaf 的 composite，以及没有 blocks、只有 unknown tail 的序列，都不能作为内容/身份依据。无关 Session 不需要共享同一上下文。

无 recipe 的低层 Python `boundary_times=` 参数继续可用。它与类型化 recipe 同时提供时必须一致。任意 `plan.initial_state` metadata 不是这个接口，不会被默默解释。

## 消费与结果

CLI 使用保存的初始化，不需要另传不受验证的字段：

```bash
agentgen replay artifacts/example durations.json --report outputs/runtime.json
```

外生驱动在所有 Artifact/CLI/Canonical 入口统一从 `plan.arrival.driver` 读取，缺失时回退到 `plan.spec.arrival.driver`，两者均缺失时为 `request`；两处同时存在但不一致会被拒绝。

Canonical 可独立消费：

```python
from agentgen.exporters import load_canonical
from agentgen.replay import replay

data, starts, profile = load_canonical("artifacts/example-canonical")
runtime = replay(data, starts, durations, policy="session",
                 initial_state=profile.initial_state)
```

根据包中 `manifest.timing.driver` 选择 `policy`。结果保留所有 warmup、measurement 和 drain 事件；`warmup_event_ids`、测量窗口/计数、`initial_context_sequence_ids` 和实际 offset 选择分别记录。AIPerf 投影不执行此 recipe，默认拒绝丢失初始化语义；显式 `allow_lossy` 才能导出并记录损失。

Canonical 的 `manifest.validation.profile_checked` 区分 normalized 数据交换和显式可执行 Profile。未指定 Profile 的 `CorpusData` 可以只校验结构；这种包只允许默认 Profile，不能同时声明未经验证的 Prefix/初始化能力。显式 Profile、Artifact 导出和旧版未携带此标志的 Canonical 均按执行 Profile 重新检查。`load_canonical` 仍会拒绝与 Profile 不兼容的上下文，不以导出时的 `satisfied` 替代读回检查。

独立行为检查位于 `tests/test_initial_state.py`：手算带工具等待的三轮时间线、不同服务时间反事实、完整历史与合法切片对照、失败传播、primer 完成条件、冻结选择不调用 RNG、Portable/Canonical/CLI 一致性及非法配置。
