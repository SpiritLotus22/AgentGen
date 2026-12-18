# 结构、补全、到达与参考回放 API

所有时间使用整数微秒。以下 API 使用 `agentgen.schema.CorpusData`，它是有界内存交换对象；大 Corpus 应由存储层投影/选择后传入。函数不会原地修改来源对象。源码分为 `graph.py`、`prefix.py`、`transforms.py`、`reconstruction.py`、`arrival.py` 和 `replay.py`。

## DAG

`validate_graph(nodes, edges, satisfied_predecessors=None)` 返回拓扑序、根、汇、前驱、后继及外部依赖。拒绝重复 ID/边、环和未声明的悬空依赖。执行图只使用 `execution` 边，Context 关系独立。`graph_metrics` 的深度按路径节点数计，宽度是按最长根路径分层后的最大层大小，并非最大 antichain。`dependency_closure` 提供祖先或后继闭包。

## Prefix 与按需 Token Materialization

`lcp_sequences(left, right)` 返回已知 Token 下界、上界和精度。不同 Namespace 返回跨域未知，粗粒度 hash 不提升为细粒度 Token 观测。真实 Token 比较要求相同且已知的 tokenizer/template。

`materialize_sequence(sequence, resolver, vocab_size=32000, seed=0)` 使用固定版本 `shake256-block-v1` 将 Symbolic Block 转为有效 Token IDs，支持 Composite spans 和真实 Token。未知尾部须指定 `allow_unknown_tail=True`；Length-only 须指定 `allow_length_synthesis=True`。这两种情况均属于显式合成。真实 Token IDs 的目标 tokenizer 不匹配会拒绝，不会用搬运 IDs 代替重新 Tokenize。

`materialize_many` 验证累计 Hash 的历史一致性，并检测不同 scoped block 产生完全相同 Token Block 的碰撞。词表/Block 太小时碰撞可能不可避免，此时明确失败。报告还比较字典序相邻的实际 Token 序列，列出超过已知完整 Block 前缀的 `extra_prefix_pairs`；这是合成产物的额外细粒度共享。输出记录算法、seed、词表、目标 tokenizer 和合成状态。来源文本不会被恢复。

`tokenize_sequence(sequence, tokenizer, tokenizer_revision=..., template_revision=...)` 调用实际传入的 Tokenizer；Messages 必须声明 Chat Template revision。结果保留源长度/Tokenizer，并将新 Tokens 标为 derived。

`prefix_metrics(input_sequences, capacities=(1,2,3), resolver=all_sequences)` 在指定输入顺序上计算最佳历史 LCP（包含非相邻请求）、潜在复用比例、Hotness、Working Set、Reuse Distance 和参考 LRU MRC。Trie 使用完整 Block 路径，避免把不同历史后的相同内容 Block 视为相同 KV Prefix。Composite 引用按已知完整 Block 解析，不展开 Symbolic Token。真实 Token 数据按 Token 身份分析，成本与实际 Token 数相关。未知前缀不会填零。

`length_exact=False` 的长度不能作为完整前缀上界。Prefix-eligible 请求中若存在未知或非精确全长，`potential_reuse_ratio` 和 `denominator_tokens` 返回 `None`；`known_represented_prefix_reuse_ratio` 单独描述已表示完整 Block 区间上的共享比例，避免把覆盖下界误当全输入。

`reference_cache(accesses, capacities)` 定义独立、单位大小 Block、完全相联 LRU、空初始状态。Reuse Distance 为两次访问间不同 Block 的数量，使用 Fenwick Tree 精确计算。报告中的命中仅属于这套参考模型。

## 不可变结构变形

| API | 行为与前置条件 |
|---|---|
| `clone(data, occurrence_id, ...)` | 重写 Session/Turn/Event/Request/Sequence ID 和引用。公共 Prefix 保留；Group 默认保留；Private/Unknown 默认按 occurrence 隔离 Namespace。每个实体 metadata 保存 `canonical_id`、`occurrence_id`、`clone_prefix_policy`，可用于 Reference Artifact 复用原始 Payload。真实 Token 内容保留，重新隔离其内容需要额外显式合成。 |
| `clone_session(data, session_id, occurrence_id)` | 取得整个 Session 的事件，包含最后一次 LLM 调用后的 Tool、Barrier 与完成节点，再使用 clone policy。 |
| `time_transform(data, factor, shift_us, targets)` | 显式选择 recorded arrival、tool wait、think wait、edge wait。保留原始数值，不修改 observed service duration。四舍五入采用 ties-to-even。 |
| `shift_starts(starts, offset_us, factor)` | 修改 Artifact 的外生启动计划，不更改内部服务时间。 |
| `slice_corpus(data, request_ids, dependency_policy, event_ids=())` | `closure` 补齐祖先；`reject` 拒绝删除祖先；`boundary` 需明确 satisfied predecessors。`event_ids` 显式纳入不对应 Request 的事件。保留上下文 Sequence 依赖、来源和截断标记。 |
| `output_resize(data, request_id, tokens/length, policy)` | `retain_all_output` 需要明确完整继承区间，更新后续 Tokens、长度、区间及来源。未知、部分保留或未声明的 Composite 继承需要重建；`fixed_input_counterfactual` 显式断开输出与固定历史输入关系，并将 Composite 对旧输出的引用切换到不可变快照。 |
| `suffix_resize(data, request_id, new_length)` | 保留已知 Prefix 和继承区间，只修改合法尾部。会裁断已知上下文时拒绝。 |
| `inject_prefix(data, request_ids, prefix, preserve_length)` | 通过 Composite Sequence 注入明确共享上下文；保持总长时替换尾部。涉及现有继承时需要显式 counterfactual。 |
| `resize_prefix(data, request_ids, prefix, new_length)` | 在已知 Token 或完整 Block 边界选择共享前缀长度，再执行注入。不能从粗粒度 Block 伪造更细观测。 |

所有变形结果仍须通过独立 `validate_data` 和最终目标统计验收。API 的局部前置检查不代替最终 Artifact 验收。

## 缺失补全与重建

`derive_lengths` 从精确 Tokens、完整 Block 长度及已知 Composite spans 推导缺失长度，保留零与未知的区别。非精确 Block 覆盖仍是下界，不升级为 exact full input。Text 必须使用实际 Tokenizer，不能用字符数代替 Tokens。

`empirical_impute(data, table, field, condition_fields, seed, donors, minimum_donors)` 支持 OSL、Think Time 和 Tool Wait 的经验条件抽样。Donor 必须标为 observed 或 derived；未知条件保持 unavailable，不自动套用其他类别。无条件补全要求显式 `allow_unconditional=True`。报告逐项保留 donor ID、条件、seed、方法、覆盖与未补全项。

`reconstruct_agent_structure` 从 Request.metadata 中明确的 Session/Turn 标识及 `dependency_request_ids` 构建固定 DAG。缺少依赖信息时拒绝；可通过 `order_key` 和 `serial_order_assumption=True` 构造有明确假设的 inferred serial scenario。时间戳相邻、Span parent 或重叠本身不被当作因果证据。方法保留未重建请求，并报告适用范围；未知等待仍需显式补全后才能执行。

`derive_think_times` 仅使用下一 Turn 的观测开始减去前一 Turn 的观测完成。负差保存异常报告，缺失保持未知。

## 到达过程

```python
from agentgen.arrival import ArrivalSpec, generate_arrivals

plan = generate_arrivals(ArrivalSpec(
    process="gamma", driver="session", rate=10, cv=1.5,
    count=1000, seed=42,
))
```

`ArrivalPlan` 包含 `times_us`、标签、Recorded 原索引和完整过程元数据。`rate` 单位由 driver 决定。Poisson 使用指数间隔；Gamma 使用 shape=`1/CV²`、scale=`CV²/rate`；CV=0 是确定间隔。默认首个事件在首个间隔之后，可显式指定 `first_at_zero`。Rate=0 返回空到达。有限 horizon 为半开区间，`max_events` 限制内存。

生成时间超出存储契约的 signed 64-bit 整数微秒范围时明确拒绝，避免 NumPy 转换溢出成负数或错误边界值。

`piecewise` 使用每个不相交区间的 Poisson 计数和条件均匀顺序统计量，等价于分段常数强度 NHPP。段间空隙/零强度段不产生事件，支持每段独立任务 mixture。

`window_bootstrap` 抽取完整窗口；`repeat_jitter` 顺序重复窗口。Jitter 是整个窗口的非负均匀整数平移，窗口间分配不重叠槽位，窗口内部间隔和 ties 保持。调用者须保证窗口结构闭合或声明边界；不会为凑 count 裁断窗口。

`time_features` 输出 Inter-arrival、population CV、含空窗口的 Fano Factor、已声明归一化的 ACF、按 count threshold 定义的 Burst Duration、ties 和时间分辨率。统计来自给定参考时间线。

## 确定性参考回放

```python
from agentgen.replay import replay

result = replay(data, starts={session_id: 0},
                service_durations={request_id: 1000}, policy="session")
```

`service_durations` 可以是 Event/Request ID 到整数微秒的映射，也可以是接受 Event 的函数。LLM 节点不读取 observed_duration。外部工具/Delay 必须具有外生持续时间；Barrier 默认为零。没有资源排队，所有可并行节点按因果 ready time 启动。

- `request` 严格按提供的每请求外生时间执行，不叠加 Tool/Think Wait。
- `session` 由 Session 外生开始推进固定 DAG，Turn 间使用 Think Time。
- `turn` 明确每个 Turn 的外生开始；同 Session 冲突可 queue 或 reject。需要重叠执行时，应构造独立 Session/Context 场景。
- `fixed_active` 将有限 Session 队列交给最早空闲的用户槽，指定 population 和 reentry delay。实际 Request rate 随注入服务时长变化。

错误/取消默认阻断后继、允许独立分支完成、停止后续 Turn。缺失 Think Time 默认拒绝，可显式选择 `zero_synthetic` 场景。测量窗口包含开始于 `[start,end)` 的请求及失败，完整排空并记录窗口结束时尚未完成的数量，不丢弃慢请求。

窗口末刻 `finish_us == end` 的请求已完成；仅 `finish_us > end` 计入未完成。公开 Replay API 拒绝跨 Session 执行依赖及 bool/非整数外生时间。

参考回放输出独立 RuntimeEvent 和完成时刻，不修改不可变 Corpus/Artifact。

## 验证入口

```bash
.venv/bin/python -m pytest \
  tests/test_graph_contract.py tests/test_prefix_contract.py \
  tests/test_arrival_contract.py tests/test_replay_contract.py \
  tests/test_transforms_contract.py tests/test_reconstruction_contract.py -q
```

测试直接读取不可改写的 `tests/fixtures/reference_cases.json`，另外包含 Namespace、Block 碰撞、真实 Tokenizer 调用、失败分支、缺失等待、条件补全和变形后独立跨表验证。Poisson 与两种 Gamma CV 各生成 100,000 个间隔，并用标准库 `statistics` 检查均值/CV。

Symbolic 输入经文本解码并重新编码后，长度可能变化。请用目标 Tokenizer 重新核对实际长度与 Prefix，具体步骤见 [Token 实验](TOKEN_TRACE.md)。
