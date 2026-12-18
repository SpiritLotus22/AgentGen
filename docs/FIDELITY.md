# Fidelity 报告

`agentgen fidelity REFERENCE CANDIDATE` 按有限样本比较负载。用 `validate` 检查原构造目标，另用 `fidelity` 看哪些特征被保留、哪些发生了变化。两者都不需要推理服务。

## 第一次使用

在 [Azure quickstart](../README.md#真实-azure-quickstart) 准备好 1,000 条请求的 Corpus 后执行。

```bash
run=$(mktemp -d outputs/fidelity-XXXXXXXX)
agentgen generate configs/quickstart-azure.json "$run/azure" --summary
agentgen validate "$run/azure" --summary
agentgen fidelity data/processed/quickstart-azure "$run/azure" \
    --report "$run/comparison.md" --summary
```

先看报告中两侧样本数和覆盖率，再读差异。固定 seed 7 的本机例子中，输出长度均值从 247.262 变成 247.578125 Token，P99 从 585 变成 429。64 条样本的 nearest-rank P99 就是最大值。这里没有声明尾部保持要求，不能按这个差距直接推断生成失败或源总体的尾部分布。

CLI 默认在终端给摘要。`--full` 输出完整 JSON，`--report` 将完整结果写到新文件，扩展名 `.md` 会在 JSON 前列出表格。报告绑定每侧的 manifest hash 或 Corpus revision，含参数、指标单位、角色、有效数量和不可用原因。报告中没有逐条请求、原始文本或 Token ID。

## 生成时减少多项偏差

在 WorkloadSpec 或 Design 的顶层添加 `refine`。以下配置要求在原约束范围内，尽量保持输入输出长度分布、输出长尾和输入输出的秩相关性。

```yaml
refine:
  metrics: [input_length.ks, output_length.ks, output_length.p99, joint.spearman]
  budget: 512
```

准备好 Azure quickstart 的 Corpus 后，可直接执行[含到达间隔目标的完整配置](../configs/workloads/azure-refine.yaml)。与原 quickstart 相比只增加了 `refine`。

```bash
run=$(mktemp -d outputs/refine-XXXXXXXX)
agentgen generate configs/workloads/azure-refine.yaml "$run/azure" --summary
agentgen validate "$run/azure" --summary
agentgen fidelity data/processed/quickstart-azure "$run/azure" \
    --report "$run/fidelity.md" --summary
```

Python 可在 `agentgen.api.generate` 接收的字典里加同样的字段，也可给 `Design` 或 `WorkloadSpec` 传 `Refine(metrics=[...], budget=512)`。原有配置默认关闭这一步。已有 `agent-causal` 分区时可使用[按会话选取的配置](../configs/workloads/agent-refine.yaml)，示例固定 6 个会话，每个会话的请求数均值允许在 8 到 12 之间，最终请求总数可变。

| 支持的指标 | 参考口径 |
|---|---|
| `input_length`、`output_length` | 追加 `.ks`、`.w1`、`.mean`、`.p95`、`.p99` 或 `.p999`，按请求统计 |
| `interarrival_us` | 后缀同上，限 `recorded` 的请求级到达，时间来自记录本身，至少两次到达且时钟域相同 |
| `joint.tv`、`joint.pearson`、`joint.spearman` | 请求的完整输入输出长度对，两侧相关系数须有定义 |
| `source.tv` | 按请求计的 dataset revision 比例 |

**比较基准**是原求解器在相同配置和 seed 下给出的可行选择。**参考分布**来自筛选、结构闭包后的完整候选集合。同一来源请求属于多个窗口时只计一次。生成侧每次出现都计入。启用筛选后，直接用整个 Corpus 运行 `fidelity` 会比较不同的参考人口。

搜索每次尝试把一个完整单元换成对本次计数贡献相同的另一个单元。每个指标的偏差均为相对参考分布的绝对差或距离。初始偏差为零的指标强制保持为零。其余各项用当前偏差除以初始偏差，按等权求和。每次接受交换须满足以下条件。

1. 所有指定指标的偏差均不超过初始偏差，合计分数比当前选择更小。
2. 原硬约束、计数、替换、复制和多样性规则重新验收通过。原先可测的软约束仍可测，违约量不增加，向量约束逐项检查。
3. 发布前从实际请求和排程重新计算选定指标，并通过原有 Artifact 校验。

默认最多尝试 512 次，可设 1–10,000。该预算独立于初始求解的 `target.time_limit_s` 和 `candidate_budget`，包含抽到相同单元或被拒绝的尝试。局部交换不保证全局最优。原目标仍按 `status` 判定。摘要中的 `refinement.status` 为 `improved` 或 `unchanged`，`before`、`after` 均为绝对偏差。完整诊断见 Artifact 的 `plan.selection_solver.refinement`，包括原计数、实际尝试、接受与拒绝原因。最终选择见 `selection`。未列为目标的特征可能变差，建议同时查看完整对照报告。

需要完整有界候选集、可比的 Tokenizer 和长度语义以及所选指标的完整字段。缺测或参考范围不完整时返回 `unavailable`。仅支持 constrained 采样。冻结选择、近似导出、显式变形和合成前缀设计不能与本选项组合。若业务需要固定绝对上限，仍应使用硬约束或 `fidelity` 的 `preserve` 验收。

## 定义一次对照

下面的 Python 例子要求来源比例保持不变，标记输入均值为主动调整项。阈值是对两侧差异绝对值的上限，含端点，单位见 `metrics`。`intentional` 不要求差值非零，也不替代生成目标。其余项目标为 `observe`。

```python
from agentgen.api import FidelitySpec, fidelity_report

spec = FidelitySpec(intentional=["input_length.mean"], preserve={"source.tv": 0})
report = fidelity_report("data/processed/quickstart-azure", "outputs/example/azure", spec)
print(report["checks"], report["metrics"]["output_length.p99"])
```

将第二个目录换成本次生成路径。CLI 的 `--config` 接收相同字段的 YAML 或 JSON。写错指标、角色重叠、负容差或非有限数会拒绝执行。

| 报告状态 | 退出码 | 判定 |
|---|---:|---|
| `descriptive` | 0 | 未配置 `preserve`，只描述 |
| `passed` | 0 | 所有声明的保持项均达标 |
| `violated` | 2 | 至少一项超限，即使另有缺测也保留两种诊断 |
| `unavailable` | 2 | 没有已知超限，至少一个保持项缺测、定义域不足或不可比 |

输入或配置错误另报 `invalid_spec` 或 `unavailable`。`checks` 是逐项结果。只有声明的保持项参与上述判定。报告不给出总体相似度、置信水平或运行时性能结论。

## 前缀与排程

运行[多层树实验](PREFIX_CONTROL.md#多层树与滑窗工作集实验)后，在同一个 shell 使用其 `out`。下面[配置](../configs/radix/fidelity.yaml)要求每条请求内容、输出预算、整组时间槽、间隔分布、长度联合分布和总潜在复用率全部保持。配置允许排程改变请求位置、复用距离和工作集。

```bash
trace="$out/family/tree_6/tokens"
agentgen fidelity "$trace" "$trace" \
    --left-order "$out/lab/medium" --right-order "$out/lab/distance_5" \
    --config configs/radix/fidelity.yaml --report "$out/schedule.md" --summary
agentgen fidelity "$out/family/tree_6/artifact" "$out/family/tree_2x3/artifact" \
    --report "$out/tree.md" --summary
```

`left_order` 和 `right_order` 是同名 Python 关键字参数，仅适用于独立、Request 驱动的 `real` Token Trace。会复核 `prefix-control` 排程与原 Trace 的绑定和实际指标。树形示例未指定配置，沿用默认前缀长度 64。比较 256 Token 前缀时，另设 `prefix_tokens: 256`。

## 读数与可比条件

两侧分别读取完整输入，沿用 `Corpus.load` 的 100,000 请求和压缩块展开限制。Artifact、Canonical 和 Trace 也需要能在内存中容纳的有限负载。不会自动抽样。对于更大的 Corpus 先用 `stats` 做列式统计，再明确选择有界参考集，记录其选择条件。

以下每个分布都可加后缀 `.ks`、`.w1`、`.mean`、`.p95`、`.p99`、`.p999`。KS 为经验 CDF 最大差，W1 为 CDF 绝对差积分，使用原量纲。分位数按 nearest rank 重算。标量的 `delta` 为候选减参考，距离和变化比例直接报告非负值。缺失会保留在覆盖率里，不会用有效子集通过整组检查。

| 分布 | 统计单位与范围 |
|---|---|
| `input_length`、`output_length` | 每请求一票，计划值优先，否则用规范字段。源 OSL 或参考答案预算不能解释成目标引擎实测输出 |
| `interarrival_us` | 到达排序后所有相邻间隔，含同刻零间隔 |
| `session_requests`、`session_turns`、`session_duration_us` | 每 Session 一票。时长为观测结束减开始。未列 Turn 时其数量未知。请求不能全部关联会话时不判定，截断会话数单列 |
| `lcp` | 按请求顺序，与任意更早输入的最长公共前缀 Token 数，首条为 0 |
| `fanout` | 完整 Token 树上有至少两个不同后继 Token 的节点，每节点一票，序列终点不另加分支 |
| `reuse_distance` | 固定长度前缀自上次访问后经过的不同前缀数，仅统计非首次访问。任一请求短于指定长度时整项不可用 |

其他指标直接引用完整名称。

- `joint.tv` 为精确 (ISL, OSL) 二元组的总变差距离。精确对很稀疏、样本量差异大时该值可能很高。结合 `joint.pearson`、`joint.spearman` 和边缘距离解读。常量向量的相关系数未知。
- `source.tv` 比较按请求计算的 dataset revision 比例。`source.duplicate_fraction` 为超出首个副本的比例，`source.ess` 为请求数平方除以各源请求出现次数的平方和。身份按 dataset 和 canonical ID 隔离，缺省使用请求 ID。仅度量已选请求的重复集中程度。Trace 缺失克隆谱系时不提供这两项。
- `arrival.peak`、`arrival.fano`、`arrival.acf1` 统计从各自首条到达起算、含末次到达的等宽箱，含空箱。Fano 用总体方差除均值，ACF1 用相邻中心化乘积和除总离差平方和。`arrival.slots` 为两侧等长有序时间槽中不同的比例。Corpus 仅用有共同已知时钟域、起点、相对时间标记和事件含义一致的完整 observed arrival，Artifact、Canonical 和 Trace 用 Request 计划。不同时间原点不做逐时刻判定。
- `prefix.reuse_ratio` 为所有输入中可在冷启动无限树中共享的 Token 数占总输入的比例，`prefix.branches` 和 `prefix.max_fanout` 为分叉节点数和最大分叉度。`prefix.cold_fraction` 按固定前缀首次访问计。`prefix.peak_tokens` 和 `prefix.p95_tokens` 按每个不同到达时刻 t，统计 (t − window, t] 内完整页路径并集的 Token 数，同刻请求一起纳入。默认 `prefix_tokens=64`、`page_size=16`，时间分箱与工作集共用 `window_us=1000000`。这些指标不代表运行时缓存命中。
- `paired.request_ids` 为两侧 (dataset, request ID) 对称差占并集的比例。ID 集合相同时才计算 `paired.input_length`、`paired.output_length`、`paired.input_tokens`、`paired.start_us`、`paired.position` 的逐条变化比例。普通到达按时间再按 ID 排序，显式排程保留同刻排列。ID 对得上只说明可配对，内容仍需另查。
- `dag.depth_nodes`、`dag.max_level_width`、`dag.branch_count` 分别是整体执行图最长路径节点数、最大同层节点数和分叉节点数。上下文边不参与。缺图或有外部执行前驱时不做这三项比较。

长度比较需要一致的单一语义和 Tokenizer 口径。Tokenizer 未知时，仅在来源集合相同且已知时按源报告口径比较。混合口径、版本或已记录的指纹不一致时保留各侧读数，拒绝相关保持判定。前缀只用完整且 Tokenizer 已知并一致的显式输入 ID，不从长度、文本、符号块或未观测尾部猜测。无到达顺序时仍可计算树形和总潜在复用率。
