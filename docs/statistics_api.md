# 统计与有限样本重采样 API

本接口操作已经过结构闭包检查的 `SamplingUnit`，不加载 Token Payload，也不拆分候选内部的请求。Corpus 选择层负责 Request / Turn / Session / Group / Window 的形成和上下文边界；采样器返回实际选取次数，由 Artifact 层生成 occurrence identity、处理克隆和到达时间。最终 Artifact 在变形后仍需重新验证约束。

## Python 使用

```python
from agentgen.targets import Constraint, SamplingUnit, TargetSpec
from agentgen.sampling import solve, validate_selection

units = [
    SamplingUnit("s1", [
        {"id": "r1", "session_id": "s1", "dataset_id": "source_a",
         "input_length": 10, "output_length": 1},
        {"id": "r2", "session_id": "s1", "dataset_id": "source_a",
         "input_length": 30, "output_length": 3},
    ], {"grain": "session"}),
    SamplingUnit("s2", [
        {"id": "r3", "session_id": "s2", "dataset_id": "source_b",
         "input_length": 50, "output_length": 5},
    ], {"grain": "session"}),
]
spec = TargetSpec(
    count=2,
    sampling_unit="session",
    constraints=[
        Constraint("input_length", "mean", 30),
        Constraint("input_length", "quantile", 30, p=0.5),
        Constraint("source", "proportion", 1 / 3,
                   options={"value": "source_b"}),
    ],
)
result = solve(units, spec)
assert result.status == "satisfied"
assert validate_selection(units, result.counts, spec).status == "satisfied"
print(result.to_dict())
```

`SamplingUnit`、`Constraint`、`TargetSpec` 使用 `from_dict()` / `to_dict()`。结果使用 `to_dict()`，包含状态、候选 ID 到整数次数的映射、逐约束实测结果及诊断。未知参数拒绝。

## TargetSpec

| 字段 | 语义 |
|---|---|
| `count` | 正整数，最终有限样本的精确规模 |
| `count_unit` | `sampling_unit`（默认）、`request`、`session`、`turn`、`input_token`、`output_token` |
| `sampling_unit` | 记录选择层使用的粒度，不能靠改此标签改变候选结构 |
| `with_replacement`, `max_copies` | 是否允许重复、每个候选最大出现次数；无放回始终不超过 1 |
| `min_unique`, `max_duplicate_fraction` | 实际不同候选数、超过首次出现的 occurrence 比例限制 |
| `max_weight`, `ess_floor` | 实际 occurrence frequency 的集中度限制；ESS 不表示独立真实样本量 |
| `allow_overlap` | 默认禁止不同候选包含同一 Request ID；允许后必须由消费层定义 occurrence 语义 |
| `seed` | NumPy PCG64 的候选选择和目标扰动 seed，结果仍保存实际选样 |
| `time_limit_s`, `candidate_budget` | 搜索预算；耗尽返回 `search_exhausted`，不是不可行证明 |

## Constraint

基本字段为 `feature`, `estimator`, `target`, `unit`。`source` 是 `dataset_id` 的便捷别名。特征也可用 `metadata.field` 路径。

`unit=request` 对全部选中请求统计；`session` / `turn` / `session_group` 对候选内的相应实体统计，提供 `request_count`、`turn_count`、`input_length_total`、`output_length_total` 与一致标签。使用实体级统计时，应选择完整实体为候选，避免将同一实体拆成多个候选。`input_token` / `output_token` 使用对应长度为非负权重，分母是 Token 总数。`sampling_unit` / `trace_window` 从候选 metadata 读取特征。

`condition` 为字段到值或运算符的映射：`eq/ne/in/not_in/lt/le/gt/ge/exists`；不同字段和同字段运算符均为 AND。缺标签产生 unknown，不自动归入任何类别。结果分别报告条件人口、未知条件数、有效值和字段来源。

`min_count` 默认 1，`min_coverage` 默认 1，覆盖率分母为条件为真的统计对象数。字段为空、非有限值、来源不在 `allowed_provenance` 中时不进入分子；缺失与零不同。条件未知数另列，默认不推断其属于条件人口。

| Estimator | target / options |
|---|---|
| `mean`, `variance`, `second_moment`, `sum`, `count` | 标量或 `[lower, upper]` |
| `quantile` | 标量或区间，`p` 在 `[0,1]`；`options.min_tail_count` 可要求最小尾样本数 |
| `cdf`, `tail` | 概率标量或区间；`options.threshold`，tail 可设置 `options.inclusive=true` |
| `proportion` | 比例标量或区间；`options.value` 为匹配类别 |
| `ecdf` | 概率数组；`options.knots` 严格递增，仅承诺这些 knot 的约束 |
| `histogram` | 概率数组且总和 1；`options.edges`，区间为左闭右开、末桶右闭 |
| `joint_histogram` | 行主序展平的 cell 概率数组；`options.features` 与每轴 `options.edges` |
| `ks`, `wasserstein` | 距离标量或区间；`options.reference` 为完整参考经验样本；全 support 评估 |
| `pearson` | 相关系数标量或区间；`options.features` 为两个特征 |

`absolute_tolerance` 为特征单位（概率特征使用 probability point）；`relative_tolerance` 为比例，作用于目标绝对值，零目标拒绝相对容差。两者都指定时相加。`hard=false` 保留软约束误差；`weight` 控制软目标重要性。

分位数为右连续 ECDF 的逆（nearest-rank；p=0 为最小值）。编译器使用有理数 `p=a/b`，以 `b*count(x<L)-a*N <= -1` 与 `b*count(x<=U)-a*N >= 0` 编译整数有限样本，不把目标点 CDF 强制为 p。最终分位数重新计算，整数边界无额外数值容差；其他算术统计仅容许八个 binary64 ULP 的计算舍入。

Variance 使用 population variance。只有同人口存在**精确硬 mean**时才编译围绕固定 mean 的二阶矩。其他方差、相关性、距离和 ESS 约束通过预算内候选搜索和实际样本后验验证，不宣称全局最优。

## 算法与状态

小规模有限选择空间使用完整枚举，并可提供逐个候选验证的不可能证据。其他情况使用 SciPy `milp` / HiGHS 的稀疏线性整数约束。均值、CDF、混合等用各候选的 numerator / denominator 编译，适用于不同长度的完整 Session。软比率目标优化的是加权 numerator residual（分母可变时是 surrogate）；最终报告始终使用真实比率误差。

`satisfied` 仅在实际样本的精确规模、重复/多样性/重叠限制及所有 hard constraints 通过后返回。软目标可以带残差。`proven_infeasible` 仅用于支持范围不相交、不可达 count 的 GCD 或完整有限枚举；单独的 HiGHS infeasible 状态保留为 `search_exhausted`，因为没有独立精确证书。缺少任何可用条件数据返回 `unavailable`；非法配置返回 `invalid_spec`。

`random_sample()` 为同粒度均匀基线，`stratified_sample(field=..., quotas=...)` 为固定配额基线；它们也报告真实硬约束误差。`solve_streaming(..., reservoir_size=...)` 使用 Algorithm R 从任意候选流获取有界候选池，然后有限求解；候选池无解不会升级成全总体不可行。报告包含总体数、池大小和搜索作用域。大 Corpus 应采用列投影/分层构造候选，避免加载 Payload。

## 统计报告

`describe`, `ecdf`, `histogram`, `joint_histogram`, `correlation`, `distribution_distance`, `summarize_records`, `diversity` 提供有限样本统计。Histogram 明确报告边界外质量；相关系数对零方差返回 `None`。KS 与 W1 在联合经验 support 上计算。`energy_distance` 提供多维 Energy Distance，默认最多每侧 2,000 点并用固定 seed 无放回抽样，记录成本、抽样量和 descriptive-only 限制，不输出无依据的 IID 置信区间。

这些函数面向已选择的有限 metadata，不是对整个 Corpus 的隐式全量加载接口。千万行扫描和精确列式聚合由 Corpus 查询层执行。

验证命令：`python -m pytest tests/test_statistics.py tests/test_sampling.py -q`。独立向量为 `tests/fixtures/reference_cases.json`，包括 mixed units、ties、missing/zero、joint dependence、finite selection、support/GCD infeasibility、ESS 和距离；测试还包含独立标准库穷举与 SciPy MILP 路径。
