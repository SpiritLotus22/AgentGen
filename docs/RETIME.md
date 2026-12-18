# 固定请求，改变到达时间

从已通过验证的 Artifact 派生一份新 Artifact。固定选中的请求、输入内容、输出预算、依赖和同刻分组，只改外生到达时间。适合比较相同请求在不同到达率、突发程度或前缀复用时间下的表现。若实验需要固定时间槽并改变请求顺序，使用 [prefix-control](PREFIX_CONTROL.md)。

## 用 Azure 的完整样本校准 64 条请求

先按 [Azure quickstart](../README.md#真实-azure-quickstart) 准备 1,000 条请求，在仓库根目录执行下列命令。这里用 [refine](FIDELITY.md#生成时减少多项偏差) 选出 64 条请求，再从全部 1,000 条请求的观测间隔中抽取连续片段。

```bash
run=$(mktemp -d outputs/retime-XXXXXXXX)
az=data/processed/quickstart-azure
agentgen generate configs/workloads/azure-refine.yaml "$run/base" --summary
agentgen retime "$run/base" configs/workloads/retime-azure.yaml "$run/replay" \
    --reference "$az" --report "$run/retime.json" --summary
agentgen validate "$run/replay" --summary
agentgen fidelity "$az" "$run/replay" --report "$run/drift.md" --summary
```

先看 `retime.json` 的 `reference_metrics`、`before`、`actual`，分别对应参考、原计划和新计划。间隔 KS 降低时，P99 仍可能与参考有差异。用 `drift.md` 检查长度和其他未约束的特征。导出和回放直接使用 `"$run/replay"`。

如果只希望等比例调整时间，可用 Python。下面示例沿用上面的目录，另建一份每秒 8 个外生请求的计划。

```bash
python - "$run" <<'PY'
from pathlib import Path
import sys
from agentgen.api import Retime, retime

run = Path(sys.argv[1])
report = retime(run / "base", Retime(method="scale", rate=8), run / "scaled")
print(report["rate_unit"], report["actual"])
PY
```

## 如何设置时间和硬约束

[Azure 配置](../configs/workloads/retime-azure.yaml)接受 YAML 或 JSON。输入和参考都须至少有两个不同的到达时刻。省略 `--reference` 时使用父计划作为参考。外部参考只接受最多 100,000 条请求的 Corpus，所有请求须允许再分发、有观测到达时间，时钟域已知且一致，时间基准、相对时间标记、分辨率和事件语义字段各自一致。新计划嵌入完整有序的参考相对间隔和来源信息，便于离线复验。请按来源许可处理这些数据。

| 配置 | 含义 |
|---|---|
| `rate` | 正数，或默认的 `reference`。按外生事件数计算 `(N - 1) / 首末跨度秒数`，依驱动分别是 requests/s、turns/s 或 sessions/s。 |
| `method: scale` | 等比例缩放父计划间隔，只有一份候选。默认速率且未提供外部参考时原时间不变。 |
| `method: bootstrap` | 在参考的正间隔序列上均匀、有放回地抽取长度为 `block_gaps` 的连续块，末块按需截短，不循环取值。块长默认 1。 |
| `seed`、`budget` | bootstrap 使用 NumPy PCG64，默认 seed 0，默认 128 次提案，最多 4,096 次。满足全部约束后按间隔 KS、W1、提案序号依次取最小。 |
| `bounds` | 指标名到闭区间 `[下界, 上界]` 的映射。逐项检查最终微秒时间表，未指定的指标允许变化。 |
| `bin_us` | 突发统计的分箱宽度，默认 1 秒。从首事件对齐，到末事件所在箱为止，保留空箱与最后一个可能不完整的箱。 |

父计划按时刻排序，同刻按 ID 排序。保持首时刻和原有同刻分组。目标跨度按速率取最近整数微秒，恰在中点取偶数。累积间隔按该跨度一次舍入，拒绝产生新同刻组的候选。若对取整偏差敏感，可给 `bounds.rate` 设容许区间。

- `gap_ks` 和 `gap_w1_us` 对比最终计划与未缩放参考的全部相邻间隔，包含零间隔。`p99_us` 是实际间隔的 nearest-rank P99。
- `peak` 是单箱最大事件数。`fano` 是箱计数的总体方差除以均值。`acf1` 为相邻箱去均值后的乘积和除以全部箱的离差平方和，零方差时为 `null`。
- Session、Turn 驱动只改变相应外生起点。闭环的内部到达仍由依赖与实际完成触发。外部请求参考和下述 Prefix 选项仅支持 Request 驱动。暂不支持显式 `initial_state` 或按时间分段约束组成的 `composition_field`。

## 约束相同前缀的回访时间

先完成[多层树实验](PREFIX_CONTROL.md#多层树与滑窗工作集实验)中的 `rag-family`，沿用该节的 `out`。以下命令使用真实 SQuAD 文本构造的六分支输入。

```bash
agentgen retime "$out/family/tree_6/artifact" configs/workloads/retime-prefix.yaml \
    "$out/nearby" --report "$out/nearby.json" --summary
agentgen validate "$out/nearby" --summary
```

[配置](../configs/workloads/retime-prefix.yaml)要求每秒 8 次计划到达，至少 75% 的重复访问距上一次相同前缀不超过 1 秒，峰值工作集不超过 7,808 Token。所有请求都需要完整、精确、同一 Tokenizer 的输入 ID，长度至少为 `prefix_tokens`。

- `within_window_fraction` 用前 `prefix_tokens` 个 ID 完全相同来判定回访，分母排除首次访问。间隔等于 `window_us` 也计入。无回访时该比例不可用。
- `peak_tokens`、`p95_tokens` 在每个不同到达时刻 `t` 对 `(t - window_us, t]` 内的完整输入页按累计前缀路径去重，同刻一起计数。每页 `page_size` 个 Token，默认 16。页尾残段不计。该统计只衡量潜在复用与工作集，实际缓存命中还受运行时影响。

## 失败与复核

CLI 失败退出 2。跨度不足以容纳全部不同微秒时刻时返回 `proven_infeasible`。等比方案违约为 `violated`，缺少必要证据为 `unavailable`。抽样预算内没有合格候选为 `search_exhausted`，可检查 `details.miss_counts` 和存在时的 `closest`。搜索耗尽不能证明无解。不会为未满足约束的结果发布新 Artifact。

输出须为输入目录之外的新路径。`manifest.json` 中 `starts` 和 `plan.arrival` 是当前计划。`plan.spec` 和原选样诊断描述初始构造。`plan.retiming` 保存直接父清单摘要、原时刻、参考、采样块位置、算法版本、搜索记录及实测值。Artifact 和 Canonical 读回时依据保存的选择重建时间表、复算指标和硬约束。复核不重新搜索，也不独立认证来源或证明全局最优。
