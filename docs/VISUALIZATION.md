# 选样与变换可视化

`agentgen visualize` 和 `generate --figure` 使用可选依赖 `agentgen[report]`，支持 PNG、SVG 和 PDF。

## 使用

完成 [Azure 示例](../examples/azure.sh) 并安装 `report` 后，从仓库根目录执行。每次创建新的输出目录。

```bash
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
run=$(mktemp -d outputs/selection-XXXXXXXX)
agentgen generate configs/quickstart-azure.json "$run/artifact" --figure "$run/selection.png"
agentgen visualize "$run/artifact" "$run/selection.svg"
```

`--dry-run` 不生成 Artifact 和图表。若绘图失败但 Artifact 已发布，可修正绘图参数后单独执行 `visualize`。原 Corpus 搬家后用可重复的 `--source PATH` 指定位置，必须与原 revision 一致。

在同一 Bash 会话中也可以使用 Python API。

```bash
python - "$run" <<'PYTHON'
import sys
from pathlib import Path
from agentgen.api import plot_selection_report, selection_report

folder = Path(sys.argv[1])
report = selection_report(folder / "artifact", prefix=False)
plot_selection_report(report, folder / "selection.pdf")
PYTHON
```

输出以图为主；旁边的 `.png.json` / `.svg.json` / `.pdf.json` 保存图中的数值、来源行身份、选取次数及绘图设置，便于精确查到用了哪些记录，不包含原始文本或 Token payload。`--report FILE` 另存命令执行结果。

## 六张子图与颜色

每张图包含 ISL ECDF、OSL ECDF、ISL/OSL 散点、最佳历史 Prefix LCP ECDF、有限 block reuse-distance ECDF、参考 LRU 容量–miss ratio 曲线。

| 颜色 | 含义 | 计数单位 |
|---|---|---|
| 灰 | 当前构造器实际使用的候选请求，包含依赖闭包 | 不重复的来源 Request；不是 Session/Group 采样权重 |
| 蓝 | 被选择的原始请求，尚未应用此次 clone identity 政策和内容变形 | 选择 occurrence；有放回采样的重复项分别计数 |
| 橙 | 最终 Artifact 请求 | 最终 Request；反映显式变形和 clone identity 政策 |

没有长度变形时蓝、橙 CDF 可以重合。散点重合时显示蓝点并注明 final 与 selected 相同；有差异时橙色空心圈显示最终位置。散点每层最多画 10,000 个点，CDF 使用报告中该层的所有行。

新构造保存真正交给求解器的候选 ID。旧 Artifact 未保存候选池时，灰色明确标为 `Source background`，表示原 Corpus 在过滤前的背景；不会通过重新运行随机采样来猜测当时的候选。新报告按 `(Corpus revision, source request ID)` 和请求 lineage 关联记录，兼容旧 Session 包两个 ID 列表顺序不一致的情况；不一致、重复、缺失的 selection 映射会报错。

长度优先使用 `planned_*_length`，否则使用 canonical input/output length，与构造目标的统计口径一致。不同来源 Tokenizer 可能不同。CDF 分母是已知值数量，图例给出 known/eligible；缺失长度保持 unknown。均值画竖线或区间，quantile/CDF 画规定位置，只有给出完整目标曲线才能把它解释为完整 CDF。当前只叠加无条件、未按 provenance 过滤的 request 口径长度 mean/quantile/CDF 目标；其余约束继续在 Artifact 验证中检查。

## Prefix 与 Cache 的解释

Prefix LCP 是相对先前请求的最佳可复用前缀长度。Reuse distance 按 block 身份及累计历史计算；首次访问作为 cold，单独显示比例，不写成距离零。LRU 曲线以 block 数为容量、初始缓存为空；容量单位不是 bytes，图中也未模拟驱逐策略之外的服务系统行为。

这三种指标都依赖访问顺序。原始候选使用 source arrival time，跨源和相同 timestamp 用 revision/ID 排序；这是可复现的参考顺序。选中源请求使用最终请求的参考顺序，但保留原 Prefix 身份；最终层使用 clone/变形后的身份。Request arrival 模式按计划 starts 排序，causal 模式使用 Artifact 请求顺序并注明实际运行顺序未知。

只有已知的 Prefix 访问进入 cache 模拟；部分请求未知时图例显示覆盖率，曲线表示已知访问组成的参考流。未知访问可能改变真实缓存状态，因此该曲线不能外推为完整运行时命中率。Azure 无 Prefix identity，会显示 unavailable。Token 序列缺少 Tokenizer 身份时也不会凭相同整数制造共享。只有 ContextRelation 而没有内容身份，不会自动生成 Prefix。带 warmup/offset 的 Artifact 图展示完整计划输入，包括 warmup，不自动等同于运行时测量子集。

## 资源范围

- `--max-rows` 默认 100,000：最终请求和选中 occurrences 必须完整且不超此值；每个源的灰色背景最多展示这么多条。新候选按稳定 ID hash 截取，旧来源背景用固定 seed reservoir；图中明确标注 display sample。
- Prefix/cache 每层最多分析 5,000 个请求；`--max-prefix-blocks` 默认 500,000，分别限制加载的 block/token 数与展开后的访问数。超过范围显示 unavailable，ISL/OSL 图仍可用；不会把抽样访问流画成完整数据的 cache 曲线。
- `--capacities 0 1 4 16 ...` 指定参考 LRU 的 block 容量；`--no-prefix` 仅生成长度与选样信息。
- Artifact 仍使用现有完整加载与验证路径，因此 row/block 限额不是进程内存的硬保证；大 payload 实验应使用有界 Artifact。

## 变换什么时候发生

`generate` / `construct` 先形成候选并求解有限选择，再加载所选源请求、按 clone policy 创建 occurrence、合并结构，然后按 `spec.transforms` 的声明顺序应用变形。每次变形后检查数据一致性，全部完成后重新验证最终有限目标、结构及 execution profile，再生成外生时间并写 Artifact。

当前这条构造路径支持 `time`、`inject_prefix`、`suffix_resize`、`output_resize`。只设置目标均值、CDF 或相关性会触发选择，不会自动裁剪、补长或注入 Prefix。长度/内容变形必须显式配置；缺少内容表示、上下文依赖无法合法处理或变形后目标不满足时，会明确失败。允许近似产物必须显式开启，并保留 violated 状态。

目标 Tokenizer 的重新编码与经验补全属于单独的显式准备步骤；当前 `length_policy=retain_source_semantics` 不在构造过程中自动重新 tokenize。源 Corpus 不被变形覆盖；最终请求保留来源与 derived/sampled/synthetic provenance。
