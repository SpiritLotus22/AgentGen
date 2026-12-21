# 从同一批完整会话构造对照

`agentgen panel` 抽取完整 Session，生成行为变体，并比较实际分布。适合先检查“取样丢了多少长会话”和“只缩短外部工具耗时会把请求挤得多密”。它不执行推理。需要目标约束、搜索与最终 Artifact 验证时，见 [generate 和 validate](USAGE.md)。

## 离线跑一个例子

在仓库根目录安装 `report` 依赖后执行。第一条命令创建环境，其余命令只用本地数据。

```bash
uv sync --frozen --extra report
source .venv/bin/activate
python examples/panel.py
```

[合成例子](../examples/panel.py) 创建 64 个带符号前缀的多轮会话，使用[同一份 YAML](../examples/panel.yaml)抽出 48 个。输出目录中有 `corpus/`、`panel.png` 和 `panel.png.json`。固定示例选到 168 条请求。默认参考时钟的 10 秒峰值是 39 条，同级工具改为串行后是 38 条。该例只验证结构和时钟。

已有 FreeInference 因果分区时，可以直接换成自己的路径。

```bash
mkdir -p outputs
run=$(mktemp -d outputs/panel-XXXXXXXX)
agentgen panel data/processed/fi-causal-09 examples/panel.yaml \
  --figure "$run/panel.png" --summary
```

`--figure` 支持 PNG、SVG 和 PDF，自动在同名文件后附加 `.json` 保存完整结果。图中最多放六个有名称的变体。只要数值时省略 `--figure`，可用 `--report` 指定新文件。CLI 检查路径冲突和已有文件。报告含配置、版本及摘要，不写出请求、原文和 Session ID。配置名称本身会显示在图和报告里。

## 先检查取样

- 输入为一个能通过 [compile_sessions](BEHAVIOR.md) 检查的完整执行 DAG 分区。普通长度数据应省略 `page_tokens` 以及前缀控制。累计前缀需要 prefix-runs 数据和显式的页大小。载入和编译以整个分区为单位，`count` 不会减少读入量。
- `context_limit` 检查每个请求的计划 ISL + OSL。默认 `reject` 在原始总体中出现一次越界就停止。显式 `exclude_session` 会去掉包含越界请求的整条会话，报告所有被排除的会话和请求数。合格样本不足时报 `infeasible`。
- `seed` 提供时按固定版本标记、seed 与 Session ID 的规范 JSON 的 SHA-256 排序，冲突按 ID 打平。省略时保留编译后的顺序。先过滤，再从 `offset` 开始无放回取 `count` 个，数量省略时取余下全部。相同总体和 seed 可以按不重叠区间切分，换 seed 无法保证不重叠。
- `selection.session_key` 标识数据版本和有序会话 ID。它用于核对两组成员及次序。内存 `CorpusData` 没有持久化 revision，须额外保存上游输入摘要。`semantic_hash` 覆盖完整统计和配置，图形编码不参与计算。
- 图第一行按请求比较原始总体和选中样本的输入、输出长度。`cdf_gaps` 给出两个经验累积分布的最大绝对距离、最早达到最大值的位置和样本减总体的有符号差。相同数值一起累计。`requests_per_session` 每个 Session 计一次。这里的差值衡量有限样本偏差，没有假定两组独立，也不产生显著性检验结果。原始总体含主动排除的会话。

## 按分布和尾部条件寻找样本

[条件抽样示例](../examples/panel-match.yaml) 同时检查五个条件。输入和输出长度的最大累积比例差各不超过 0.05，每会话请求数的差不超过 0.10，两侧长度的 P99 绝对相对误差各不超过 0.10。

```bash
agentgen panel data/processed/fi-causal-09 examples/panel-match.yaml --summary
```

`match` 需要显式 `count`、`seed`、正整数 `budget` 和至少一个条件，要求 `offset` 为零。按 seed、seed + 1 依次尝试，保留第一份同时达标的完整会话样本。CDF 与 P99 的参照均为过滤前总体，分位数使用经验逆 CDF，比较使用整数计数和十进制容差对应的有理数。相对误差分母为零报 `unavailable`。不含样本的受检指标不会通过。预算耗尽报 `search_exhausted`，不输出部分图形，不证明数学不可行。每次失败可能违反多项，逐项失败数不能相加当作尝试数。

用 Python 对接下游时，`from agentgen.panel_report import choose_panel`，再调用 `panel, search = choose_panel(source, config)`。配置可以用 YAML 读出的字典。只有原始样本特征进入选择，参考时钟、变体与任何服务结果都不参与。配对实验应共享同一份返回的 panel。条件抽样会改变会话被选中的概率，不能把该样本当成总体的简单随机样本。不同目标对未受约束的属性可能产生影响。

## 改变等待，同时保留长尾

```python
from agentgen.api import Behavior, Corpus, compile_sessions
from agentgen.session_panel import select_sessions

source = compile_sessions(Corpus("data/processed/fi-causal-09"), page_tokens=512)
panel = select_sessions(source, count=48, seed=20261221,
                        context_limit=524288, on_overflow="exclude_session")
baseline = panel.case()
fast = panel.case(tool_scale="1/10")
serial = panel.case(Behavior(tool_lanes=1))
assert baseline.session_key == fast.session_key == serial.session_key
print(fast.report()["changed_tools"])
```

`tool_scale` 和 `think_scale` 分别乘每个原始工具等待和相邻 Turn 的间隔。非负十进制或分数字符串按有理数计算，四舍五入至整数微秒，半微秒向上。零保持零，极短正等待可能量化为零。已有的服务耗时不参与乘法。选择同一字段时固定值和非 1 倍率互斥。多 root 只计一次 Turn 转换。所有变体均从原始样本生成，后续请把 `case.plan` 交给 [SessionDriver](BEHAVIOR.md)，同时保留 `case.report()`。

图的后两行按工具、Turn 转换、含工具的 Session、有完整已知页的 Session 分别绘制。重合曲线合并，无法计算时显示 Unavailable。页身份重复代表复用潜力。`prefix_limit_tokens` 之外的页仍占空间。`tool_lanes` 只在释放条件相同的同级工具内增加依赖，无法推断全局工具资源争用。

## 参考时钟

`reference` 可省略。配置时按 `sessions_per_second` 生成 Poisson 外生启动，第一条在零时刻。所有变体共用同一组启动时刻，摘要见 `session_starts_sha256`。每次 LLM 调用占用固定 `service_us`，允许无限并行。外部节点按各自等待完成，依赖满足才释放后继。`peak_requests_10s` 是所有半开窗口 (t−10 s, t] 中就绪的最大请求数，含零输出请求。`ready_gap_us` 使用排序后的相邻就绪时刻之差。参考时钟用于观察会话结构产生的流量变化，无法预测排队、首 Token 时间或实际吞吐。

[返回 README](../README.md)
