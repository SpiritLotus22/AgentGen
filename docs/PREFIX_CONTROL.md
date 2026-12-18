# 多维 Prefix 控制

如何把相同的请求变成不同的缓存压力？先决定共享到哪个 Token、分成多少支、每支承载多少请求。再给定同一组到达时刻，决定重复访问之间穿过多少个不同前缀、间隔多长时间。两步分别在构造完成和排程完成后核对硬目标。

## 多层树与滑窗工作集实验

准备本机 [SQuAD validation 和 Qwen Tokenizer](TOKEN_TRACE.md) 后，在仓库根目录激活环境。以下命令构造六份独立 Artifact，其中三份是指定树形的对照组。再对三份树形和五个调度变体进行复核。

```bash
mkdir -p outputs
out=$(mktemp -d outputs/prefix-lab-XXXXXXXX)
rev=7ae557604adf67be50417f59c2c2f167def9a775
agentgen generate configs/radix/squad.json "$out/qa" --summary
agentgen rag-family "$out/qa" configs/radix/prefix-trees.yaml "$out/family" \
    --tokenizer-dir "data/tokenizers/Qwen2.5-0.5B-Instruct/$rev" \
    --tokenizer-revision "Qwen/Qwen2.5-0.5B-Instruct@$rev"
agentgen validate "$out/family" --summary
python examples/prefix_lab.py "$out/family" "$out/lab"
python scripts/data/verify_prefix_lab.py "$out/qa" "$out/family" "$out/lab"
```

[实验脚本](../examples/prefix_lab.py)按[固定配方](../configs/radix/prefix-trees.yaml)设置目标，输出 `lab/summary.json` 和各点的排程目录。脚本失败时检查失败点与已生成的中间文件，只有全部通过才写汇总。已有可信的 [SGLang 0.5.6 解释器](CACHE_STUDY.md)时，在运行脚本时加 `--python "$engine"`，或在同一工作目录另执行下列命令。页长为 16 Token，比较 2,048、4,096、8,192 Token 与不限容量四档。

```bash
agentgen cache-study "$out/lab/cache.json" "$out/lab/cache" --python "$engine"
python scripts/data/verify_cache_study.py "$out/lab/cache"
```

- `tree_6`、`tree_2x3`、`tree_3x2` 逐条固定问题、段落集合、输入长度、参考答案预算及时间。用不同段落排列改变[实际 Token 分叉](RAG.md)，核对前 256 个 Token 划分的成员组。
- `small`、`medium`、`large` 使用 `tree_6` 的同一 Trace，固定全部 315 次非首次访问的距离为零，控制 1 秒内工作集的峰值。
- 将 `medium` 与 `distance_2`、`distance_5` 比较。后两组分别有 313 次复用落在目标距离，另两次按最后一轮的实际访问单独设目标。重排会改变工作集和单个请求的到达时刻。

## 单层长文档对照

在仓库根目录使用已激活的环境。按 [Token Trace 说明](TOKEN_TRACE.md) 准备固定的 SQuAD 1.1 validation 和 Qwen Tokenizer 文件。已有匹配文件可以直接离线执行。脚本重新校验文件 SHA256，不需要预先构建 Corpus 或下载模型权重。

```bash
mkdir -p outputs
run=$(mktemp -d outputs/forks-XXXXXXXX)
python scripts/data/prefix_experiment.py "$run/example" \
  --config configs/radix/document-forks.json --seed 20261216
python scripts/data/verify_prefix_experiment.py "$run/example"
```

[实验配方](../configs/radix/document-forks.json)中，每个标题保留不同段落的首个记录，按 seed 和 SHA256 排序挑选标题与问题。每次保留一篇文章的所有入选段落。用完整段落构造公共头，按估计 Token 长度与目标的绝对差遍历边界，在容差内找出尾部轮转后首 Token 不同的分支。每个分支依次分配 `branch_counts` 个问题。重新定位参考答案、完整重分词，并在最终 Token Trace 上逐篇检查真实分叉和分支计数。文本为派生内容，使用 [SQuAD 1.1 / Wikipedia 的许可与归属](../data/source_metadata/squad/SOURCE.md)。Poisson 到达由实验生成，速率 5 请求/秒。输出预算来自第一条标注答案。

| 配方位置 | 可改参数 | 作用 |
|---|---|---|
| `layouts` | `depth_tokens`、`tolerance_tokens` | 每篇文档的实际分叉深度须落在目标 ± 容差内。段落边界可能使某些深度不可达 |
| `layouts` | `branch_counts` | `[4,4,4]` 变为 `[8,2,2]` 增强热点，改为 `[3,3,3,3]` 增加分支。各档总数须相同 |
| `schedules` | `mean_reuse_distance` | 只改变第一个布局的排程。示例中 `[0,0]` 聚集、`[8,8]` 轮转 |
| `schedules` | `within_window_fraction`、`reverse_within_window_fraction` | 对正序与反序的短时间复用占比分别设硬区间。共同使用 `within_us` |

读取 `experiment.json` 的总状态与各点的 `status`、`paired`。`data` 指向原始 `corpus/`、`artifact/` 和 `tokens/` 所在目录，`directory` 指向该点的 `control/` 所在目录。布局之间逐条固定身份、ISL、参考答案预算、组和原始时刻。答案在文本中的位置可能改变。排程点使用第一份 Trace，保留全体输入及时间槽，允许单个请求改换时刻。原 Artifact 的 `starts` 保持原值，其他与请求时刻绑定的约束须按新排程另验。

## 对现有 Token Trace 排程

使用 `agentgen prefix-control TRACE CONFIG OUTPUT`。接受独立、Request 驱动的 [Token Trace](TOKEN_TRACE.md)。带依赖的请求不可重排。原样保留 `real`、`symbolic`、`length` 模式标记。合成 ID 的匹配只能说明物化后输入的关系。下面的[时间配对配置](../configs/radix/time-pair.json)使用上一步生成的第一个布局。

```bash
trace="$run/example/point-00/tokens"
agentgen prefix-control "$trace" configs/radix/time-pair.json "$run/pair" \
  --report "$run/pair.json"
python - "$trace" "$run/pair" <<'PY'
import sys
from agentgen.api import read_prefix_order

for reverse in (False, True):
    rows = read_prefix_order(sys.argv[1], sys.argv[2], reverse=reverse)
    print(reverse, len(rows), sum(row["input_length"] for row in rows))
PY
```

Python 构造入口为 `agentgen.api.control_prefix(trace, config, destination)`，`config` 可传字典或 `PrefixControl`。成功后在新目录保存 `manifest.json` 和 `schedule.jsonl`。排程文件只存请求 ID 与微秒时刻，保留 Trace 用于取回输入。读取器检查配对哈希、时间槽和全排列，重算目标及参考页指标。`reverse=True` 要求配置过反向目标，按逆序读取请求 ID 并重新套用**递增时间槽**，同刻按文件顺序打破并列。输出含完整输入 ID，请按原始数据许可管理。

## 指标如何解释

`anchor_tokens`、`prefix_tokens`、`within_us` 必填。设置 `0 ≤ anchor_tokens < prefix_tokens`，窗口为非负整数微秒。其余目标可单独指定或组合，区间两端均包含。省略全部目标时保留原排程并输出统计。

- 以开头 `anchor_tokens` 个 Token 分组，0 表示统一根。`branch_depth_tokens` 是每组所有成员的完整公共前缀长度区间。`fanout` 是该处分出的不同边数，提前结束算一条终止边。单成员或整组完全相同的输入没有分叉，两项均为 `null`，无法满足要求每组都有分叉的目标。
- 每个前缀身份由同一 Trace 的前 `prefix_tokens` 个实际 Token 确定，跨来源仅比较同一目标词表下的实际输入。过短时拒绝整份 Trace。`hot_counts` 是这些身份各自的请求次数，按降序精确匹配。`top1_request_fraction` 的分母为全部请求。
- `shared_input_fraction` 的分子是输入按 Token 字典序排序后相邻 LCP 之和，分母为全部输入 Token。分叉、热度和共享比例是固定样本的条件。CLI 重排无法改变它们，改变布局请运行上面的真实文本构造脚本。
- 每个身份第一次访问记为 `cold`。对其余访问数 `reuses`，计算与上一次相同身份之间经过的不同身份数，给出 `distance_counts` 和 `mean_reuse_distance`。时差不超过 `within_us` 的次数除以 `reuses` 得到 `within_window_fraction`。没有重复访问时均值和占比均为 `null`。
- 若设置 `reverse_within_window_fraction`，同时验证反向时间目标。反转将每对连续访问对应到同一对请求，二者之间的身份集合不变，故完整距离直方图相同。时间槽间隙可以不均匀，映射后的时间差可能不同。正反向会改变访问顺序和具体请求的到达时间。
- `distance_counts` 约束非首次访问的完整直方图，键为非负整数距离，值为正整数次数，省略的距离要求为零。`p95_reuse_distance` 给出 P95 的整数闭区间。仅约束分位数时，其他距离的比例可变化。
- `working_set.window_us` 为正整数。每个不同的到达时刻 t 统计一次 `(t - window_us, t]`，同刻请求一起计入。将窗内所有输入的**完整页累计路径**去重后乘 `page_size`。共享的祖先只算一次，相同内容在不同父节点下分别计数。覆盖整条输入，包括单次出现的页，排除不足一页的尾部。此处不按 `prefix_tokens` 截断，也不受容量裁剪。均值和 P95 按这些窗口等权计算，P95 使用 nearest rank。
- 设定 `working_set.peak_tokens`、`working_set.p95_tokens` 可对正序排程施加硬区间。逆序配对会另外报告其实际工作集。超过 `page_size × capacity_pages` 的窗口数见 `over_capacity_windows`。工作集描述计划输入的页需求，不能推出实际显存占用或运行时命中。
- `reference` 采用 [Radix 冷启动串行叶页 LRU](TOKEN_TRACE.md)，默认 `page_size=16`、`capacity_pages=512`。只计算完整输入页的参考复用。模型没有时间过期机制，不能用它测 TTL、TTFT、吞吐或线上命中率。`runtime_cache_hit` 保持 `null`。

## 搜索与失败

例如，下面的 YAML 可用于上述 `$out/family/tree_6/tokens`。其他样本需要按自己的复用次数调整直方图，或只给 P95 和工作集范围。

```yaml
anchor_tokens: 0
prefix_tokens: 256
within_us: 1000000
page_size: 16
capacity_pages: 256
distance_counts: {"1": 2, "2": 313}
p95_reuse_distance: [2, 2]
working_set:
  window_us: 1000000
  peak_tokens: [5200, 5600]
  p95_tokens: [4000, 4400]
```

指定直方图、P95 或工作集时使用 `prefix-waves-random-swap-v2`。在四个基础顺序后，按不同宽度分批轮转前缀身份，优先尝试目标距离加一对应的宽度。有工作集要求时，还尝试逆序与同身份内按长度升降排序，再搜索交换。完整页路径只建立一次，每个候选用滑窗增减页引用。直方图误差是需要改动的复用次数，工作集误差以 Token 计。配置、基线、实际值和差距可在报告的 `config`、`baseline`、`actual` 和 `gaps` 中查看。

默认 `candidate_budget=256`、`seed=0`。依次尝试原排程、分组、轮转和固定哈希打乱，随后用 Python `Random(seed)` 交换当前最好排列中的两个位置，每 32 步尝试一次全排列打乱。按到硬区间的绝对差之和比较候选，距离差按最大可能距离归一化。只有每个约束都命中才发布。使用内存加载有限 Trace，每个候选按请求数 N 进行 O(N log N) 距离计算。重建请保存输入、配置、版本和实际排程。

| 状态 | 含义 |
|---|---|
| `satisfied` | 所有指定的有限样本条件满足，CLI 退出 0 |
| `invalid_spec` | 配置字段、范围或格式错误 |
| `unavailable` | 缺少独立请求、足长输入或可定义的复用样本等条件 |
| `proven_infeasible` | 固定 Trace 的结构不符、直方图总数或距离超出支持范围、工作集目标无法按页对齐或超出可用页量等 |
| `search_exhausted` | 在预算内未找到满足条件的排程，查看 `actual` 和 `gaps`。文档配方未找到合适的段落布局也可返回此状态 |
| `violated` | 配对不变量或复核失败 |

失败时 CLI 退出 2。实验脚本保留已构建的中间点供排查，以整份实验报告判定跨点是否通过。
