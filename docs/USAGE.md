# AgentGen 使用指南

`calibrate`、`sweep` 及 Agent 分区准备方法见 [目标设计与受控实验](EXPERIMENTS.md)。

## 数据与产物

处理链为：公开原始文件 → Adapter 审计与归一化 → 不可变 Corpus → 有界候选与有限约束采样 → Artifact → validate/export/replay。Corpus 适合列扫描和元数据查询；Artifact 保存实际选择、变形、外生时间、约束验证和来源。Reference 验证所引用 Corpus 的 revision/hash；Portable 必须自包含且满足 Dataset 的再分发权限。

配置文件支持 JSON 或 YAML。路径相对于启动命令的工作目录解析，**不会自动相对于配置文件目录解析**。推荐从项目根目录执行 README quickstart，或将 `sources` 写为绝对路径。

| 路径或变量 | 作用 |
|---|---|
| download/import/generate/export 的 output 参数 | 显式选择实际数据及产物目录 |
| `AGENTGEN_DATA_DIR` | 设置 `agentgen list` 和 `agentgen catalog` 的默认扫描目录；不会重写配置中的 sources |
| `AGENTGEN_TEMP_DIR` | DuckDB spill 目录；默认位于 Corpus 父目录的 `.tmp` |
| `TMPDIR` | Python/外部依赖的临时目录；运行前创建该目录 |
| `UV_CACHE_DIR` | uv 安装缓存，由 uv 管理；AgentGen 不自动下载 Tokenizer |
| `MPLCONFIGDIR` | 可选 matplotlib 报告缓存，建议设为项目 `.cache/matplotlib` |
| `--report FILE.json` / `FILE.md` | 机器可读 JSON，或嵌入完整 JSON 的 Markdown 报告 |

仓库默认忽略 `data/`、`artifacts/`、`.cache/`、`.tmp/`。本地 Tokenizer 文件和真实 Payload 应保留在这些目录，避免将原始用户文本、Token 或大数据提交 Git。下载命令必须指定版本和明确大小上限；校验 SHA256 能防止版本标签与实际文件不一致。

## 本地请求数据

`agentgen import local INPUT OUTPUT --revision VERSION` 适用于独立请求。CSV 和 JSONL 使用 UTF-8，一条记录对应一条请求。可对照[示例 CSV](../examples/requests.csv) 和[示例 JSONL](../examples/requests.jsonl)。示例使用合成长度，没有实测到达。推荐将自己的数据放在 `data/raw/` 下。

| 字段 | 含义 |
|---|---|
| `id` | 必填、唯一、非空字符串，建议先在本机匿名化。原值保存在 `source_id` |
| `input_length` | 必须有此字段，表示完整输入 Token 数，含共享部分 |
| `output_length` | 必须有此字段，表示源记录的输出 Token 数，不承诺实际生成量 |
| `provenance` | 可选，只声明两项长度的来源，支持 `observed`、`synthetic`、`unknown`。默认未知 |
| `observed_arrival_us` | 可选，同一时钟域的实测到达时刻，单位为微秒。模拟到达请配置 `arrival` |

长度、时刻均为非负 int64。CSV 空单元格和 JSON 的 `null` 表示未知，0 是有效值。JSON 数值请使用整数。缺失长度可入库，构造时仍需满足目标与执行配置。额外字段、重复 ID、空行或无效记录会导致导入失败，不会静默删行。含文本、Token 或 DAG 的数据请使用 `prepare` 与 [IR 合同](SCHEMA.md)。

- **控制长度**。从 [local.yaml](../configs/workloads/local.yaml) 起步，改 `sources`、`requests` 和输入均值。示例使用每秒 2 次请求的 Poisson 到达。把硬目标换成适合自己数据的值，再用 `explain` 检查候选范围。
- **保留实测到达**。有到达时间的文件可导入到 `data/processed/local-recorded`，使用 [local-recorded.yaml](../configs/workloads/local-recorded.yaml)。模板抽取 4 个请求，将最早到达平移到 0，保留选中请求之间的时间差。任何选中行缺少时刻都会失败。

导入记录原文件 SHA-256、版本和审计摘要。同一目录只能复用相同导入配方。改变文件、版本或 `--limit` 后请指定新目录。默认不授予再分发许可，生成的 Reference Artifact 依赖本机 Corpus，不能直接导出 Portable 或 Canonical。

## CLI

`agentgen --help` 和 `agentgen COMMAND --help` 给出当前参数。可使用 `.venv/bin/agentgen`，或在已安装环境使用 `python -m agentgen`。

`import`、`explain`、`generate`、`calibrate`、`validate`、`export`、`replay`、`retime`、`fidelity`、`results`、`cache-results`、`aiperf-results` 和 `compare-runs` 在终端显示简短 JSON，管道和文件重定向输出完整 JSON。用 `--summary` 或 `--full` 可显式选择。摘要保留状态和关键计数，`--report` 始终保存完整结果。需要精确诊断时查看 `--full` 下的 `attempts`、`candidate_obstacles`、`selection_result` 或 `target_validation`。

请为报告、图表和自动生成的附属文件选择新路径，放在 Corpus、Artifact 和导出目录之外。比如 `generate CONFIG run/sample` 会使用 `run/sample.report.json`，Design 还会写 `run/sample.calibration.json`。额外报告可用 `--report run/check.json`。路径冲突时 CLI 退出 2，错误信息写到标准输出。Shell 的 `>` 会在 CLI 启动前截断文件，需保护旧文件时请使用 `--report`。

| 命令 | 输入与作用 |
|---|---|
| `list` | 默认列出 Adapter 与目录。用 `--summary` 按来源统计，`--source NAME` 过滤，`--data-dir DIR` 指定父目录 |
| `catalog` | 扫描请求及其输入序列的元数据。按能力、场景或输入长度找匹配的 Corpus |
| `explain CONFIG` | 预检 WorkloadSpec 或 Design 的候选、支持范围和冲突，按配方给出诊断 |
| `download SOURCE URL OUTPUT --revision REV` | 有界公共文件下载，支持 `--sha256`、`--max-bytes` 和已校验本地复用 |
| `import SOURCE INPUT OUTPUT --revision REV` | 审计并导入，别名 `ingest`。结构来源按完整 Session 截止。文本可选 `--tokenizer-dir` 和 `--tokenizer-revision` |
| `token-trace ARTIFACT OUTPUT --mode MODE` | 指定本地 Tokenizer 目录和版本，导出可核验的输入 ID。见[完整示例](TOKEN_TRACE.md) |
| `rag-family ARTIFACT CONFIG OUTPUT` | 用固定 Tokenizer 和 SQuAD 问答构造逐请求等长的文档顺序对照，`prefix_trees` 可添加多层分叉，见 [RAG 实验](RAG.md) |
| `prefix-control TRACE CONFIG OUTPUT` | 固定物化请求和时间槽，约束[复用距离直方图及滑窗工作集](PREFIX_CONTROL.md)，读回时重算 |
| `retime ARTIFACT CONFIG OUTPUT` | 固定内容和顺序，[重采样外生到达时间](RETIME.md)。用 `--reference CORPUS` 引入观测请求间隔 |
| `cache-study CONFIG OUTPUT --python ENGINE` | 使用受信任的独立 Python 对照 [SGLang CPU 与参考树](CACHE_STUDY.md) |
| `radix TRACE OUTPUT` | 固定请求和外生时间槽，比较四种访问顺序及不同页容量的离线匹配 |
| `prepare INPUT.json OUTPUT` | 验证已有 canonical JSON 并写 Corpus；不替输入推断缺失信息 |
| `inspect PATH` / `audit PATH` | 查看清单或 Dataset 审计、许可证与限制 |
| `query CORPUS SQL` | 单条只读 SELECT；`--memory-limit 2GB --threads 4` 可调；禁用文件和网络 SQL 函数 |
| `stats PATH` | Corpus 列式统计，或 Artifact 的实际结构/时间/Prefix 统计；可选 `--figure FILE.svg/.png/.pdf` |
| `generate CONFIG OUTPUT` | 支持 WorkloadSpec 和 Design 两种配置，构造有限 Workload；`--seed` 同时覆盖 target 和 arrival seed；`--dry-run` 只查看候选与计划；`--figure FILE` 在产物生成后绘制选样对比 |
| `visualize ARTIFACT OUTPUT.png/.svg/.pdf` | 候选、选中原始请求、最终请求的彩色 CDF/散点及 Prefix/cache 参考图；`--source PATH` 可定位搬迁后的原 Corpus |
| `validate PATH` | 校验完整性与结构。Artifact 和带构造计划的 Canonical 会重算最终有限 Workload 的目标与多样性 |
| `export ARTIFACT OUTPUT --format canonical\|portable\|aiperf` | 导出消费格式；AIPerf 支持 length/prefix 模式及显式有损政策 |
| `compare LEFT RIGHT` | 比较有界 Corpus/Artifact 的分布、来源与规模 |
| `fidelity REFERENCE CANDIDATE` | [比较有限样本特征](FIDELITY.md)，用 `--config` 标记实验变量、检查保持项。支持 Corpus、Artifact、Canonical 和独立 real Token Trace |
| `results-header PATH --kind measured --backend NAME --run-id ID` | 生成绑定到原负载的[运行日志首行](RESULTS.md)。合成记录使用 `--kind synthetic` |
| `results PATH LOG OUTPUT` | 按请求 ID 导入规范化日志，保留缺失、取消、失败与未执行记录。CPU 回放可直接加 `--results OUTPUT` |
| `aiperf-results EXPORT LOG OUTPUT` | 导入由 `export --format aiperf --bind-results` 创建的投影所对应的 [AIPerf 原生日志](RESULTS.md#aiperf-原生日志)。指定 `--backend`、`--run-id` 和 `--kind` |
| `serving ARTIFACT TRACE OUTPUT` | 指定 `--backend sglang` 或 `--backend vllm`、`--model` 和 `--context-limit`，离线导出[真实 Token 请求包](SERVING.md)。加 `--stream` 请求 SSE 和分帧计数。支持 `--summary` 和 `--full` |
| `cache-results ARTIFACT TRACE STUDY OUTPUT` | 指定 `--case`、`--page-size`、`--capacity-tokens`，复核原顺序下的 SGLang CPU 缓存匹配记录 |
| `compare-runs LEFT RIGHT` | 在同一工作负载上计算逐请求差值，报告双方的指标覆盖率、吞吐和配对缓存比例 |
| `explore PATH --session ID` | 查看指定 Session 的 Turn/Event/Edge；输出省略 Payload |
| `family CONFIG OUTPUT` | 配置包含 `base` 和非空数组 `points`。每个点按 `arrival.rate` 这样的路径覆盖参数，同一点的路径不能互相包含。用 `{}` 保留基线 |
| `replay PATH DURATIONS.json` | CPU 回放 Artifact 或已验证执行配置的 Canonical。按 Event/Request ID 注入非负整数微秒，或用 `--service-us 1000` 替代映射文件。默认使用保存的到达驱动，Session 可指定 `--policy fixed_active --population N` |

`stats`、投影 `query`、大数据候选扫描不会展开全部 Token。`query` 会将查询结果返回给调用方，因此大表查询应使用聚合、必要列、过滤或 LIMIT，避免 `SELECT *` 将全部结果转换为 Python 行。`Corpus.load()` 默认最多 100,000 请求；大 Corpus 应使用 `scan()` 或 `load_selected()`。大规模结构化采样需要显式选取有界、依赖闭合的 Corpus 分区。

`query` 的 JSON 含 `columns[].arrow_type` 和 `scalar_encoding`。整数 Decimal（例如整数列 SUM）转换为 JSON 整数，带小数的 Decimal 转为精确字符串，日期采用 ISO8601，bytes 采用 hex；不会为了 JSON 输出把精确 Decimal 静默转为 binary64。调用方应依据列类型还原需要的数值。

### 查看本地 Corpus

```bash
agentgen list --summary
agentgen list --source azure
agentgen list --data-dir data/processed --summary --report outputs/catalog.json
```

`--summary` 读取可见子目录中的 manifest 并校验其摘要，不读取 Parquet。汇总按目录累加已存的 Request、Session 和 Turn 表行数。复制一个目录会增加行数，`distinct_revisions` 仍按版本去重。没有保存某张表时，行数为 0，不代表源请求不存在这一结构。缺少导入记录的目录归入 `source: null`。损坏的 manifest 将返回错误，完整分片与结构校验请运行 `agentgen validate PATH`。

```python
from agentgen.api import list_corpora, summarize_corpora

entries = list_corpora("data/processed", source="azure")
print(summarize_corpora(entries)["totals"])
```

### 筛选请求和复用索引

```bash
agentgen catalog --has text --has tokens --details
agentgen catalog --scenario agent --has prefix --has session --min-context 131072
agentgen catalog --source azure --min-context 4096
agentgen catalog --index .cache/catalog-v1 --scenario rag
agentgen catalog --index .cache/catalog-v1 --has text --details
```

每个条件都必须在同一条请求上成立。`matching_requests` 统计匹配行，`coverage` 统计匹配目录中所有请求的字段覆盖，重叠目录可重复计数。`--details` 给出路径和 revision。筛选结果只用于选库。构造时仍需指定 `sources` 和相应的请求过滤、采样粒度及依赖策略。

| 查询选项 | 实际判断 |
|---|---|
| `--has text` | 输入序列带 payload 引用及 observed / derived 的 text 或 messages 来源，包含已分词后仍保留原文的记录 |
| `--has tokens`、`--has blocks`、`--has prefix` | 分别检查 Token 表示、至少有一部分已知的符号块、任一非空前缀表示。无共享保证，未知尾部仍需处理 |
| `--has agent/session/turn/group/arrival` | 任选其一，例如 `--has session`，检查 ID 或观测到达时刻。只检查字段存在，未推断完整因果图 |
| `--has input_length/output_length`、`--min-context N` | 每侧优先 planned 长度，其次规范长度。阈值指 ISL ≥ N，排除未知值。不同 Tokenizer 和符号长度估计口径可能不同 |
| `--scenario agent/rag/chat/qa/code` | 按请求 task 或 workflow 标签匹配。coding_agent 同时计入 agent 和 code，qa 指阅读理解 |

直接查询会校验分片并读取列式元数据，不解码文本或 Token payload。首次指定 `--index DIR` 时建立覆盖全目录的本地快照，保存排序后的长度和布尔标记，文件夹须尚不存在。复用时检查索引摘要和当前 manifest 的 revision 集合，源分片完整性需另用 `validate` 检查。新增或替换版本后请使用新的索引目录。仅浏览版本可用轻量的 `list`。

### 在生成之前检查可行性

```bash
agentgen explain configs/quickstart-azure.json
agentgen explain configs/workloads/azure-long.yaml --seed 7
# 负例。目标桶需要 10 条，候选只有 1 条，退出码应为 2
agentgen explain configs/workloads/azure-capacity.yaml
```

`explain` 与生成共用候选扫描、完整单元、过滤、长度投影和部分必要条件。不会求解、导出负载或修改目标。若提供 `--report` 会写诊断报告。`attempts` 按显式配方列出目标单位、有效值、来源、均值或分位数支持范围，以及候选范围内的 `candidate_obstacles`。完整单请求、无放回、等权、无条件均值还能检查有限样本上下界。可识别同口径硬区间冲突、分位数缺口、部分直方图容量不足和计数限制。软目标不阻断。

- `planned` 表示至少一个配方可进入下一步，退出码 0。尚未验证联合可行性、时间策略、目标模型和实际有限样本。
- `proven_infeasible` 给出明确反例，作用域限于指定来源和过滤后的完整候选。
- `unavailable` 可能表示字段缺失，或只有局部候选或变形前的证据。请先看 `candidate_scope` 和 `suggestions`。没有可继续配方且失败原因不一致时返回 `partial`。这些状态均退出 2。

原生 `target` 使用 WorkloadSpec，顶层 `requests` 或 `sessions` 使用 [Design](EXPERIMENTS.md)。`generate` 按对应格式返回原生生成或校准报告。Design 仍只按配置授权的配方依次尝试。`--seed` 同时覆盖选样与到达。Python 入口为 `agentgen.api.catalog`、`explain` 和 `generate`。

### 生成统计图

运行 [Azure 示例](../examples/azure.sh) 后，可对前 1,000 条源请求绘图。图表是可选 `agentgen[report]` extra，不属于基础安装依赖：

```bash
uv sync --frozen --extra report
mkdir -p .cache/matplotlib
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
run=$(mktemp -d outputs/figures-XXXXXXXX)
.venv/bin/agentgen stats data/processed/quickstart-azure \
  --figure "$run/statistics.svg" --report "$run/statistics.md"
```

Markdown 中的图表链接相对于报告所在目录解析。大 Corpus 图表使用最多 100,000 请求的有界元数据 reservoir，数值统计仍来自全量列式聚合，不读取全部 Payload。

`visualize` 与 `generate --figure` 的用法、图层、缓存参考顺序及资源限制见 [选样与变换可视化](VISUALIZATION.md)。

## 配置字段

完整可运行配置见 [quickstart-azure.json](../configs/quickstart-azure.json)。`WorkloadSpec` 的字段分组如下；未填字段使用表中默认值或对应 Python 类型定义的默认值。

| 字段 | 含义与默认值 |
|---|---|
| `schema_version`, `name`, `sources`, `target` | 版本 `1.0`、实验名称、Corpus 路径数组、有限选择目标；后两项必填 |
| `kind` | `reference` 或 `portable`，默认 reference；portable 受来源再分发许可约束 |
| `sampling_method`, `stratification` | 默认 `constrained`。另支持 `random` 和 `stratified`。分层时填写 `field` 与 `quotas`，各层配额为非负整数且总和等于目标计数 |
| `filters` | 按 Request 字段等值、列表成员或 null 筛选。`source` 是 `dataset_id` 的别名。多字段取交集，默认不筛选 |
| `dependency_policy` | 默认 `closure`。用 `reject` 拒绝不闭合子集。携带显式前驱证据的 `boundary` 适用于 [slice_corpus](../src/agentgen/transforms.py) |
| `window_us`, `stride_us` | window 采样的窗口宽度与步长，单位微秒 |
| `candidate_limit`, `max_metadata_requests` | 默认 10,000 和 100,000；大 request Corpus 使用有界 reservoir，结构源要求显式闭合分区 |
| `clone_policies` | `private_policy`、`group_policy`、`unknown_policy`，各为 `isolate` 或 `preserve`；默认分别 isolate、preserve、isolate |
| `transforms` | 顺序应用的变形数组，每项含 `method` 和相应参数；支持 time、inject_prefix、suffix_resize、output_resize |
| `allow_approximate` | 默认 false；显式开启可保留有选择结果但未满足全部目标的产物，其验证状态仍保留失败/偏差 |
| `length_policy` | 当前仅 `retain_source_semantics`；目标 Tokenizer 转换须在构造前显式执行 |
| `refine` | 可选。在满足原约束后，[交换完整采样单元以减少偏差](FIDELITY.md#生成时减少多项偏差)。`metrics` 指定指标，`budget` 是尝试次数上限 |
| `execution`, `arrival`, `composition_field` | 执行政策、外生时间政策、可选分时标签匹配字段 |

筛选发生在本次构造的变形之前。`input_length` 和 `output_length` 优先取 Corpus 内已有的对应 `planned_*` 值，缺失时回退到同名字段。比如 `{"input_length": 145, "model": [null, "m"]}` 匹配长度为 145 且模型缺失或为 `m` 的请求。字段名和标量类型会校验，空列表不匹配任何记录。按完整派生 `provenance` 对象筛选需要全量元数据路径。超过阈值时先筛选再抽取有界候选，候选上限仍会影响最终可选集合。

`target` 除 count、count_unit、sampling_unit、constraints 外，支持 `with_replacement`、`max_copies`、`min_unique`、`max_duplicate_fraction`、`max_weight`、`ess_floor`、`seed`、`time_limit_s`（默认 30 秒）、`candidate_budget`（默认 10,000）和 `allow_overlap`。两个预算分别限制搜索时间与候选尝试。`seed` 取非负整数。`with_replacement` 和 `allow_overlap` 必须使用布尔值，如 `false`，字符串 `"false"` 会被拒绝。完整校验定义见 [targets.py](../src/agentgen/targets.py)。

使用 `session` 或 `turn` 驱动时，每条选中请求都要关联相应实体。只有独立请求的 Azure quickstart 请用 `request`。已有会话归属可以排会话开始时间。要执行因果回放，还需要对应的 Turn 和逐请求关联的 LLM Event。

`arrival.process` 支持 recorded、poisson、gamma、piecewise、window_bootstrap、repeat_jitter；`driver` 为 request/session/turn，`rate` 单位为所选 driver 每秒，所有 `_us` 字段为整数微秒。常用字段为 `seed`、`count`、`horizon_us`、`start_us`、`first_at_zero`、`max_events`、`cv`；recorded 使用 `recorded_us`、`time_info`、`alignment`，在 construct 中可以从所选源记录提取时间。piecewise 使用 `segments[{start_us,end_us,rate,mixture}]`；bootstrap/jitter 使用 `windows`、`window_width_us`、`window_count`、`jitter_us`。分时 mixture 结合 `composition_field` 控制实际选中标签，要求最终 driver 数与到达计划一致。

从记录读取 Request 时刻或划分时间窗前，会核对时钟域、起点、是否为相对时间和事件含义。`alignment: zero` 从所有时刻减去同一个最早时刻，无法同步各自从零计时的多个会话。遇到 `incompatible request clocks` 时，可以先筛选到一个时间轴。若已有独立对齐的外生时间表，也可为每个驱动实体显式提供 `recorded_us`。

`execution` 包含 `profiles`、`target_model`、`tokenizer`、`template`、`context_limit`、`output_policy`、`context_policy`、`mtp` 和可选的类型化 `initial_state`。默认是 length_open_loop、fixed_length_for_reference_simulation、fixed_input。真实模型调用使用 live_generation，并由下游测量实际 OSL；backend_fixed_length 需要目标后端明确支持。`mtp` 是描述元数据，不修改 OSL。时间与回放语义见 [structure_api.md](structure_api.md)；cold、primer/warmup、Session offset 与显式历史上下文的可运行接口见 [INITIAL_STATE.md](INITIAL_STATE.md)。

可直接查看当前安装版本的外层与嵌套类型 schema：

```python
from agentgen.construction import WorkloadSpec
schema = WorkloadSpec.model_json_schema()
```

`target` 和 `transforms` 是显式参数字典，须同时按上面的 TargetSpec 与各变形函数签名配置。`time` 接受 factor、shift_us、targets；`inject_prefix` 接受规范 Sequence 和可选 preserve_length/context_policy；`suffix_resize` 接受 new_length；`output_resize` 接受 length 或 tokens 及上下文 policy。内容变形的支持条件与参数见 [transforms.py](../src/agentgen/transforms.py) 和 [扩展指南](EXTENDING.md)。

## Target 与统计口径

[quickstart-azure.json](../configs/quickstart-azure.json) 是可运行例子；[统计 API](statistics_api.md) 说明统计口径。

- `sampling_unit` 决定一起选取的结构单元，例如 request、session、turn、group、window。
- `count` 与 `count_unit` 决定最终有限输出规模。`count_unit=request` 在 session 采样中表示总请求数，不是 Session 数；变长 Session 可能使某个请求总数不可行。
- 每条 constraint 的 `unit` 是该统计量的分母，独立于采样粒度。request 均值与 session 均值不能互换；Session 的长度总量使用 `input_length_total` / `output_length_total`，还可使用 `request_count`、`turn_count`。
- `unit=input_token` / `output_token` 使用相应 Token 权重，不能当作等权 request 比例。Source 比例以真实完整 `dataset_id` 为类别，可先 query 获得该值；字符串 `azure` 不会自动等同于某个版本化 Dataset ID。
- `condition` 对显式字段筛选；缺失标签保持未知。`min_coverage`、`min_count` 和可选 `allowed_provenance` 控制有效覆盖，不能把未知补为零。
- 标量 `absolute_tolerance` 使用该统计量本身的单位，`relative_tolerance` 为比例，例如 0.05。概率量的 absolute tolerance 是概率点；目标为零时不能用 relative tolerance。
- `quantile` 使用 nearest-rank/right-continuous ECDF，需配置 `p`。混合样本重新算分位数，不线性平均各源分位数。

例如，在已审计的真实 Session Corpus 上，可明确要求“选 20 个 Session，总请求数由这些 Session 决定，并控制每 Session 请求数均值”：

```json
{
  "count": 20,
  "sampling_unit": "session",
  "count_unit": "sampling_unit",
  "seed": 11,
  "constraints": [
    {"feature": "request_count", "estimator": "mean", "unit": "session", "target": 8, "absolute_tolerance": 1, "hard": true}
  ]
}
```

这是 target 片段，是否可行取决于所选源；需要放入含 `sources`、`execution`、`arrival` 的 WorkloadSpec。更多实际配置见 `configs/workloads/`，须先准备对应固定 Corpus。

`candidate_limit` 限制大 Corpus 的有界候选池，`max_metadata_requests` 控制何时从完整元数据切换为 reservoir。清单记录候选范围和实际选择；候选池内无解不会声称全源不可行。`with_replacement`、`max_copies`、`min_unique` 等控制真实源多样性，不能把 clone ID 当作新的独立源请求。

## 失败状态与复现

成功 CLI 返回 0，失败返回非零，并输出 JSON 状态；`--help` / `--version` 为普通文本。`planned` 仅表示 dry-run 完成，不能证明目标已满足。常见状态：

| 状态 | 含义 |
|---|---|
| `satisfied` | 当前操作实际通过；generate/validate 指最终有限 Workload 的检查 |
| `invalid_spec` | 配置、字段、单位或输入结构不合法 |
| `unavailable` | 所需字段、能力、文件或外部条件不可用 |
| `proven_infeasible` | 有明确证据的不可行性，例如目标区间与可用支持不相交 |
| `search_exhausted` | 搜索时间、候选或非线性尝试预算耗尽，未证明全源不可行 |
| `not_converged` | 求解器未正常收敛 |
| `violated` | 实际有限结果或变形后结果违反要求 |
| `partial` | family 中存在未成功的参数点；逐点报告仍保留 |

不要仅检查文件是否存在。默认失败不会发布成功 Artifact；显式近似政策仍需读取 validation 状态。固定 seed 只是复现的一部分，还需要原始版本/hash、Corpus revision、实际选择、变形、算法/依赖版本及完整清单。Reference 原 Corpus 改动会触发校验失败。

## Python：构造与流式消费

下例使用 [Azure 示例](../examples/azure.sh) 的源 Corpus。没有下载数据时，可直接运行[离线示例](../examples/quickstart.py)。

```python
import json
from pathlib import Path
from tempfile import mkdtemp
from agentgen.api import Artifact, construct, export_canonical, read_canonical_requests

spec = json.loads(Path("configs/quickstart-azure.json").read_text())
Path("outputs").mkdir(exist_ok=True)
run = Path(mkdtemp(prefix="python-", dir="outputs"))
result = construct(spec, run / "artifact")
assert result["status"] == "satisfied", result
artifact = Artifact(result["artifact"])
assert artifact.validate_targets()["status"] == "satisfied"
export_canonical(artifact, run / "canonical")
for item in read_canonical_requests(run / "canonical"):
    request = item["request"]
    external_start_us = item["external_start_us"]
```

输出目录需要是新的。Canonical 的 Session/Turn driver 不给各请求虚构独立 arrival；此时请求 `external_start_us` 为 null，消费者读取单独 arrivals/events 表并按完成事件推进。

## Python：实际 Tokenizer 与已知 Prefix 的物化

`LocalTokenizer` 读取本地 `tokenizer.json` 和 `tokenizer_config.json`，记录实际文件 SHA256 和 chat template hash，不会自动下载模型。`tokenize_data` 保留 source lengths，为实际目标 Tokenizer 设置 planned/actual lengths；需要输入和输出内容均存在。已有 Token-indexed context spans 或 composite lineage 必须先显式重映射，不能直接跨 Tokenizer 套用旧索引。

以下例子使用已审计的本地 WildChat 样本和固定 Qwen Tokenizer；这些文件需先按公开来源许可和固定版本准备，参见 [WildChat 清单](../configs/datasets/wildchat_source.json)和[Tokenizer 清单](../configs/datasets/tokenizer.json)：

```python
from agentgen.content import LocalTokenizer, tokenize_data
from agentgen.corpus import Corpus
from agentgen.selection import load_selected

corpus = Corpus("data/processed/wildchat-rg0")
request_id = next(corpus.rows("requests"))["id"]
data = load_selected(corpus, [request_id])
revision = "7ae557604adf67be50417f59c2c2f167def9a775"
tokenizer = LocalTokenizer(
    "data/tokenizers/Qwen2.5-0.5B-Instruct/" + revision,
    revision="Qwen/Qwen2.5-0.5B-Instruct@" + revision,
)
converted, report = tokenize_data(data, tokenizer)
assert report["status"] == "satisfied"
```

记录完成文本的实际 Token 数不等于未来模型保证相同 OSL。真实调用使用 `live_generation`，并再次测量实际输出和上下文继承。

输入 messages 使用实际 chat template 并追加 generation prompt；输出 messages 使用同一模板但不追加 generation prompt，长度包含该模板的消息边界。一个 messages Sequence 同时充当 input/output 时明确返回 unavailable，调用方需先分开两种序列化。转换历史保留源 Tokenizer、词表、长度和 provenance；目标长度标记为 derived。

Symbolic Prefix 可物化为明确合成的 Token IDs。例如将一个 Mooncake 请求映射到测试词表：

```python
from agentgen.content import materialize_inputs
from agentgen.corpus import Corpus
from agentgen.selection import load_selected

corpus = Corpus("data/processed/mooncake-conversation")
data = load_selected(corpus, [next(corpus.rows("requests"))["id"]])
materialized, report = materialize_inputs(
    data, vocab_size=4096, tokenizer_revision="synthetic-vocab-4096-v1", seed=7,
)
```

此例的词表是合成测试词表；结果保留已知 block 关系，未恢复原文，也未经过真实模型的 decode/encode round-trip。未知 Prefix 尾部需要先明确重建，不能被默认为独立真实内容。完整对外合同见 [interoperability.md](interoperability.md)。
