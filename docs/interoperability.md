# AgentGen 外部消费契约 v1

Artifact 提供外生时间、长度目标、Prefix Identity 和依赖关系。消费者记录实际起止时间、使用量和可观测的缓存指标。CLI 导出与校验均在本地执行。[SGLang 和 vLLM 接口](SERVING.md)支持传入自己的 HTTP 客户端进行显式回放。使用 `agentgen serving --stream` 准备带累计生成计数的 SSE 请求，并按[客户端计时口径](SERVING.md#流式计时与缓存比较)分析结果。

## Canonical JSONL 与 SGLang/Mocker 参考读取

CLI 的 `inspect`、`audit`、`validate`、`stats`、`compare`、`explore` 和 `replay` 均可直接读取完整的 Canonical 目录。Python 可用 `agentgen.api.open_canonical(path)` 一次读取 `data`、`starts`、`driver`、`profile` 和 `validation`。这些入口会载入全量数据，核对结构、保存的到达与已声明的统计目标。它们只证明包内一致性，不能认证原始数据来源。流式读取请用下方的逐表接口，它们不复算跨表约束。

从未声明目标的数据导出时，`target_validation.status` 为 `not_applicable`。直接导出 CorpusData 且未提供执行配置时，`profile_checked` 为 `false`，CLI 拒绝回放。运行 `agentgen replay PATH --service-us 1000` 可为每个模型请求注入 1 ms，工具等待仍按原图处理。

`export_canonical(artifact_or_data, destination, starts=None, profile=None, arrival_driver=None)` 输出自包含目录，格式版本为 `agentgen-stream-1`，IR schema 为 `1.0`。从 Artifact 导出时继承 starts、profile 和 arrival driver；直接从 CorpusData 导出时须提供完整的 starts，driver 默认为 request。自包含导出按 portable Artifact 的许可规则检查 `DatasetRevision.redistribution_allowed`；未授权数据应继续使用本地 reference Artifact。

每张 IR 表独立保存为 UTF-8 JSONL：`datasets`、`requests`、`sessions`、`turns`、`events`、`edges`、`sequences`、`contexts`。字段和 null 语义直接采用 [SCHEMA.md](SCHEMA.md)。Sequence Payload 已解析并包含在导出目录内，不依赖原 Corpus。实体表按 ID 排序；无 ID 的 Edge/ContextRelation 按 canonical JSON 排序。每个 `arrivals.jsonl` 记录有 `entity_kind`、`entity_id`、`start_us`，时间为非负整数微秒。请求或 Session 的历史服务时间不参与这里的时间转换。

`manifest.json` 包含文件路径/行数/大小/SHA256、schema version、原 Artifact hash 或数据 semantic hash、来源版本与许可证、execution profile、tokenizer/template、output policy、保留/丢失/转换/推断字段和 manifest 自身 hash。Hash 使用 UTF-8、字典键排序、紧凑 JSON、禁止 NaN 的序列化。manifest 自身 hash 不包含 `manifest_hash` 字段。

`manifest.timing.session_order` 保存原始 Session 队列的完整 ID 排列，供 fixed-active 消费使用；它与按 ID 排序的物理表分别保存。`load_canonical` 验证无重复、无遗漏后恢复该顺序。其他消费者也须按此字段排列 Session，不能把文件排序当作用户队列。旧包没有该字段时只能沿用其物理表顺序；若需要保留旧导出前的 fixed-active 队列，应从原 Artifact 重新导出。

```python
from agentgen.exporters import export_canonical, read_canonical_requests, read_canonical_table

export_canonical(artifact, "outputs/canonical")
for item in read_canonical_requests("outputs/canonical"):
    request = item["request"]
    external_start_us = item["external_start_us"]
for sequence in read_canonical_table("outputs/canonical", "sequences"):
    consume_sequence(sequence)
for event in read_canonical_table("outputs/canonical", "events"):
    consume_event(event)
```

读取器先流式校验整个目录的 SHA256，然后逐行返回请求或指定表；不会将 Sequence Payload 自动加载到 Request 中。`read_canonical_requests` 返回 `{request, external_start_us}`。当 driver 为 session/turn 时，Request 的 `external_start_us` 为 null，消费者从 arrivals 表读取外生 Session/Turn 起点，再依据依赖与实际完成推进；不得将 null 当零。`load_canonical(path)` 为有界数据提供 `(CorpusData, starts, ExecutionProfile)`，可传给 `agentgen.replay.replay` 并显式注入服务时间做确定性合同验证。

消费者必须保持以下规则：

- 固定长度模拟使用 planned length（存在时）或 canonical length；未知长度须报错或通过明确重建补全。
- `fixed_length_for_reference_simulation` 允许参考消费者注入长度/耗时；实际模型的 `live_generation` 必须记录实际输出，并按固定输入/动态输出继承政策处理。
- Prefix 以 namespace、hash kind、block grain、identity 表达；未知尾部仍为未知。依赖、上下文继承和 Prefix Identity 分别读取。
- Recorded request replay 不再次添加同一时间间隔内的 tool/think wait；causal replay 由完成事件推进，保留分叉、屏障和错误传播。
- 按到达 driver 和 profile 选择消费政策；记录 scheduled 与 actual，避免把背压误认为外生输入变化。

此契约及读取器可供未来 SGLang/Mocker adapter 使用。v1 验证的是 canonical 读取与 CPU 参考回放，未实现 Mocker 或 GPU 联通。

[SGLang CPU 缓存对照](CACHE_STUDY.md)另以物化后的独立 Token Trace 为输入，通过隔离解释器运行固定版本的 Python RadixCache，逐请求核对位置和淘汰。该路径只消费访问顺序与输入 Token，不加载模型或提交推理请求。

## AIPerf 固定版本适配

如需将运行结果关联到原请求，导出前请阅读[AIPerf 原生日志接入](RESULTS.md#aiperf-原生日志)。CLI 增加 `--bind-results`，Python 调用传入 `bind_results=True`。默认导出仍沿用纯序号 ID。启用绑定会改变请求文件的哈希，Prefix 模式下也会影响 AIPerf 生成的具体内容。对照实验需复用同一个导出包。

目标为仓库 `aiperf/` 的 commit `87293a5596e5d6c8528c989afbe667687d3ec78f`，distribution version `0.14.0`。输入采用其真实 `MooncakeTrace` 格式；验证入口为 `scripts/verify_aiperf.py`。该脚本调用真实 AIPerf 的 `iter_records`、`MooncakeTrace.model_validate` 和 `MooncakeTraceDatasetLoader.can_load`，检查安装路径、版本、源码无修改，比较所有输出记录，并运行三个非法输入负控。

```python
from agentgen.exporters import export_aiperf

export_aiperf(artifact, "outputs/aiperf-length", mode="length")
export_aiperf(prefix_artifact, "outputs/aiperf-prefix", mode="prefix")
```

输出目录包含 `requests.jsonl`、`mapping.jsonl`、可选 `prefix_mapping.jsonl` 及 manifest。`mapping` 将每行映射回 AgentGen request ID，记录使用的是 source/canonical length 还是 planned length。每个请求获得独立 AIPerf `session_id`；AIPerf 会将相同 session ID 的记录组成顺序多轮会话，直接复用源 Session ID 会改变 request/open-loop 语义。

| AgentGen 输入 | AIPerf 字段/行为 | 验证与限制 |
|---|---|---|
| 非负 request start（微秒） | `timestamp`（毫秒） | 整数倍毫秒用整数；其余用数值除以 1000，并检查回转微秒。AIPerf 声明毫秒调度精度，子毫秒需 `allow_lossy=True` |
| planned/input length | `input_length` | AIPerf 将合成文本；目标 tokenizer/template 的实际长度需另行测量 |
| planned/output length | `output_length`，下游作为 max_tokens | 仅是输出预算。允许 `live_generation` 或 `approximate`；拒绝未经后端实证的固定输出承诺 |
| 已知完整 scoped blocks | `hash_ids` 与单一 block size | scope/hash kind/grain/identity 经整型 ID 映射；同 namespace 的已知相同 block 保持关系，跨 namespace 隔离；仅最后一块可部分填充 |
| Session/Turn/Event/Context | 无等价 AgentGen causal mapping | 默认拒绝。显式 `allow_lossy=True` 且提供完整 request starts 时，投影为独立请求并记载关系/等待损失 |
| 源文本/Token/composite sequence | 合成提示词 | 默认拒绝静默丢失；显式同意后记入 loss report |

Prefix 模式不静默重建未知尾部，不改变 zero/missing lengths，不修复冲突累计 Prefix Hash。需要这些转换时，应先运行显式 AgentGen reconstruction 并保留 provenance。全文件只有一个 block size；中间块粒度不同则拒绝。AIPerf 按 trace 文件 hash 作用域生成 hash block 的内容，所以不承诺跨导出文件共享内容。保留的 Prefix 关系属于合成内容的关系目标，目标模型 Token 长度、精确 Token LCP 和实际 Cache Hit 仍需各自的实际验证。

`allow_lossy` 只许可清单明确列出的投影，不会自动从源 observed duration 推导未来请求开始时间。AIPerf exporter 不发出 `delay`，避免 recorded start 加上同一段 tool/think wait。

运行 AIPerf 时应使用导出 manifest 的 block size、fixed-schedule timing 和顺序采样设置；不要启用额外随机采样、synthesis 长度变形、max_isl 过滤或 max_osl 裁剪后仍声称与本导出相同。模型、tokenizer/template、后端实际输出政策须由调用方匹配，并记录运行侧误差。

## 实际验证与复现

环境需要项目依赖和 integration 依赖组，以及本地 AIPerf distribution 的插件 entrypoint 注册。仅增加 `PYTHONPATH=aiperf/src` 不够，因为 AIPerf 在已安装 distribution 的 entrypoint 中发现插件。安装使用 `--no-deps`，不会拉取 GPU 库；缺少某依赖时应如实记录而非替换模块。

```bash
uv sync --frozen --extra report --group integration
uv pip install --python .venv/bin/python --no-deps --no-build-isolation --offline ./aiperf
PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_exporters.py
# 在已准备 Azure 样本时验证自己的导出
run=$(mktemp -d outputs/parser-XXXXXXXX)
.venv/bin/agentgen generate configs/quickstart-azure.json "$run/artifact"
.venv/bin/agentgen export "$run/artifact" "$run/aiperf" --format aiperf --mode length --allow-lossy --output-policy live_generation
.venv/bin/python scripts/verify_aiperf.py "$run/aiperf" --source aiperf --report "$run/parser.json"
```

Exporter 初始 manifest 标记外部解析 `not_verified`；验证脚本生成独立、绑定 export manifest hash 的报告，不修改已发布的导出清单。报告明确区分实际解析成功与尚未运行的目标 tokenizer 提示词生成、Conversation 转换及模型服务调度。
