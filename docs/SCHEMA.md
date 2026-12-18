# AgentGen 1.0：实际数据布局与消费边界

本页说明当前实现的字段关系、物理文件与验证入口。机器 Schema 由实际 Python models 生成，位于 [schemas](../schemas/)：`corpus-data-1.0.json`、`execution-profile-1.0.json`、`workload-spec-1.0.json`、`target-spec-1.0.json`。不兼容的 `schema_version` 被明确拒绝；当前仅支持 `1.0`。

打开文件时先核对 `format` 和 `schema_version`。Corpus 使用 `agentgen-corpus-1` 或 `agentgen-corpus-1-prefix-runs-v1`，Artifact 使用 `agentgen-artifact-1`。格式标识参与摘要计算。其他命名空间下的旧文件请用原版本读取，需用于当前版本时，从来源重新导入和生成。直接编辑清单会导致校验失败。

## 逻辑实体与身份

| 表 | 身份 / 关系 | 缺失语义 |
|---|---|---|
| datasets | `DatasetRevision.id` 是具体来源版本；它的 `dataset_id` 是逻辑数据集名称 | 许可未知不能自动授权 portable 再分发 |
| requests | 可选 `session_id`、`turn_id`、`event_id`，输入/输出分别引用 Sequence | 独立请求允许全部结构字段为 null |
| sessions | `turn_ids` 列出已知 User Turns | 未观测 Turn 不能由空列表推导为零轮对话 |
| turns | 所属 Session、Event 集、roots/sinks、completion rule、think time | causal profile 要求完成条件和所需等待可用 |
| events | LLM、tool、delay、barrier、response_complete | LLM duration 由 consumer 注入；源 observed duration 单独保留 |
| edges | `src`、`dst` 引用 Event；类型 execution/context/time | execution DAG 不替代内容继承关系 |
| sequences | tokens/text/messages/blocks/composite/length_only 六种表示 | length 与 payload 均可未知；unknown tail 显式记录 |
| contexts | 引用两侧 Sequence 的半开 Token spans 与保留策略 | 未知继承关系不声称历史一致 |

除 DatasetRevision 外，Entity 的非空 `dataset_id` 均引用 `datasets.id`。来源 ID 使用来源名、固定版本、实体类型、原始 ID 的 SHA256；跨源局部 ID 默认隔离。Occurrence 记录实际来源单位、来源 Request 集、复制次数及最终实例 ID。Group/Window 的局部身份另外限定在 Corpus revision 内。

每个字段的 provenance 取字段名，未指定时依次取 `*`、`default`、unknown。七种状态为 observed、derived、inferred、sampled、synthetic、unknown、not_applicable。对象 metadata 用于保留源字段和审计信息；不根据某个非空数值自动推断为 observed。

## 长度、内容与时间

`input_length` 表示声明语义下的完整输入，uncached 输入独立存储。`source_*_length` 保留原始报告值，`planned_*_length` 是此次构造的目标长度，`actual_*_length` 是实际内容测量。统计和有限目标校验优先使用 planned，缺失时使用 input/output_length；不会用未生成的未来模型输出替代实测内容。exact 标志、Tokenizer 和 Template 必须一起解释。

所有规范时间为整数 microseconds，源时钟、精度、量化和转换记录在 TimeInfo。外生 starts 存在 Artifact；causal 内生到达由参考 consumer 根据实际注入服务时间推进。原 observed timestamp/duration 不会因一次反事实 replay 被覆盖。原始 Recorded 时间线已经包含的间隔不再次叠加 tool/think wait。

Prefix 的身份由 namespace、hash_kind、粒度及作用域共同限定。content hash 与 cumulative-prefix hash 的解释不同。Composite 使用 SequenceSpan 引用共享片段，ContextRelation 单独表达历史继承。潜在复用率与参考 LRU MRC 的测量顺序和容量明确记录，运行时命中仍由下游执行确定。

## Corpus：分片与延迟读取

Corpus 根包含 `manifest.json` 和各表 `part-00000.parquet` 等分片。基本标量为 Arrow int64/float64/bool/string；列表、provenance 和 metadata 等复合字段在 metadata 表中以规范 JSON 编码。Manifest 保存 schema、内容版本、行数、分片大小和 SHA256。

Token、文本、messages 和 blocks 放在独立 `payloads/` 表，Sequence metadata 通过 `payload_ref` 引用。`Corpus.scan` 支持 column projection；只读 `Corpus.query` 使用 DuckDB；`Corpus.load` 要求有界 Request 数。长度筛选/聚合和候选选择不需要加载 Token。小库使用逻辑对象验证，大库用列式全局引用、成员、DAG、Composite/span 校验；大库不能跳过结构检查。内容检查按 Sequence 流式执行。

写入先落到唯一 staging 目录，全部校验通过后原子发布。已存在版本不覆盖；失败 staging 保留以便诊断。读取时校验文件哈希，损坏或丢失 shard 明确失败。数据、缓存、spill 和 Artifact 输出路径由调用方显式选择。

## Artifact：实际选择与执行合同

Artifact 包含 `manifest.json`、无内嵌大 Payload 的 `data.json` 和必要的 `payloads/<hash>.json`。Manifest 保存 actual selection、source revisions、starts、ExecutionProfile、原 spec、effective target、变形/随机算法及已实现 arrival plan、统计验证结果、各文件哈希和 canonical semantic hash。

当前构造器另存 `plan.candidate_pool`（version `1`）：实际候选 unit 数、scope，以及每个源 revision 的候选 Request ID 集（包含依赖闭包）。这是选样可视化的原始背景，不是重新随机生成的候选。旧 Artifact 缺少该字段时仍可读，但可视化只能标注原 Corpus 背景。Occurrence 的 source/output ID 列表在新 Writer 中按同一请求顺序写入；读旧包时通过每个输出 Request 的 `metadata.canonical_id` 关联来源，并核对两侧多重集合。

Reference 将未变化 Payload 链接到固定 Corpus revision；Portable 将允许再分发的 Payload 放到本地，不保留外部 Corpus 依赖。两者逻辑语义相同，不保证文件字节相同。

发布与默认加载都检查结构、starts 覆盖、arrival realization 和来源标签匹配；有限目标同时验证原 spec 和额外的 effective target。额外约束不能替换原 hard constraint。显式允许近似时可保存 violated Artifact，CLI validate 仍非零退出。校验和自洽不能替代这些语义检查。

## 外部消费者

[INTEROPERABILITY](interoperability.md) 说明 Canonical 与实际 AIPerf Parser 的版本、字段及损失报告。Canonical 保留图结构、外生 starts 和执行 profile，CPU reference consumer 接受明确注入的服务时长。当前未执行 GPU Serving、SGLang 或 Mocker 服务联通，MTP 仅是可传递的执行配置。
