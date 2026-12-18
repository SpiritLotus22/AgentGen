# 扩展 AgentGen

当前扩展入口为普通 Python API；没有自动加载第三方插件或将动态注册持久写入 CLI 的机制。扩展应保持 canonical schema、统计口径、来源和验收语义。

## 新来源 Adapter

继承 `agentgen.adapters.base.SourceAdapter`，定义 `name`、`version`、`source_url`、`license`、`redistribution_allowed`、`capabilities`、`limitations`、`field_dictionary`，实现：

```python
def batches(self, path, dataset, *, limit=None):
    # Yield bounded CorpusData batches or complete observed Sessions.
    ...
```

这是接口签名，不是可直接运行的 Adapter。可参考 `src/agentgen/adapters/azure.py` 的 length-only 路径，或 `freeinference.py` 的结构与语义处理。`SourceAdapter.revision()` 为实际文件记录 SHA256；`identity()` 将 source/revision/type/local ID 纳入 canonical identity。导入方调用 `register("my_source", MyAdapter)` 后，可以在同一进程执行 `ingest(...)`。新增内置 CLI 来源时需显式加入 `adapters.REGISTRY` 并补真实来源审计。

Adapter 必须保留 null、异常和长尾的实际语义，区分 observed/derived/inferred/synthetic。单位转换记录源时间精度；无 Session 的请求保持无 Session。缺失 graph edge 或 unknown Prefix 不能默认补为真实零/独立。完整 Session 不能被 `limit` 截断成伪单轮数据，实际选取范围与 count 需报告。

验证至少包含：原始字段逐条独立对照、全局计数/统计 cross-check、稳定 identity、缺失/异常/部分 Prefix、时间单位、依赖闭合、许可及重复导入。不要仅让 Adapter 自己算出“期望结果”。大型文件使用分片/流式读取；原始文本和 Token 不写入日志。

## 新特征或约束

规范字段位于 `schema.py`，统一 request features 位于 `request_features()`；分母与 Session/Turn 聚合由 `sampling.unit_rows()` 定义。新增统计特征时须明确单位、覆盖率、Provenance 适用性，以及 source/planned/actual 值的优先级。

约束需同时实现独立实际评估与必要的求解器编码：`targets.Constraint` 描述配置，`sampling.evaluate_constraint()` 检查真实有限选择，线性部分由 `_compile()` 编译。求解器编码的可行解仍须经过最终 Workload 重验；非线性预算耗尽不能报告 proven_infeasible。若扩展改变 canonical schema，应显式版本化并提供迁移策略。

## 新变形 Transform

`transforms.py` 中的变形接收 `CorpusData`，返回新的 `CorpusData`，并为修改字段记录 `Provenance` 的方法、版本、输入与参数。保留原始 source lengths；修改 planned/actual lengths 时同步实际 Sequence 内容、Token-indexed spans 和继承关系。对未知上下文不能自行推断等价性。

CLI 的声明式入口是 `construction.apply_transforms()`，目前支持 `time`、`inject_prefix`、`suffix_resize`、`output_resize`。新增方法需在该入口显式分派，定义参数和前置条件，并在变形后运行 `validate_data()`；最终 Artifact 还会重新检查目标、多样性和执行政策。已有 `clone()`、`slice_corpus()` 可作为身份隔离与依赖闭合的参考。时间变形须明确作用于 arrival、tool/think wait 或 edge wait，不能修改原始服务耗时后将其当作未来耗时。

测试应直接检查变形前后的独立预期，包括源长度保留、实际内容长度、受影响后继、Prefix 作用域、失败后的输入不变，以及最终约束被变形破坏时的非成功状态。新增内部方法不等于自动向第三方加载插件。

## 新消费者或 Exporter

优先消费稳定的 Canonical JSONL；参考 `read_canonical_table()` / `read_canonical_requests()` / `load_canonical()`。Request、Sequence、Event、arrival 分表，使消费者可以逐表流式读取。Consumer 决定内生完成时间，AgentGen 只提供外生输入和明确执行政策。

新 Exporter 需要目标版本、实际 Parser/Loader 验证、字段保留/转换/丢失/推断清单、时间模式、Tokenizer/template、output policy。不支持 Session/DAG 时默认拒绝，或要求显式投影与损失记录；不能直接用源 Session ID 误触发目标工具不同的多轮语义。未知目标运行时行为应保留为未验证，而不是在单元测试中用伪 Parser 宣称集成通过。

参考 `src/agentgen/exporters.py`、[interoperability.md](interoperability.md) 及 `scripts/verify_aiperf.py`。目前没有实现生产 Router、完整 Serving Simulator、Agent Runtime 或 SGLang Mocker；可通过稳定 Canonical 合同连接这些后续项目。
