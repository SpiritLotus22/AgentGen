# RAG 文档顺序对照

要看“相同问题、相同文档，换个顺序后还能复用多少输入”，可从 [rag.sh](../examples/rag.sh) 开始。当前入口使用 SQuAD 1.1 的真实问题、段落和标注答案。额外文档来自同一批问题的不同段落。检索、排列和示例的到达过程都是合成的。没有向模型发请求，也没有评估回答质量。

## 运行

在仓库根目录准备 [SQuAD validation 和固定 Qwen Tokenizer](TOKEN_TRACE.md)，激活 AgentGen 环境后执行 `bash examples/rag.sh`。脚本离线运行，打印本次运行目录并写入 `cache.yaml`。若已有 [SGLang CPU 解释器](CACHE_STUDY.md)，可执行 `bash examples/rag.sh /path/to/engine/bin/python` 同时测量缓存。

需要修改实验时，可以逐步执行以下命令。`out` 取一个新目录。

```bash
mkdir -p outputs
out=$(mktemp -d outputs/rag-XXXXXXXX)
rev=7ae557604adf67be50417f59c2c2f167def9a775
tok=(--tokenizer-dir "data/tokenizers/Qwen2.5-0.5B-Instruct/$rev"
     --tokenizer-revision "Qwen/Qwen2.5-0.5B-Instruct@$rev")
agentgen generate configs/radix/squad.json "$out/qa" --summary
agentgen rag-family "$out/qa" configs/radix/rag.yaml "$out/family" "${tok[@]}"
agentgen validate "$out/family"
agentgen stats "$out/family/hot_first/artifact" --report "$out/stats.json"
agentgen export "$out/family/hot_first/artifact" "$out/canonical" --format canonical
```

Python 对应 `agentgen.api.build_rag_family(artifact, config, destination, tokenizer=tok)` 和 `validate_rag_family(destination)`。`tok` 是固定版本的 `LocalTokenizer`。父 Artifact 必须由同一 Tokenizer 处理，保留原问题、已核验的答案区间和可再分发的 SQuAD 数据。只支持冷启动、独立请求、固定输入。

## 设计与边界

[示例配置](../configs/radix/rag.yaml) 在三个默认对照组之间冻结请求 ID、问题、参考答案及预算、时间槽、每条请求的文档集合和输入 Token 数。额外的多层前缀树也遵守这些条件。

| 参数 | 作用 |
|---|---|
| `top_k` | 每个问题的不同段落数，包含自身的答案段落。1 是无排列差异的对照。超过段落池会返回 `proven_infeasible` |
| `shared_documents` | 全局共用的段落数下限，必须小于 K。与答案段落重合时补齐不同段落。实际交集见 `common_to_all` |
| `prefix_trees` | 可选的逐层分支数列表。如 `[[6], [2, 3], [3, 2]]` 添加三个六叶布局。各形状叶数须相同，每层分支数至少 2，至多为尚未使用的共用段落数 |
| `popularity_exponent` | 用 seed 和段落摘要产生固定排名，额外段落以排名的负指数为权重无放回抽样。0 为均匀。实际出现频次还受必选段落影响 |
| `system_prompt` | 可选的公共纯文本开头。各段用 `Document:` 标识，之后接原问题。整串一次编码，不套聊天模板，不添加特殊 Token |
| `max_input_tokens` | 可选的完整输入上限。超限或同一请求在不同组长度不一致时整批返回 `violated`，不截断、不补齐、不删行 |
| `locality` | `original` 直接继承父请求时间。`clustered` 按答案段落集中，`interleaved` 轮流访问各段落。后两种只允许无分段混合且时间槽互异的 Poisson 请求，保持槽位集合并显式重分配请求 |
| `seed` | 控制段落排名、补充抽样和乱序。父请求抽样和到达的 seed 由父配置另行指定 |

每组含可独立读取的 `artifact/` 与 [`tokens/`](TOKEN_TRACE.md)。`gold_first` 把答案段落放在首位，其余按出现次数降序排列。`hot_first` 全部按本批实际出现次数降序排列，同频按固定排名。`shuffled` 按 seed、请求 ID 和段落摘要确定顺序。前两者用到已知答案或整批信息，仅用作离线对照。跨配置改变 K、检索或公共开头时总 Token 数可能变化。

多层树按 `[seed, "leaf", request_id]` 的规范 JSON SHA-256 排序，依次循环分到固定叶组。同一叶组在各树包含相同的请求。逐层按分支编号取出一个剩余的共用段落，之后放其余共用段落及该请求的其他段落。在实际 Token 序列的每个预定分叉处验证每个子组独占一条不同边，记录每个父节点的 `fork_depths_tokens`。叶组内部仍可有更深的自然分叉。若不同段落的开头导致某层实际分支合并，返回 `violated` 并放弃整组发布。可选其他 seed 重新构造。叶组数超过请求数返回 `proven_infeasible`。详见[多层树对照](PREFIX_CONTROL.md#多层树与滑窗工作集实验)。

构造过程重新检查原始有限约束，任意组失败均不发布。`agentgen validate FAMILY` 可对移走后的目录重算检索、提示词、时间、长度和 Token Trace 与 Artifact 的一致性，不需要原始数据。要从原始 Parquet 和固定 Tokenizer 独立重算，请用 `python scripts/data/verify_rag.py "$out/qa" "$out/family"`。如果传入多个目录，脚本还会验证不同 locality 的提示词逐条相同。

在 [SGLang CPU 对照](CACHE_STUDY.md) 中使用每组的 `tokens/` 和默认 `scheduled` 顺序即可。SQuAD 原文及改编内容遵循 CC BY-SA 4.0，保留署名和同方式共享要求，不将原文、问题或 Token 产物提交到 Git。
