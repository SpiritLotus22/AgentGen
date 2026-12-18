# 数据来源与准备

初次使用可执行 `bash examples/azure.sh`。该脚本使用固定版本的 Azure 样本，校验下载摘要，导入前 1,000 行，再生成、验证和导出。只需熟悉命令时，`python examples/quickstart.py` 可全程离线运行。

## 选哪种数据

下表列出 [Adapter](../src/agentgen/adapters/) 能读取的主要信息。字段是否存在、来源及有效范围以具体 Corpus 的审计信息为准。

| 来源 ID | 可利用的信息 | 解读限制 |
|---|---|---|
| `azure` | 到达时间、输入与输出 Token 数 | 无正文和前缀身份 |
| `mooncake` | 请求时间、长度、匿名共享块 | 块标识无法还原原文 |
| `bailian` | 长度、时刻、共享块、父会话关联 | 会话归组与上下文继承需分别判断 |
| `chutes` | 请求元数据、时间与历史缓存计数 | 历史计数不能预测换引擎后的命中 |
| `burstgpt` | 时间、模型、请求和响应长度、日志类别 | 零输出记录也保留 |
| `agentx` | 代理会话、调用、长度、块标识 | 缺失的用户轮次边界保持未知 |
| `freeinference` | 嵌套调用、依赖证据、长度和块表示 | 提供商计数与块长度口径不同，等待重建有推断成分 |
| `tracelab` | 脱敏轮次、请求长度与工具元数据 | 不恢复工具内容或服务耗时 |
| `ragpulse` | 会话、时间、输入输出长度和分类组件 | 组件 ID 只在类型内有效，组件长度合计可能与总长度不同 |
| `wildchat` | 真实多轮对话和已记录回复 | 输入长度和共享 Token 需按目标模板重新计算 |
| `squad` | 段落、问题与参考答案 | 任务文本，无在线到达记录 |
| `humaneval` | 编程题及参考实现 | 参考答案长度无法保证实际生成长度 |
| `local` | 自有 CSV 或 JSONL 中的 ID、长度和可选时间 | 见[本地请求数据](USAGE.md#本地请求数据) |

## 版本与文件

- [固定样本清单](../configs/datasets/public_subsets.json) 给出七个来源的版本、本地路径和截止规则。目录中没有原始数据时，先查[来源元数据和许可](../data/source_metadata/README.md)及[下载清单](../configs/datasets/downloads.json)。准备好对应文件后，可用 `python scripts/data/ingest_subsets.py --sources azure` 导入指定来源。Azure quickstart 和此命令的目标目录不同。
- [文本任务](../configs/datasets/text.json)和[Tokenizer](../configs/datasets/tokenizer.json) 分开固定。进入 [Token 实验](TOKEN_TRACE.md) 可按步骤准备 SQuAD 和 HumanEval。多轮输入见 [WildChat](CHAT_FAMILY.md)，结构化代理会话见 [FreeInference](EXPERIMENTS.md#准备-agent-数据)。
- [更多分片](../configs/datasets/) 按来源分别准备。不同分片与不同视图可能包含相同请求，统计独立样本前先核对源版本和范围。公开可读不代表数据、文本或 Token 可以任意再分发。

## 核对本地数据

```bash
agentgen list --summary
agentgen list --source azure
agentgen inspect data/processed/quickstart-azure
```

保留 `manifest.json` 和全部分片。清单记录 revision 和各分片的校验值。更换原始文件、适配器版本或抽样范围时，请使用新的输出目录。
