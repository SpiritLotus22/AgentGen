# 仓库与运行环境

从 [快速上手](../README.md) 安装 AgentGen。进入仓库根目录，激活虚拟环境后执行示例。配置中的相对路径以启动命令的目录为准。

| 路径 | 用途 |
|---|---|
| [src/agentgen](../src/agentgen/) | Python 包、CLI、数据适配器与导出接口 |
| [examples](../examples/) | 合成数据、Azure 和下游工具用例 |
| [configs](../configs/) | 工作负载、实验参数和数据版本清单 |
| [schemas](../schemas/) | 交换格式的 JSON Schema，字段含义见[数据模型](SCHEMA.md) |
| [scripts/data](../scripts/data/) | 采集、导入和校验特定数据源的辅助程序 |
| [tests](../tests/) | 单元测试、独立校验和集成测试，命令见[开发指南](../CONTRIBUTING.md) |

## 本地数据

原始数据、不可变 Corpus 与 Tokenizer 分别存放在 `data/raw/`、`data/processed/` 和 `data/tokenizers/`。Git 中保留[来源元数据](../data/source_metadata/README.md)。选择合适的[数据来源](DATA_SOURCES.md)后再准备需要的样本。用 `agentgen list --summary` 核对本地库存。

将运行结果写入独立的 `outputs/` 子目录。Reference Artifact 依赖原 Corpus 和 revision，迁移时要保留这些数据。需要独立分发时，先确认来源许可和内容策略允许相应导出，再使用 [Portable 或 Canonical](interoperability.md)。

## 可选的 AIPerf 集成

只有运行真实 AIPerf Parser 测试时才需要准备以下 checkout。

```bash
git clone https://github.com/ai-dynamo/aiperf.git aiperf
git -C aiperf checkout 87293a5596e5d6c8528c989afbe667687d3ec78f
```

再按[互操作说明](interoperability.md#实际验证与复现)安装插件并核验。使用 `bash scripts/check.sh core` 可独立运行核心测试。
