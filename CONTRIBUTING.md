# 开发 AgentGen

在仓库根目录工作。支持 Python 3.11–3.13，使用 `uv.lock` 中的固定依赖。以下命令假定使用 Bash。

## 本地开发

```bash
uv sync --frozen --extra report
source .venv/bin/activate
python examples/quickstart.py
bash scripts/check.sh core
bash scripts/check.sh package
```

使用当前环境的 Python，脚本不切换版本。切换到 Python 3.11、3.12 或 3.13 的独立环境后可以复用同一命令。

| 命令 | 检查范围 | 前置条件 |
|---|---|---|
| `bash scripts/check.sh core` | 锁文件一致性、Ruff、开发文档本地链接、Azure 脚本语法、核心和文档构造测试。显式排除需要 AIPerf 的测试 | dev 组和 report extra |
| `bash scripts/check.sh full` | 包含核心测试、实际 Parser、数据准备脚本、统计与结构独立测试 | 另需 integration 组、固定版本 AIPerf 及其插件 |
| `bash scripts/check.sh package` | 从 sdist 构建 wheel，核对归档内容，在临时环境按锁文件安装运行依赖，验证示例、catalog、explain、generate、validate，以及本地 CSV/JSONL 导入和回放 | dev 组提供 Hatchling。加 `--wheelhouse .cache/wheels` 可使用已准备的离线 wheel |

直接运行 `python -m pytest tests` 仍执行实际 Parser 测试。先按[仓库说明](docs/REPOSITORY.md)准备固定提交的 AIPerf，再按[互操作说明](docs/interoperability.md#实际验证与复现)安装其 entrypoint。若已有集成环境，可用 `UV_PROJECT_ENVIRONMENT=.venv-dev uv sync --frozen --extra report` 单独准备基础环境，再激活 `.venv-dev`。

```bash
bash scripts/check.sh full --junitxml=outputs/tests.xml
```

覆盖范围取决于测试组及可用数据。请单独记录外部依赖、跳过项和未执行的实验。

## 一条请求经过哪些模块

| 阶段 | 主要入口 | 修改时优先验证 |
|---|---|---|
| 来源审计、归一化 | [adapters](src/agentgen/adapters/) · [schema.py](src/agentgen/schema.py) | 未知、观测、派生和合成的边界，完整 Session 截止 |
| 存储与查询 | [corpus.py](src/agentgen/corpus.py) · [catalog.py](src/agentgen/catalog.py) | 不可变 revision、分片校验、只读查询和有界内存 |
| 选样与约束 | [planning.py](src/agentgen/planning.py) · [construction.py](src/agentgen/construction.py) · [sampling.py](src/agentgen/sampling.py) · [workload_validation.py](src/agentgen/workload_validation.py) | 计量单位、有限样本目标及失败状态 |
| 时序与结构 | [arrival.py](src/agentgen/arrival.py) · [prefix.py](src/agentgen/prefix.py) · [replay.py](src/agentgen/replay.py) | 命名空间、DAG、外生与内生时间 |
| 交付 | [artifact.py](src/agentgen/artifact.py) · [exporters.py](src/agentgen/exporters.py) · [token_trace.py](src/agentgen/token_trace.py) | 读取往返、来源限制与表示损失 |
| 用户接口 | [api.py](src/agentgen/api.py) · [cli.py](src/agentgen/cli.py) | Python 与 CLI 一致，错误返回结构化状态 |

改语义前先核对[数据模型](docs/SCHEMA.md)、[统计口径](docs/statistics_api.md)、[回放口径](docs/structure_api.md)及[独立参考向量](tests/fixtures/reference_cases.json)。新增来源参考[扩展指南](docs/EXTENDING.md)。请给变更提供边界反例和可复现命令。

## 文件归属

- `configs/` 是带前置条件的可运行配置。实际数据准备脚本见 [scripts/data](scripts/data/)。
- `data/raw/`、`data/processed/` 和 `data/tokenizers/` 仅供本地使用。先用 `agentgen list --summary` 核对规模，再用 `agentgen list --source NAME` 查目录。Reference Artifact 依赖原 Corpus。多个目录可能属于同一个来源的不同分片。
- 新运行写入 `outputs/` 的独立子目录。共享的证据仅保留可公开的汇总、版本、命令与校验值。不要提交原始文本、Token、服务凭据或下载缓存。
- [来源元数据](data/source_metadata/README.md) 保存第三方许可和出处。
