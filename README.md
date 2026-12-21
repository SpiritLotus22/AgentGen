# AgentGen

AgentGen 用公开 Trace、真实文本和显式合成的数据构造 LLM Serving 工作负载。你可以指定请求数、输入和输出长度的分布、到达过程与共享前缀，检查有限样本是否达标，再将结果交给下游工具回放。

Python 包、导入名和命令名均为 `agentgen`，支持 Python 3.11–3.13。

| 报告 | 在线阅读 | 下载 |
|---|---|---|
| AgentGen 功能交付报告 | [功能、采样效果与验收示例](docs/reports/agentgen.md) | [PDF](docs/reports/agentgen.pdf) |
| 分离式推理中 Worker 晚绑定的收益边界 | [Prefill 耗时假设如何影响仿真结果](docs/reports/worker-binding.md) | [PDF](docs/reports/worker-binding.pdf) |

## 跑通第一个例子

在仓库根目录执行以下命令。安装完成后，[离线示例](examples/quickstart.py) 无需下载数据或模型，也不需要 GPU。

```bash
uv sync --frozen
source .venv/bin/activate
agentgen --version
python examples/quickstart.py
```

如果锁文件中的镜像不可达，用 Python 3.11–3.13 执行 `python scripts/install_locked.py .venv-local`，再运行 `source .venv-local/bin/activate`。脚本从 `uv.lock` 导出固定版本和校验值，通过 uv 配置的索引安装 wheel。已有本地 wheel 时可追加 `--wheelhouse /path/to/wheels` 完全离线安装。此路径会新建环境并安装当前代码快照，修改源码后需重新安装。

示例从 20 条合成请求中无放回抽取 8 条，要求平均输入长度恰好为 512 Token。它会重新打开产物、验证目标并读回导出的请求。成功时会打印 `"requests": 8`、`"mean_input_tokens": 512` 和本次运行目录。每次运行都会在 `outputs/` 下新建一个目录。

| 打开哪个文件 | 可以检查什么 |
|---|---|
| `corpus/manifest.json` | 原始候选、数据版本和分片校验值 |
| `artifact/manifest.json` | 实际选中的请求、约束、调度与验证结果 |
| `canonical/requests.jsonl` | 可逐行消费的请求及序列引用 |
| `canonical/arrivals.jsonl` | 外生到达时间，单位为微秒 |

## 用自己的 CSV 或 JSONL

准备三列 `id,input_length,output_length`，长度单位为 Token。先用[示例 CSV](examples/requests.csv) 跑通下面的命令。换成[示例 JSONL](examples/requests.jsonl) 时，请换一个 Corpus 目录并同步修改[配置中的 sources](configs/workloads/local.yaml)。

```bash
mkdir -p outputs
run=$(mktemp -d outputs/local-XXXXXXXX)
agentgen import local examples/requests.csv data/processed/local-demo --revision demo-v1
agentgen explain configs/workloads/local.yaml
agentgen generate configs/workloads/local.yaml "$run/workload" --report "$run/full.json"
agentgen validate "$run/workload"
agentgen replay "$run/workload" --service-us 1000 --summary
```

示例从 6 条合成记录中选出 4 条，平均输入长度恰好为 512。终端默认显示摘要，管道和文件重定向保留完整 JSON。报告和图表请选择新文件名。自有数据默认留在本机，使用 Reference Artifact 回放。字段、时间单位和实测到达模板见[本地请求数据](docs/USAGE.md#本地请求数据)。

## 真实 Azure quickstart

```bash
bash examples/azure.sh
agentgen list --summary
```

[Azure 示例](examples/azure.sh) 使用固定版本的公开 CSV，下载上限 1 MiB。它会校验 SHA-256，导入前 1,000 条，按[配置](configs/quickstart-azure.json)选择 64 条不同请求，再验证和导出。已有原始文件和 Corpus 通过校验后可复用。

| 目标 | 约束 |
|---|---|
| 平均输入长度 ISL | 1,000 ± 100 Token |
| 平均输出长度 OSL | 250 ± 25 Token |
| 到达时间 | 保留源时间间隔，最早请求移至零点 |

检查脚本打印的 `outputs/azure-…/` 目录。那里有每步的 JSON 报告、引用源 Corpus 的 `artifact/`、自包含的 `canonical/` 和 `portable/`。Azure 没有原始文本、会话和前缀身份。需要真实输入时，见 [SQuAD、HumanEval 和 WildChat](docs/TOKEN_TRACE.md)。

### 修改配置再试一次

复制 [quickstart-azure.json](configs/quickstart-azure.json) 后可以调整请求数、seed 或约束。配置里的路径相对于启动命令的目录解析。以下命令使用原配置和新的 seed。

```bash
run=$(mktemp -d outputs/experiment-XXXXXXXX)
agentgen generate configs/quickstart-azure.json "$run/workload" --seed 17 --dry-run
agentgen generate configs/quickstart-azure.json "$run/workload" --seed 17
agentgen validate "$run/workload" --report "$run/check.json"
agentgen fidelity data/processed/quickstart-azure "$run/workload" --report "$run/drift.md"
agentgen export "$run/workload" "$run/stream" --format canonical
agentgen validate "$run/stream"
agentgen replay "$run/stream" --service-us 1000 > "$run/replay.json"
```

下游只需要完整的 `stream/` 目录。最后一条命令给每个 LLM 请求注入 1,000 微秒服务时间，可用来核对到达与依赖。它不调用模型，结果不能用于推断真实延迟或吞吐。

`--dry-run` 只检查候选和计划。最终约束以 `validate` 返回的 `target_validation` 为准。失败时 CLI 返回非零退出码和 JSON 状态。[状态与复现说明](docs/USAGE.md#失败状态与复现) 区分不可行、搜索预算耗尽、缺少输入和实际违约。

## 找到合适的数据，再检查目标

```bash
agentgen catalog --has text --details
agentgen explain configs/workloads/azure.yaml
run=$(mktemp -d outputs/design-XXXXXXXX)
agentgen generate configs/workloads/azure.yaml "$run/artifact"
agentgen validate "$run/artifact"
```

第一条命令按本机已导入的真实文本查询。只准备了 Azure 时返回 0 条匹配。后面三条使用 Azure 示例中的 1,000 条候选，尝试构造 100 条请求，同时控制 ISL、OSL 和相关性。`planned` 表示预检尚未发现阻碍，最终以实际生成和验证为准。

多次查询可以复用[目录索引](docs/USAGE.md#筛选请求和复用索引)。想用真实输入控制共享前缀，见[长文档对照实验](docs/TOKEN_TRACE.md#长文档对照实验)。

## 按任务查找

| 我想做什么 | 入口 |
|---|---|
| 选数据，了解字段与限制 | [数据来源](docs/DATA_SOURCES.md) · `agentgen list --source azure` |
| 用 SQL 查 Corpus，或用 Python 读写工作负载 | [CLI 与 Python API](docs/USAGE.md) · [示例代码](examples/quickstart.py) |
| 控制分位数、联合分布、会话和前缀，扫描多组参数 | [calibrate 与 sweep](docs/EXPERIMENTS.md) · [可运行配置](configs/workloads/) |
| 量化生成前后的差异，检查对照实验保留了哪些特征 | [Fidelity 报告](docs/FIDELITY.md) · [排程对照配置](configs/radix/fidelity.yaml) |
| 无放回抽取完整 Session，检查采样偏差、等待长尾和请求峰值 | [配对抽样与离线示例](docs/SESSION_PANEL.md) |
| 在全量执行中单独统计样本，复用原始根时钟进行独立回放 | [会话位置与外部测量](docs/SESSION_PROJECTION.md) · [示例](examples/projection.py) |
| 对同一批 Session 改变工具耗时、轮间隔、并行度和前缀复用，按完成事件释放后继 | [会话行为对照与分布图](docs/BEHAVIOR.md) |
| 让满足约束的样本更接近来源分布 | [多目标保真采样](docs/FIDELITY.md#生成时减少多项偏差) · [Azure](configs/workloads/azure-refine.yaml) · [完整 Agent 会话](configs/workloads/agent-refine.yaml) |
| 固定请求和顺序，控制到达率、突发程度和前缀回访时间 | [时间重采样](docs/RETIME.md) · [Azure](configs/workloads/retime-azure.yaml) · [SQuAD](configs/workloads/retime-prefix.yaml) |
| 构造输入 Token、比较访问顺序和页容量 | [Token 与 Radix 实验](docs/TOKEN_TRACE.md) |
| 给 SGLang / vLLM 准备真实 Token 请求，按原时间回放并比较 TTFT、TPOT 和吞吐 | [请求包与流式计时](docs/SERVING.md) · [离线回放示例](examples/serving.py) |
| 控制多层前缀树、滑窗工作集、复用距离分布和时间局部性 | [多维 Prefix 控制](docs/PREFIX_CONTROL.md) |
| 固定 RAG 的实际文档与输入长度，比较排列和访问顺序 | [rag-family 用法](docs/RAG.md) |
| 按请求 ID 对齐两次运行，比较 TTFT、TPOT、吞吐和缓存匹配 | [日志格式](docs/RESULTS.md) · [离线示例](examples/results.py) |
| 导入 AIPerf 的 `profile_export.jsonl` 并比较两次运行 | [原生日志接入](docs/RESULTS.md#aiperf-原生日志) · [原生写入器示例](examples/aiperf_results.py) |
| 用 SGLang RadixCache 复核匹配与淘汰 | [cache-study 离线运行](docs/CACHE_STUDY.md) |
| 用真实多轮对话比较等待时间与回复写回 | [chat-family 复现步骤](docs/CHAT_FAMILY.md) |
| 查看采样前后差异 | [统计图与选样图](docs/VISUALIZATION.md) · 选装 `uv sync --frozen --extra report` |
| 使用预热、会话初始位置或历史上下文 | [初始状态](docs/INITIAL_STATE.md) · [依赖与回放](docs/structure_api.md) |
| 接入下游工具 | [Canonical JSONL、AIPerf 与精度损失](docs/interoperability.md) |
| 理解代码、运行测试、增加 Adapter | [开发指南](CONTRIBUTING.md) · [扩展接口](docs/EXTENDING.md) |

## 数据与复现

[仓库说明](docs/REPOSITORY.md) 列出了配置、数据位置和可选依赖。原始数据、Corpus、Tokenizer 和运行输出留在本地。使用或分享数据前，请核对[来源与许可](data/source_metadata/README.md)。

AgentGen 区分观测、派生、推断和合成。共享前缀表示潜在复用。实际缓存命中率、生成长度、吞吐和延迟需要在目标框架中测量，详见[能力边界](docs/LIMITATIONS.md)。
