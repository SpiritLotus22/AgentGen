# 导入运行结果，比较同一批请求

使用 SessionPlan 并随前序完成释放后续请求时，见[闭环会话对照](SESSION_AUDIT.md)。

在仓库根目录激活环境后运行 `python examples/results.py`。示例在 `outputs/` 下创建一个小型 Artifact、两份合成日志和两个结果目录。三条请求的 TTFT 差值依次为 +20、−50、−90 微秒，平均 −40 微秒。第二条只生成一个 Token，故只有两对有效 TPOT。示例不连接外部服务。

## 接入自己的 runner

1. 选定一个目标验证通过的 Artifact 或执行配置已验证的 Canonical。使用同一个目录创建日志头、派发请求并导入结果。两种导出即便来自同一负载，manifest 哈希也不同。
2. 原样透传请求 ID。Canonical 的 `requests.jsonl` 取 `id`，Python 的 `read_canonical_requests` 取 `row["request"]["id"]`，Token Trace 取 `request_id`。若消费工具重编 ID，派发前要保存一对一映射。不能靠返回顺序、时间戳或相同长度猜测。
3. 日志首行用 `results-header` 创建。只把实测日志标为 `measured`，模拟样例用 `synthetic`。如果知道实际 Tokenizer 版本，用 `--tokenizer` 记录。`backend` 和 `run_id` 可标明实验配置和重复编号，不要放密钥或原文。

```bash
# 先设置 workload 指向这次使用的 Artifact 或 Canonical
mkdir -p outputs
run=$(mktemp -d outputs/run-XXXXXXXX)
agentgen results-header "$workload" --backend my-runner --run-id trial-1 \
    --kind measured --report "$run/events.jsonl"
```

runner 向 `events.jsonl` 追加每次请求的最终记录，每行一个 JSON 对象，允许乱序。下面是格式示例，ID 和数值仅供说明。

```jsonl
{"request_id":"r0","status":"completed","start_us":10,"finish_us":310,"ttft_us":100,"input_tokens":64,"output_tokens":3,"cached_input_tokens":16}
{"request_id":"r1","status":"failed","start_us":20,"finish_us":140}
{"request_id":"r2","status":"not_executed"}
```

```bash
agentgen results "$workload" "$run/events.jsonl" "$run/trial-1" --summary
agentgen validate "$run/trial-1" --summary
agentgen inspect "$run/trial-1"
# 对同一个 workload 另做一次 trial-2 后
agentgen compare-runs "$run/trial-1" "$run/trial-2" --summary --report "$run/diff.json"
```

| 字段 | 合同 |
|---|---|
| `request_id`、`status` | 必填。状态取 `completed`、`failed`、`cancelled`、`not_executed`。未执行请求不能带观测值。无记录另计为 `missing`。 |
| `start_us`、`finish_us`、`latency_us` | 时间均为非负整数微秒，用相同的运行时钟和起点。可单独提供总时长。给出结束时间就要有开始时间，时长必须等于两者之差。 |
| `ttft_us` | 相对开始的首 Token 等待时间。若已知输出为零则不可提供，且不能超过已知总时长。 |
| `input_tokens`、`output_tokens`、`cached_input_tokens` | 非负整数。只记录实际 Token 数。缓存匹配数需同时提供完整实际输入长度，且不得超过它。 |

未知可选值省略或写 `null`。重复键、未知字段、陌生 ID、重复请求和冲突值都会拒绝导入。每个 run 每个 ID 至多一条记录，重试应单独成组。不要附加提示词或响应正文。使用 AIPerf 时可直接导入下节的原生日志。

## AIPerf 原生日志

支持固定版本 AIPerf 0.14.0 的 `profile_export.jsonl`。导出、导入和比较仅需 AgentGen。要运行下列离线写入示例，需另行准备[固定版本的集成环境](interoperability.md#实际验证与复现)。

在仓库根目录激活环境并准备好 [Azure quickstart](../README.md#真实-azure-quickstart) 的 Corpus 后执行以下命令。Azure 样例中的亚毫秒到达在 AIPerf 上存在调度精度损失，因此显式传入 `--allow-lossy`。换用自己的负载前请先核对[导出限制](interoperability.md#aiperf-固定版本适配)。

```bash
mkdir -p outputs
demo=$(mktemp -d outputs/native-XXXXXXXX)
agentgen generate configs/quickstart-azure.json "$demo/workload" --summary
agentgen export "$demo/workload" "$demo/export" --format aiperf --bind-results --allow-lossy
python examples/aiperf_results.py "$demo/export"
```

[示例](../examples/aiperf_results.py)用 AIPerf 自带的写入器生成两份合成日志，反序写入正式请求，额外各写一条预热。随后自动导入并比较。输出中的 `mean_ttft_delta_us` 应为 −250，这是预设的时间差。设 `logs` 为示例输出的 `directory` 后，可以在 CLI 上重新导入并比较。

```bash
for side in left right; do
    agentgen aiperf-results "$demo/export" "$logs/$side-native/profile_export.jsonl" \
        "$demo/$side" --backend offline-example --run-id "$side" --kind synthetic --summary
done
agentgen compare-runs "$demo/left" "$demo/right" --summary --report "$demo/pair.json"
```

接入实测数据时，使用同一份带绑定的 `requests.jsonl` 运行 AIPerf，启用 `--export-level records`，每组 profiling 对每个请求只执行一次。把上面命令里的日志路径、后端和运行名换成实际值，实测时使用 `--kind measured`。原生导入直接读取记录文件，不需要 `results-header` 或聚合报告。

| 内容 | 如何处理 |
|---|---|
| 请求身份 | `--bind-results` 将整批导出及其映射的指纹编码进 `session_id`。通过 `metadata.conversation_id` 查回 AgentGen ID。旧版纯序号 ID 无法证明所属批次，需要重新导出并采集。 |
| 比较范围 | 结果的 `workload_hash` 绑定到 AIPerf 导出包。原始 Artifact 哈希、投影模式和损失保留在 `source` 中。不同导出、不同 Token 计数方式不可混比。 |
| 运行阶段 | 只接受单轮请求和一个 profiling 阶段。预热另计入 `warmup_records`。重复、未知 ID 或混合阶段拒绝导入。取消优先于错误标记，错误正文和 HTTP 跟踪信息不写入结果。 |
| 计时 | 起点用 `request_start_ns` 向下取整至微秒。成功记录取 `request_latency` 和 `time_to_first_token` 的毫秒值，四舍五入至微秒。内容结束后可能还有用量消息，缺少内容延迟时保持未知。失败和取消用记录的结束时间。 |
| 默认 `--token-source usage` | 读取 `usage_prompt_tokens`、`usage_completion_tokens` 和 `usage_prompt_cache_read_tokens`。适用于 prompt 总量包含已缓存部分的服务。缓存计数必须有完整输入分母。 |
| `--token-source sequence` | 读取 `input_sequence_length` 和 `output_sequence_length`。若服务未返回 usage，可以显式选用此项。该模式不混入服务端缓存计数。 |

两套 Token 字段互不填补。用 `--summary` 查看 `coverage` 中各指标的有效请求数。结果目录能独立读回，导出包和原始日志请另行保留以便追溯。日志没有可验证的服务端签名，无法仅凭 ID 判断数据是否来自真实推理。

## 怎样读结果

- `manifest.json` 保存原工作负载的 manifest 哈希、来源、统计和文件校验值。`requests.jsonl` 按 ID 排序，每个请求都保留 `plan`、`result` 和 `derived`。输入、输出差值是实际值减去声明值，优先沿用 `planned_*`，否则使用对应长度字段。输出预算不保证模型按该长度结束。
- 缺失、取消、失败、未执行、无法判断窗口或没有可用的已完成请求时，结果保存在新目录，状态为 `partial`，CLI 退出 2。格式错误或关联失败时不发布结果。`validate` 重算逐条派生字段与汇总，完整性通过的部分结果仍为 `partial`。校验能检查文件一致性，日志真实性由提供方负责。
- 指标取测量范围内的已完成请求。时间窗口以实际开始时间判断，左闭右开，支持 `--measurement-start-us` 和 `--measurement-end-us`。遵守原负载的测量窗口、预热和 Session offset。声明的 primer 必须先完成。窗口内开始、窗口后完成的请求计入 `drained`。
- 普通日志的 TPOT 为 `(latency_us - ttft_us) / (output_tokens - 1)`，需要已知总时长、TTFT 和至少两个实际输出 Token。[流式回放](SERVING.md#流式计时与缓存比较)使用最后一个 Token 到达时刻计算 TPOT，另报完整响应时长和可观测 ITL。每个统计都有独立的有效数量和覆盖率，分位数使用 nearest rank。缓存比例以有缓存计数的请求为范围，分子为匹配 Token 总量，分母为对应输入 Token 总量，分母为零时返回 `null`。
- 吞吐分母从测量起点（未指定时取首个入窗开始）算至测量终点和最后入窗请求完成时间中的较晚者。失败和取消也占用时间。分子只计已完成请求或其实际输出 Token 总量。缺记录、窗口归属不明、入窗起止时间不全或分母为零时不报速率。实际输出缺失时不报输出吞吐。
- `compare-runs` 要求负载、计划、来源类型、声明的 Tokenizer 和窗口一致。每项 `delta` 先逐请求计算右减左，再汇总双方均成功且该指标均有值的请求。`paired_cache` 也只用双方都有观测的请求，`throughput` 列出各自整次运行的值。两次运行入窗成功的请求集合不同则返回 `partial`，并报告各自独有数量。比较前自行确认两套 runner 的计时点和缓存口径一致。

Python 入口见 [examples/results.py](../examples/results.py)。`agentgen.api.read_results(path)` 返回已复核的 manifest 和逐请求记录。导入与比较适用于可放入内存的有限工作负载。

## 不启动推理的两种用法

CPU 回放可执行 `agentgen replay "$workload" --service-us 1000 --results "$run/cpu" --summary`。它注入服务时长，来源为 `cpu_replay`，不推算 TTFT、生成 Token 或缓存命中。

如果已经用 [RAG 脚本](../examples/rag.sh) 的可选 SGLang CPU 环境生成 `cache`，将 `out` 设为脚本打印的目录。下列步骤仅读取已有实验数据。

```bash
arm="$out/family/hot_first"
for capacity in 8192 32768; do
    agentgen cache-results "$arm/artifact" "$arm/tokens" "$out/cache" \
        "$out/hits-$capacity" --case hot_first --page-size 16 \
        --capacity-tokens "$capacity" --summary
done
agentgen compare-runs "$out/hits-8192" "$out/hits-32768" --summary
```

该入口限定原始 `scheduled` 顺序、独立冷启动请求、真实 Token Trace 和[固定版本的 SGLang CPU 记录](CACHE_STUDY.md)。容量也可用 `unbounded` 表示实验中的无界点。读入时核对 Token、顺序、槽位、淘汰与汇总。`offline_cache` 的 `completed` 只表示完成了缓存查找。两次比较须使用同一条 Trace。这里没有在线 KV 命中率、推理时延和生成吞吐。
