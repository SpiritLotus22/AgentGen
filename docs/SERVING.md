# 把真实 Token 和到达时间交给 SGLang 或 vLLM

如果想比较同一批请求在两个引擎上的表现，先准备一次 Artifact 和 `real` Token Trace，再从这同一份输入导出两套请求。完整的输入 ID 直接进入请求体，不经过解码、拼接、补齐或再次分词。两个服务应使用相同模型、Tokenizer、模板和上下文配置。

## 离线跑通

在仓库根目录激活环境。先按 [Token Trace 指南](TOKEN_TRACE.md) 准备 SQuAD validation 和固定 Qwen Tokenizer。执行 `bash examples/rag.sh`，将脚本打印的运行目录赋给 `out`。也可以使用已有的独立请求 Artifact 和 Token Trace。

```bash
arm="$out/family/hot_first"
mkdir -p outputs
testdir=$(mktemp -d outputs/requests-XXXXXXXX)
for backend in sglang vllm; do
    agentgen serving "$arm/artifact" "$arm/tokens" "$testdir/$backend" \
        --backend "$backend" --model Qwen/Qwen2.5-0.5B-Instruct \
        --context-limit 2048 --stream --summary
    agentgen validate "$testdir/$backend" --summary
done
python examples/serving.py "$testdir/sglang" "$testdir/vllm"
```

导出和校验不会发送请求。[示例](../examples/serving.py)通过 `httpx.MockTransport` 在内存中接收两组请求。它会等待原时间表，包括第一条请求之前的空闲时间。上述 RAG 样本约需一分钟。每个流式响应模拟生成 `min(3, 输出预算)` 个 Token，不提供缓存观测。将示例打印的 `directory` 赋给 `results` 后查看两份 `synthetic` 结果。

```bash
agentgen validate "$results/0" --summary
agentgen validate "$results/1" --summary
agentgen compare-runs "$results/0" "$results/1" --summary
```

先看 `outcomes` 和 `failures`，再看 `timings` 中各指标的有效数、覆盖率、P50 和 P99。比较时看 `delta` 中各项的配对数与均值。示例的延迟受本机事件循环影响，只用于验证采集与分析。去掉两条导出命令中的 `--stream` 即可使用原来的非流式模式，示例每条请求返回一个合成输出 Token。

## 使用已有的发送器

```python
from agentgen.api import read_serving

manifest, rows = read_serving(bundle)
endpoint = manifest["endpoint"]
for row in rows:
    request_id = row["request_id"]
    scheduled_start_us = row["start_us"]
    body = row["body"]
    # 把 body 作为 POST 的 JSON，另存 request_id 与实际起止时间
```

`requests.jsonl` 每行包含原请求 ID、相对回放起点的微秒偏移、长度、来源引用和 `body`。发送时只传 `body`。外层 ID 是 AgentGen ID，内层 ID 从 Trace 哈希和 AgentGen ID 派生。每个包内唯一，同时回放同一个包的多个副本时需要隔离请求 ID 空间。

| 目标与协议依据 | POST 路径 | 原始 Token | 输出上限 | 关联响应 |
|---|---|---|---|---|
| [SGLang 0.5.6](https://github.com/sgl-project/sglang/blob/v0.5.6/python/sglang/srt/managers/io_struct.py) | `/generate` | `input_ids` | `sampling_params.max_new_tokens` | `meta_info.id` 与 `rid` 相等 |
| [vLLM 0.11.0](https://docs.vllm.ai/en/v0.11.0/api/vllm/entrypoints/openai/protocol.html#vllm.entrypoints.openai.protocol.CompletionRequest) | `/v1/completions` | `prompt` 整数数组，`add_special_tokens=false` | `max_tokens` | [响应 ID](https://docs.vllm.ai/en/v0.11.0/api/vllm/entrypoints/openai/serving_completion.html) 为 `cmpl-` 加 `request_id` |

默认非流式，指定 `--stream` 或 Python 的 `export_serving(..., stream=True)` 后使用 SSE。两者均使用单候选、温度 0，允许提前遇到 EOS。输出预算是上限。SGLang 原生端点由部署决定模型，`--model` 在包里记录预期模型名。vLLM 请求还会携带该名称。不要用公共 `X-Request-Id` 头覆盖每条请求的 ID。

## 按时间表回放

只有显式调用 `run_serving` 才会通过传入的客户端发送请求。下面只定义函数。调用前，请确认客户端指向有权测试的服务，设置超时，并核对服务与 `manifest["trace"]["tokenizer"]` 中的 revision 和文件摘要。AgentGen 无法从服务别名校验远端词表。

```python
from agentgen.api import run_serving

async def measure(bundle, destination, client):
    return await run_serving(
        bundle, destination, client=client, run_id="trial-1",
        kind="measured", max_in_flight=8,
    )
```

传入带服务根地址的 `httpx.AsyncClient`，目录选择新路径。程序在发送前验证整个包，使用单调时钟和绝对到达偏移。同一时刻按请求 ID 排序。并发上限只限制在途请求，饱和时延后派发，保留原计划。每条结果记录 `plan.scheduled_start_us`、`result.start_us`、`derived.dispatch_lag_us`。偏差包括调度、客户端开销和等待空位的时间。`summary.dispatch_lag_us` 统计所有实际派发。比较两种服务时先检查派发偏差。

- 计时从客户端调用 POST 到完整响应返回，包含传输开销。非流式响应不提供 TTFT 和 TPOT。吞吐分母从回放起点开始，包含首请求前的空闲时间。
- 读取服务报告的实际输入、输出及缓存计数。未知保持为空。HTTP 错误、超时、响应 ID 错配、异常结束、计数冲突、已知输入长度漂移及超预算输出会留下失败记录，运行状态为 `partial`。`source.failures` 按原因计数。程序不重试，不跟随重定向。结果不保存模型返回正文。
- 仅接受独立、冷启动、固定输入且允许导出的真实 Token Trace。超出上下文预算时整批拒绝。Session、Turn、DAG 或带初始状态的负载继续用 [Canonical](interoperability.md)。请求包包含可还原文本的 Token，请放在受控目录。
- 见[结果分析](RESULTS.md)。两次回放要用同一个原始 Trace、相同的模型声明和运行类型。服务端若改变了 Token 内容但长度不变，仅凭用量字段无法发现。缓存比例只在服务提供对应计数时可用。

## 流式计时与缓存比较

`run_serving` 从请求包读取模式。SGLang 使用 `meta_info.completion_tokens`，兼容累计或增量的输出 ID 表示。vLLM 使用 [continuous_usage_stats 和 include_usage](https://docs.vllm.ai/en/v0.11.0/api/vllm/entrypoints/openai/protocol.html#vllm.entrypoints.openai.protocol.StreamOptions)，逐帧读取 `usage.completion_tokens`，再核对末尾空 `choices` 的总量。仅支持这两种有累计计数的协议。仅返回文本增量的兼容服务缺少必要计数，会留下失败记录。

客户端在收到完整 SSE 事件时打点。同一 HTTP 数据块中完成的事件共用时间，间隔可为零。只有累计生成数增加时才记录 `result.token_arrivals` 的一对值，依次为距 POST 开始的微秒数与累计生成数。空文本可能对应特殊 Token，以计数为准。不要用这些时间推断引擎内部的执行时刻。

| 字段 | 计算范围 |
|---|---|
| `ttft_us` | 首个报告正生成数的事件到达时间，忽略心跳和零计数帧。零输出时未知 |
| `last_token_us`、`tpot_us` | 最后一次计数增长的时间。TPOT 取 `(last_token_us - ttft_us) / (output_tokens - 1)`，至少需要两次增长。只有一帧时即使包含多个 Token 也留空 |
| `latency_us` | 客户端完整响应时间，包含尾部 usage、`[DONE]` 和连接读完的等待 |
| `summary.stream.inter_chunk_us` | 每条成功请求内相邻两次计数增长的到达间隔，汇总单位为间隔 |
| `summary.stream.itl_us` | 仅保留相邻两次各增加一个 Token 的间隔。覆盖率分母为成功请求逐条计算的 `max(实际输出数 - 1, 0)` 之和 |
| `summary.throughput` | 成功请求、实际输入和输出 Token 各自每秒速率，包含等待及失败请求占用的时间 |

例如累计计数在第 11、31 微秒分别为 1、2，完整响应耗时 153 微秒，则 TTFT 为 11 微秒，TPOT 和唯一一个可观测 ITL 均为 20 微秒。若同一帧直接报告 2 个 Token，TTFT 仍可观测，TPOT 和 ITL 均未知。

成功需要正常结束原因 `stop` 或 `length`、相符的身份及计数、`[DONE]` 和完整读回。中断时保留已验证的到达记录，`result.output_tokens` 留空，`result.failure` 给出原因。超时、传输失败、截断、计数冲突和显式取消分开记录。显式取消状态为 `cancelled`，通用 `abort` 仅视为异常结束。中途已收 Token 的请求数见 `summary.stream.interrupted_after_tokens`。失败和取消不进入成功延迟分布。调用方取消整个 Python 任务会中止运行，不发布结果包。

`agentgen inspect "$results/0"` 的 `manifest.summary.stream.ttft_by_cached_input` 按服务报告的缓存 Token 数分为零、正数、未知。使用 `compare-runs` 时，两边须同为流式或同为非流式，且使用相同 Trace、模型和结果类型。流式比较的 `paired_cache.ttft_delta_us_by_cache_change` 按右侧相对左侧的缓存数增加、持平、减少、未知，汇总同一请求的 TTFT 差值。未报告缓存数时保留未知。缓存分组仅用于描述关联，比较时还需检查派发偏差和并发设置。

## 可选的外部验证

在安装了相应依赖的独立环境中执行[验证脚本](../scripts/verify_serving.py)，无需启动服务。`tokdir` 为含 `tokenizer.json` 的固定 Tokenizer 目录。每行由具有相应依赖的 Python 执行。

```bash
python scripts/verify_serving.py "$arm/tokens" "$testdir/sglang" --consumer sglang --tokenizer-dir "$tokdir"
python scripts/verify_serving.py "$arm/tokens" "$testdir/vllm" --consumer openai --tokenizer-dir "$tokdir"
python scripts/verify_serving.py "$arm/tokens" "$testdir/vllm" --consumer vllm --tokenizer-dir "$tokdir"
```

`sglang` 调用原生 `GenerateReqInput` 和 `SamplingParams` 校验。`openai` 在内存中捕获客户端序列化后的 HTTP 请求，`vllm` 需要 vLLM 0.11.0 并调用原生 `CompletionRequest`。请在对应后端的环境中分别验证。
