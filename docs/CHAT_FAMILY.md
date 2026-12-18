# 真实多轮对话与回复写回

`agentgen chat-family` 让同一批对话在不同等待条件下重复出现。可以据此检验，同一用户回来时，上一轮输入和回复各有多少位置仍能匹配完整缓存页。每组实验固定会话、文本、Token 和首轮到达，只改变声明的等待参数。

## 从已有输入开始

准备同一份 Session 驱动的 Artifact 和由它导出的 [real Token Trace](TOKEN_TRACE.md)。用 `artifact`、`trace` 和 `out` 指定路径，输出目录必须是新路径。

```bash
agentgen chat-family "$artifact" "$trace" configs/radix/chat-family.json "$out"
```

[配置](../configs/radix/chat-family.json)指定正整数 `service_us` 和一组有唯一名称的 `arms`。本例用单个串行服务台，每轮服务固定 20 ms。已有的 `Turn.think_time_us` 原样保留，包括 0。只有缺失的等待才使用该组的 `missing_think_us`。此参数可省略，遇到需要补值的轮次时返回 `unavailable`。末轮之后无需等待。

1. 仅 Session 首轮使用 Artifact 中的外生开始时刻。之后每轮的就绪时刻等于上一轮完成时刻加上等待时间。
2. 按就绪时刻先到先服务，并列按 Session ID。实际排到的开始时刻取就绪时刻与服务台空闲时刻的较大值。排空所有请求。
3. `manifest.json` 绑定输入和调度参数。每份 `arm-NN.jsonl` 保存身份、轮序、就绪/开始/完成微秒及本轮前等待，`think_synthetic` 标记本次补值。`mean_intervening_requests` 是同会话相邻两轮间其他请求数的均值，`queue_wait_us` 为所有请求排队时间之和。

```python
from agentgen.api import read_chat_order

rows = read_chat_order(artifact, trace, out, "pause")
assert all(a["finish_us"] <= b["start_us"] for a, b in zip(rows, rows[1:]))
```

Python 构造入口为 `agentgen.api.build_chat_family(artifact, trace, config, out)`，可传字典或 `ChatFamily`。读取时重新绑定输入，复算所选顺序和时间。内存中的 `input_ids` 和 `recorded_output_ids` 包含数据内容，请按来源授权处理。排程文件不复制它们。

## 用 WildChat 复现

在仓库根目录启用环境。需要 [WildChat-1M 固定分片](../configs/datasets/wildchat_source.json) 和 [Qwen 本地分词文件](../configs/datasets/tokenizer.json)。已有文件会按 SHA-256 校验。缺文件时，第一条准备命令按 HTTP Range 取第 0 个 row group，第二条也会准备 [SQuAD 和 HumanEval 的小样本](TOKEN_TRACE.md)。不需要模型权重。使用数据前查阅 [WildChat 许可和内容注意事项](../data/source_metadata/wildchat/README.md)。

```bash
source .venv/bin/activate
python scripts/data/fetch_wildchat_subset.py
python scripts/data/text_sources.py fetch
mkdir -p outputs
run=$(mktemp -d outputs/chat-XXXXXXXX)
for seed in 20261216 20261217 20261218; do
  p="$run/$seed"
  python scripts/data/chat_experiment.py "$p" --seed "$seed"
  agentgen chat-family "$p/artifact" "$p/tokens" configs/radix/chat-family.json "$p/family"
done
python scripts/data/verify_chat.py "$run"/2026121{6,7,8}
python scripts/data/chat_matrix.py "$run/matrix.json" "$run"/2026121{6,7,8}
```

`configs/radix/wildchat.json` 是参数模板。脚本会按这次输出的 Corpus 路径、会话数和 seed 填入配置。

[取样脚本](../scripts/data/chat_experiment.py) 默认取至少 3 轮的 32 段完整会话，可改 `--min-turns` 和 `--sessions`。源行按 `SHA256(UTF8("seed/从零开始的行号"))` 排序，同组无放回。各 seed 间允许重叠。`cohort.json` 记录实际行号、排除数、数据版本和生成参数。按 [WildChat 配置](../configs/radix/wildchat.json) 以 5 Session/s 的 Poisson 过程合成首轮到达。后续轮次无独立 RPS 目标。独立脚本回查原始消息并手工拼接该 Qwen 模板，验证每轮输入和回复。

## 比较两种缓存策略

按 [cache-study 说明](CACHE_STUDY.md) 准备可信的 SGLang CPU 解释器 `engine`，接上文运行。

```bash
agentgen cache-study "$run/matrix.json" "$run/cache" --python "$engine"
python scripts/data/verify_cache_study.py "$run/cache"
```

也可以自行在 `CacheStudy.cases` 中填写下面的条目。`order: chat` 需要 `artifact`、`trace`、`schedule_dir` 和 `arm`。所有路径相对命令执行目录。其他顺序不能启用回复写回。

```yaml
name: pause-with-history
order: chat
artifact: example/artifact
trace: example/tokens
schedule_dir: example/family
arm: pause
write_replies: true
```

- `write_replies: false` 为默认值，只处理输入。开启后，每条输入访问后追加一次模拟完成访问，使用本轮输入拼接已记录的回复，不添加结束符、模板后缀或下一轮用户消息。再次匹配和插入会更新压缩边的访问时间，也可能引发淘汰。
- 开启时 `events.jsonl` 内的事件以输入、写回交替排列，从第 0 项开始只给偶数项计分。`sglang_fraction` 和 `reference_fraction` 的分母都是全部请求输入 Token，写回查询不进分子或分母。尾页和 `capacity_clipped_requests` 只计输入，`capacity_clipped_writes` 单列写回，淘汰量计全部操作。
- 每个点的 `history` 统计 SGLang 在后续轮次中匹配的上一轮输入区间和上一轮回复区间。前者可包含更早的历史。按匹配长度和区间求交，匹配位置不等于确定缓存由哪个请求贡献。即使仅写输入，另一段相同前缀也可能覆盖回复位置。

## 边界

仅支持冷启动、`fixed_input`、完整顺序会话、每轮一个 LLM 请求。首轮为用户消息，可带系统头。后续必须逐字保留全部已有消息并追加上一轮记录的助手回复和一条新用户消息。同时要求上一轮输入 Token 拼接回复 Token 是本轮输入的精确前缀。工具、跨请求边、上下文改写、Token 边界不稳定及缺少真实回复等情况不自动降级。独立请求入口仍拒绝直接打散会话。

全部时间是用于产生顺序的参考值。缓存回放只看访问顺序，无 TTL、并发、Decode、实际 KV 池或在线调用。真实文本来自记录，Token 由指定模板重新计算，写回是模拟操作。不能据此推断实际 Cache Hit、吞吐或 TTFT。
