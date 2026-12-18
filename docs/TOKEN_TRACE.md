# 可执行的输入 Token 与访问顺序对照

在仓库根目录启用项目环境。以下命令仅在本地生成输入，不请求模型。示例从 [SQuAD 和 HumanEval 固定清单](../configs/datasets/text.json) 获取约 16.4 MB 数据和约 7.1 MB [Qwen 文件](../configs/datasets/tokenizer.json)，不下载权重。已有匹配文件按摘要复用。

```bash
source .venv/bin/activate
python scripts/data/text_sources.py fetch
python scripts/data/text_sources.py build
python scripts/data/verify_text_sources.py
rev=7ae557604adf67be50417f59c2c2f167def9a775
tok=(--tokenizer-dir "data/tokenizers/Qwen2.5-0.5B-Instruct/$rev"
     --tokenizer-revision "Qwen/Qwen2.5-0.5B-Instruct@$rev")
mkdir -p outputs
out=$(mktemp -d outputs/radix-demo-XXXXXX)
agentgen generate configs/radix/squad.json "$out/artifact"
agentgen validate "$out/artifact"
agentgen token-trace "$out/artifact" "$out/tokens" --mode real "${tok[@]}"
agentgen radix "$out/tokens" "$out/orders" --seed 20261216 \
    --prefix-tokens 64 --page-size 16 --capacities 0 16 64 256 1024 4096
python scripts/data/verify_radix.py squad "$out"
echo "$out"
```

**输入合同**。原 Artifact 仍是 Workload 的依据。导出先检查 Artifact、有限目标和来源可分发标记。只处理默认冷启动和固定输入。目标 Tokenizer 使用本地文件摘要、revision 和模板，禁用自动截断和填充。结果是不可覆盖的目录，含 manifest.json 和 requests.jsonl。每行给出 request_id、dataset_id、session_id、turn_id、group_id、input_ids、input_length、output_length、output_length_semantics、start_us。input_ids 是可直接传给支持预分词输入接口的整数列表。保留 Tokenizer 版本，禁止二次套模板、添加 BOS 或先解码再重分词。目标模型的上下文上限和实际支持的 ID 仍需在对接时检查。输出字段只给预算或参考长度，不提供生成结果。原文、代码、消息和可逆 Token 留在本地，按各源许可及隐私要求使用。

- `real` 要求导入时传入相同的 `--tokenizer-dir` 和 `--tokenizer-revision`。SQuAD 输入为 `context + "\n\nQuestion: " + question + "\nAnswer:"`，输出选第一条标注。HumanEval 输入为原始 prompt，输出选参考实现。WildChat 输入通过固定聊天模板附加生成提示。逐条按相同方法复算输入与参考输出，核对 ID 及计划长度。源 ISL、OSL 和未观测时间仍为空。
- `symbolic` 接收只有 Block 的输入。以 namespace、hash_kind、token_count、identity 标识块。按固定 seed 和 SHAKE256 生成普通 ID，同一块内容一致，分叉首 Token 强制不同，避免虚增 LCP。未知尾部默认拒绝，显式 `--allow-unknown-tail` 后按请求分离。词表或贪心分配无法分开分支返回 `search_exhausted`。块内部真实文本与细粒度共享不可恢复。
- `length` 仅允许无内容、无已知 Prefix 的输入。按请求合成不同首 Token，可用作零共享对照。两种合成均从基础词表排除 added tokens 和已配置的特殊 Token。重建需固定整个样本、seed、算法版本和词表。合成 Token 不能用于语义质量评估。

**访问顺序**。只有独立的 Request 到达可进入 `radix`。Session、Turn 等结构化输入仍可读取 Token，但需要关联 Artifact 保留依赖和调度。非 Request 驱动时 start_us 为空。对真实多轮会话，使用 [chat-family](CHAT_FAMILY.md) 校验历史，按上一轮完成和等待时间调度。

以下四种 `radix` 排程只存 request_id 和 start_us，文件顺序用于打破同刻并列。四种顺序都使用原时间槽和同一组请求，允许单个请求的时刻改变。其他时间相关目标需要另验。

| 文件 | 排序规则 |
|---|---|
| scheduled.jsonl | 原始时间升序，同刻按请求 ID |
| grouped.jsonl | 按前 K 个 Token 完全相等分组，组按首次出现排列，组内稳定。短输入用全部 Token |
| round_robin.jsonl | 在相同分组间轮转，每轮各取一条 |
| shuffled.jsonl | 按 seed 与请求 ID 的 SHA-256 排序 |

在运行上面命令的同一终端读取这次实验的输出。

```bash
python - "$out" <<'PYTHON'
import sys
from pathlib import Path
from agentgen.api import read_radix_order

base = Path(sys.argv[1])
rows = read_radix_order(base / "tokens", base / "orders", "round_robin")
assert all(len(r["input_ids"]) == r["input_length"] for r in rows)
PYTHON
```

`read_radix_order` 核对两个 manifest 和文件摘要、请求置换与时间槽后，按实际排程返回带 input_ids 的记录。仅需原始输入时用 `manifest, rows = read_token_trace(path)`。对应 Python 构造入口为 `agentgen.api.export_token_trace` 和 `agentgen.api.study_radix`。分析面向有限样本，会在内存中加载当前 Trace。

**指标**。对所有 Token 序列做字典序排序，相邻 LCP 之和为全局无限容量下的重复输入量。真实排程相邻 LCP 用于描述局部性。有限容量参考树只接纳完整页，按路径区分同内容页，冷启动、串行处理，当前请求最多固定前 capacity 页，淘汰最久未访问的非固定叶页。分母为全部输入 Token，含不满页的尾部。该参考不模拟完成时间、并发、Decode、调度、前缀哈希实现或实际硬件。不要把结果换算成线上命中率、吞吐或 TTFT。

需要把独立请求的真实 Token 和时间表交给引擎时，见 [SGLang 与 vLLM 消费指南](SERVING.md)。

## 长文档对照实验

如果需要控制分叉深度、每支请求数，或在复用距离直方图相同的条件下改变时间局部性，见[多维 Prefix 控制](PREFIX_CONTROL.md)。

准备上文的 SQuAD validation 和 Qwen Tokenizer 固定文件后，在仓库根目录执行。此脚本直接读取已核验的原始 Parquet，不依赖上一轮实验目录。

```bash
mkdir -p outputs
run=$(mktemp -d outputs/documents-XXXXXXXX)
for seed in 20261216 20261217 20261218; do
  python scripts/data/document_sweep.py "$run/$seed" --seed "$seed" \
    --documents 3 --queries 10 --targets 0 0.3 0.6 0.9 --tolerance 0.01 || exit
done
python scripts/data/verify_document_sweep.py "$run"/2026121{6,7,8}
```

每个 seed 选 3 个标题。一个标题下，按原文件顺序保留每个不同段落首次出现的记录，取 10 个不同段落对应的问题。按固定种子和标题或问题 ID 的 SHA256 排序选择。采用 SQuAD 1.1 的真实段落、问题和第一条参考答案。拼接出的文档是同标题节选，段落轮转和 Poisson 到达均由实验定义。归属和改编许可见 [SQuAD 来源](../data/source_metadata/squad/SOURCE.md)。

对每篇文档的 N 个问题，第一条使用原顺序。之后约 round(N × 目标比例) 条也使用原顺序，最多 N−1 条。其余问题从各自不同的段落开始循环，所有问题都保留完整的段落集合。每条输入完整重分词，复验答案位置。共享量按输入 Token 的完整字典序相邻 LCP 总和除以全部输入 Token 计算。分组和轮转的细小意外共享也计入实测。

每个点保存 `corpus/`、`artifact/`、`tokens/` 和 `orders/`。构造后读取同一 seed 的请求身份、长度、参考答案预算、分组和逐条到达时间进行配对。独立验证脚本还会从原始文件重建文本并重新分词，用两两 LCP 和独立叶页淘汰算法复核。

**以每个 seed 的 `experiment.json` 判断实验成败。** 单份 Artifact 的校验只覆盖其自身目标。同一 seed 内控制字段不同返回 `violated`。当前轮转配方未命中实测目标则返回 `search_exhausted` 并保留所有点。两者退出码均为 2。目标为 0 时仍可能有少量共享，不会强制改写 Token。每页 16 Token 的串行参考值不代表实际引擎命中。
