# SGLang 离线缓存对照

`agentgen cache-study` 把同一组输入和同一个访问顺序分别交给 SGLang 0.5.6 的 Python `RadixCache` 与 AgentGen 的逐页参考实现。适合检查分叉、热点、访问顺序和页长如何影响前缀匹配。两边都冷启动，串行运行，比较的是已匹配输入 Token 占全部输入 Token 的比例。

## 准备独立解释器

AgentGen 环境和锁文件无需安装 PyTorch 或 SGLang。显式传入受信任的 `--python`，该解释器需要能导入[官方 SGLang 0.5.6 wheel](https://pypi.org/project/sglang/0.5.6/#files)及其缓存模块依赖。子进程校验版本和四个相关模块的文件 SHA256。代码固定值见 [CPU worker](../src/agentgen/_sglang_cpu.py)。不要把解释器路径放入数据配置。

如果已有兼容的 SGLang 运行环境，可以在项目下创建单独环境，复用原环境的依赖。下面的命令只覆盖新环境中的 Python 包。`SGLANG_BASE` 指向已有环境的 Python，需能提供 torch、triton、sgl_kernel、flashinfer 等依赖。先准备本机适用的 orjson。单独一个纯 Python SGLang wheel 不能提供所有依赖。

```bash
mkdir -p outputs
run=$(mktemp -d outputs/cache-study-XXXXXXXX)
uv venv --system-site-packages --python "$SGLANG_BASE" "$run/engine"
engine="$run/engine/bin/python"
echo 'sglang==0.5.6 --hash=sha256:c32b6a5bafcda41c2f299ed4a1fbe8401946076b4e010fe8feb5b8a9712bf66b' > "$run/sglang.txt"
uv pip install --python "$engine" --no-deps --only-binary :all: \
  --require-hashes -r "$run/sglang.txt"
```

## 用自己的 Trace 运行

先用 [token-trace](TOKEN_TRACE.md) 生成独立请求输入。以下命令从仓库根目录执行。`trace` 为该目录的路径，`engine` 指向上文的解释器。

```bash
cat > "$run/single.yaml" <<EOF
cases:
  - name: baseline
    trace: "$trace"
page_sizes: [4, 16, 64]
capacities_tokens: [0, 8192, 16384, 32768, null]
EOF
agentgen cache-study "$run/single.yaml" "$run/result" --python "$engine"
python scripts/data/verify_cache_study.py "$run/result" --python "$engine"
```

每个 case 使用独立的命名空间和全新空缓存。`name` 唯一，`trace` 必填，路径相对于当前工作目录。支持 `real`、`symbolic`、`length`，保留来源模式。只有第一类表示真实文本重新分词。每个 case 内按物化后的实际 Token ID 比较，`extra_key=None`，不额外按租户、适配器或源数据分隔。需要隔离的输入应单独构造或分开测试。

| `order` | `schedule_dir` | 读取行为 |
|---|---|---|
| `scheduled`，默认 | 省略 | 按原时刻、请求 ID 排序 |
| `grouped`、`round_robin`、`shuffled` | 对应 `agentgen radix` 输出目录 | 验证同源绑定、排程摘要、请求全排列和时间槽 |
| `controlled`、`reverse` | 对应 [prefix-control](PREFIX_CONTROL.md) 输出目录 | 复验有限目标。反向排程要求已发布逆序配对 |
| `chat` | 对应 [chat-family](CHAT_FAMILY.md) 输出目录 | 附带原始 `artifact` 和 `arm`，复算逐轮依赖和就绪顺序。仅支持真实 Token |

配置中 `page_sizes` 是每页 Token 数，`capacities_tokens` 是总 Token 预算，均为互异的整数档位。有限预算须为所有页长的非负公倍数，即每种页长均需满足 `capacity_tokens % page_size == 0`。0 表示不接纳，`null` 表示不限容量。切换页长时保持相同 Token 预算。不要直接复用 `agentgen radix --capacities` 的页数。

Python 等价入口为 `agentgen.api.study_cache(config, destination, python=engine)`，`config` 可传入字典或 `CacheStudy`。后端未安装、版本或模块哈希不匹配、输入依赖不可丢失时返回 `unavailable`。配置错误为 `invalid_spec`，返回值和实际缓存状态不一致为 `violated`。失败时 CLI 退出 2，不会切换到参考实现冒充后端结果。

## 重跑文档实验矩阵

准备[固定的来源和 Tokenizer](TOKEN_TRACE.md)，也可以直接复用[已有的分叉实验](PREFIX_CONTROL.md)。在有写权限的新目录中运行。

```bash
for seed in 20261216 20261217 20261218; do
  python scripts/data/prefix_experiment.py "$run/$seed" --seed "$seed" || exit
done
python scripts/data/verify_prefix_experiment.py "$run"/2026121{6,7,8}
python scripts/data/cache_matrix.py "$run/matrix.json" "$run"/2026121{6,7,8}
agentgen cache-study "$run/matrix.json" "$run/matrix" --python "$engine"
python scripts/data/verify_cache_study.py "$run/matrix" --python "$engine"
```

[文档矩阵生成器](../scripts/data/cache_matrix.py) 读取通过的布局和排程，自动加入已验证的逆序对照。除 `chat` 外，各顺序仅接受独立 Request。Session 不能直接展平。对简单多轮对话可用[对话矩阵生成器](../scripts/data/chat_matrix.py)生成成对实验，详见[输入与回复写回](CHAT_FAMILY.md)。

## 结果和解释边界

- `manifest.json` 保存完整配置、模块哈希、Trace 哈希、排程摘要、来源模式和逐点指标。`events.jsonl` 的每行对应一个实验点，事件顺序与排程一致，记录每次匹配量、要求释放量、实际释放的逻辑位置区间及剩余占用。位置为单调递增的编号，释放区间用起始编号和长度表示。输出不复制请求文本或 Token ID。
- `partial_tail_tokens` 是不满页的尾部总量。`capacity_clipped_requests` 统计完整页前缀仍超预算的请求。每个请求最多接纳前面能放下的完整页，`admitted_tokens` 含已匹配的部分。统计分母始终为完整输入，包括未接纳部分。
- 仅 `chat` 可设 `write_replies: true`，每个输入事件后紧跟一次模拟完成写回。写回改变缓存状态并计入淘汰，匹配量、输入长度和尾页只统计请求事件。`history` 按上一轮输入和回复各自在本轮前缀中的位置拆分匹配量。
- SGLang 每次调用 `match_prefix`，锁定已匹配路径，按缺口调用 `evict`，用逻辑 KV 位置调用 `insert`，最后解锁。使用官方 `create_simulated` 和 LRU。`sglang_excess_evicted_tokens` 是逐次实际释放量超过所需释放量的累计值，同一槽位的容量可反复释放，故累计值可能大于总容量。
- AgentGen 用逐页叶节点 LRU。`difference_tokens` 为 SGLang 匹配量减去参考匹配量。两种实现的压缩粒度、节点分裂和最近访问更新时间不同，有限容量结果允许不同。不限容量时强制两者一致。
- 发布前复验每次匹配的完整页路径、位置序列摘要、释放范围、锁和容量平衡。[独立复算](../scripts/data/verify_cache_study.py) 另用两两 LCP、扁平区间与逻辑访问次序推导压缩节点的分裂及淘汰，不从后端回执推导预期值。可省略该脚本的 `--python` 离线复验既有报告，指定后还会运行两个手算反例。独立复算按请求对展开，适合有界样本。
- 这是输入顺序对照，忽略墙钟间隔、TTL、调度、并发、生成、末 Token 保留和实际 KV 内存分配。不连接推理服务。`runtime_cache_hit` 为 `null`。正逆序即使距离分布相同，也可能因访问顺序引起不同淘汰，差异不能归因于经过的毫秒数。
