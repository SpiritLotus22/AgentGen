# 从统计目标构造和比较有限负载

`agentgen calibrate` 把实验目标编译成 `WorkloadSpec`，按允许的顺序尝试变形，输出一份通过复验的 Artifact。`agentgen sweep` 组合实验点，保存每次尝试的状态、漂移和来源重叠。两个入口都使用现有 Corpus、求解器和 Artifact。原有 `generate`、`family` 继续接受原格式。

多轮会话的外部执行结果可按[首 Token 与会话进度](SESSION_IMPACT.md)核对局部等待、依赖释放和整条会话跨度。

## 先跑 Azure

按 [README](../README.md) 建立环境和 `data/processed/quickstart-azure`。图形需要 `report` extra。每次构造选新的输出目录。以下命令从项目根目录执行。

```bash
source .venv/bin/activate
agentgen calibrate configs/workloads/azure.yaml outputs/demo --dry-run
agentgen calibrate configs/workloads/azure.yaml outputs/demo
agentgen validate outputs/demo
agentgen sweep configs/workloads/azure-sweep.yaml outputs/grid --figure outputs/grid.png
```

[azure.yaml](../configs/workloads/azure.yaml) 固定 100 条请求和 ISL 均值、P90、P99、OSL 均值，要求 Pearson 在 −0.33 到 −0.27 内。简写数字表示零业务容差。分位数采用 nearest-rank，算术比较遵循原数值合同。带容差时写 `{target: -0.30, absolute_tolerance: 0.03}`。原生 `constraints` 可叠加条件、来源、覆盖率、溯源和额外统计量。原生软约束沿用原有语义，所有简写目标均为硬约束。

- `requests` 和 `sessions` 二选一。指定 `sessions`、`session` 或 `prefix` 会按完整 Session 选样。此时 `requests` 仍表示最终请求总数。`session.mean_requests`、`mean_turns`、`mean_agents` 分别按 Session 计算请求数、Turn 数、已知不同 Agent ID 数的均值。后者需要完整 Agent ID。原生 Session 约束还能用 `input_length_max` 和 `output_length_max`。
- `selection` 可指定 `seed`、`time_limit_s`、`candidate_budget`、`with_replacement`、`max_copies`、`min_unique`、`ess_floor` 等。默认无替换。到达过程由 `arrival` 独立控制，默认使用对应采样单位的 Poisson、rate 1、seed 0。闭环以实际完成触发后续请求。
- `--dry-run` 只读候选元数据，查看 `source_support`、`planned_support`、有效约束和候选范围。范围是候选成员统计，重叠单元可重复计入。planned 尚未取得可执行性证据。
- `preserve.mode` 可取 `joint` 或 `marginals`。按过滤后的完整候选集去重原请求，先冻结 ISL、OSL 分桶质量，再排除重复使用的来源和应用变形。边界左闭右开，末桶右闭。需要全覆盖成对长度以及覆盖源值的两套边界。给定每桶绝对容差，复验约束保存在 `effective_target`。桶内分布仍可变化。
- Pearson 搜索按当前成对样本的中心和标准差计算标准化变量 x、y，用加权和 Σxy 与 Σ(x²+y²)/2 的比例引导 MILP，多次重估，穿插无附加带的候选搜索。每个解重新计算真实 Pearson。辅助带不可行不能证明原问题不可行，常量向量的相关性未定义。

## 变形与不可行证据

`recipes` 默认是 `[[]]`。显式列表按顺序尝试，每项是一次构造中依次执行的变形。首个成功即停止。每次使用同一组目标，不放宽容差。每条配方独立使用求解预算。查看 `<output>.calibration.json` 的 `attempts` 可核对全部已尝试项，单次报告 `<output>.report.json` 对应最后一次进入构造的报告。失败点没有可用 Artifact。

[azure-long.yaml](../configs/workloads/azure-long.yaml) 先在原始 Azure 上求解，随后才允许合成。它演示 100 条 length-only 请求的 55K、160K、380K、555 和负相关目标。没有为 Azure 假设会话、真实文本、可执行的目标 Tokenizer 或模型服务表现。

- `length_map` 按显式整数节点做单调分段线性插值，最近 quantum 取整，正中间向上。禁止外推。`length_shift` 对 input、output 分别加整数。两者仅处理被改一侧没有关联 Sequence 的已知长度，限制在固定输入、固定输出长度的参考模拟。原始长度保留，计划长度标为 synthetic，清空失效的 actual。
- `selection_space: planned` 在选样前投影全体候选的统一变形。也支持 `inject_prefix`、`suffix_resize` 和明确 fixed_input_counterfactual 的 `output_resize` 的长度投影。涉及具体请求 ID 或继承传播的任意操作不提供这种投影。真实操作仍在 clone 后执行，并重新验证实际结构、长度和目标。`generate` 默认沿用 source 顺序。
- [azure-capacity.yaml](../configs/workloads/azure-capacity.yaml) 和 [agent-tail-check.yaml](../configs/workloads/agent-tail-check.yaml) 是负例，预期退出 2。前者在无条件、全覆盖、固定 Request 分母下比较每桶所需下界与所有候选乘拷贝上限。后者检查分位数目标区间里是否有离散支持值。有限候选池、先前排除或仅变形前的证明不会提升为整个问题不可行。搜索耗尽保留 `search_exhausted`。

## 准备 Agent 数据

固定版本与 [数据来源](DATA_SOURCES.md) 一致。无需推理或 GPU。

```bash
python scripts/data/agent_cohort.py --fetch --extended --tail
python scripts/data/verify_agent_cohort.py
agentgen calibrate configs/workloads/agent-nested.yaml outputs/nested
agentgen sweep configs/workloads/agent-sweep.yaml outputs/prefix --figure outputs/prefix.png
```

只下载 14 个经 SHA-256 校验的 FreeInference 分片。相同文件名可能跨不同发布周，保留周目录。CC-BY-4.0，来源为 [Harvard MadSys FreeInference](https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace/tree/1c66ec06dbe6c25e0810be1ae620cf591a5d21e0)。复用时保留归属、许可和选择说明。脚本不改源请求，保留完整 JSONL 行。产物及行号、选择和排除记录在 `data/raw/freeinference/cohort/`，Corpus 在 `data/processed/`。默认不联网，`--fetch` 显式下载。基础分区使用 8 MiB 行上限、125000 个 Block 和 200 请求的单会话上限。扩展层重新筛查较大行，限定 24 MiB、600000 个 Block 和 500 请求。`--tail` 单独准备固定行，约 105 万 Block。

| Corpus | 用途 |
|---|---|
| agent-causal | 优先嵌套，再按 Block 数选择完整会话，逐条通过 prefix_session_dag |
| agent-observed | 结构可存储，依赖或外部时长不完整，保留用于描述性分析 |
| agent-extended | 优先最深上下文与嵌套调用，单独建库 |
| agent-tail | 单个定向补样 Session。独立测量 380K 附近的支持，不参与原负例 |

相同 user 可有多个 Session。抽取有长度和结构偏好，不能外推线上比例。工具调用共用的批次等待每批统计一次。嵌套时长与依赖沿用 FreeInference Adapter 的推断语义。上下文增长只比较同 Agent 和同模型的相邻输入长度，保留负变化。

### 固定长度下的合成 Prefix

仅在显式 `mode: synthetic_fixed_input` 下重建符号路径，要求确切 ISL 和 Session。拒绝保留有显式继承关系的输入。原 Sequence 保留并记录前序引用，新路径由独立公共根、会话私有段和请求私有后缀组成。有限搜索在每个 Session 内按长度降序轮换分配公共根，用整数二分调整公共和私有深度。达不到目标时保留测量和失败状态。重建不保证历史内容一致性。

令 T 为所有输入的总 Token 数，U 为全局不同前缀路径段的 Token 数之和，S 为每个 Session 单独去重后再相加的 Token 数。用 Trie 重新计数，含首次出现的冷启动代价。

- `shared_input_fraction = (T − U) / T`，表示所有输入中的潜在重复量。
- `cross_session_share = (S − U) / (T − U)`，表示重复量中由跨会话共享贡献的比例。零重复时该比例未定义，无法通过数值目标。
- 两个比例各自应用同一个 `absolute_tolerance`。这套定义只用于显式设计的符号 Block。真实 Cache Hit 仍是 unknown。

## 探索和解释

空轴、超预算、缺少基准字段或路径相互包含会在运行前拒绝整份网格。单个取值构成非法 Design 时，例如请求数为零，保留该点的 `invalid_spec` 和原因，其他有效点可继续运行。只有成功点参与比较。

`base` 填完整 Design。`grid` 为已存在的字段路径到取值列表的映射，按笛卡尔积展开。默认最多 32 个点，包含重复实验。`replicates` 每次增加选样 seed，外生 seed 保持原值。`selection_mode` 取以下之一。

| 模式 | 约束 |
|---|---|
| resample | 各点独立搜索，检查实际交集 |
| fixed | 第一份结果冻结来源单元与份数，后续重新验目标。首点失败则其余点 unavailable |
| disjoint | 排除已成功点的所有来源请求，按整个采样单元操作。点顺序会影响可用范围 |

`sweep.json` 保留点状态与报告路径、已验证点的观测范围、逐对差异、相同 seed 下只改一个轴的比较。对单轴差异同时检查实际来源集合、外生时间多重集和非目标指标。KS、W1 比较请求长度及会话大小，model TV 仅使用已知模型，source_distance 是不同来源请求集合的 Jaccard 距离。`maximize` 选定单一差异指标，先找本次成功点中差异最大的一对，再贪心最大化到已选点的最近距离。没有可比较点对时 `objective_status` 为 unavailable。图中横短线标记网格里的相关性或 Prefix 比例目标。候选集之外的全局最优与生产发生概率都未知。存在失败点则汇总 partial，CLI 返回 2。

```python
from pathlib import Path
import yaml
from agentgen.api import calibrate, compile_design, sweep

design = yaml.safe_load(Path("configs/workloads/azure.yaml").read_text())
spec = compile_design(design)
one = calibrate(design, "outputs/api-point")
many = sweep({"base": design, "replicates": 3, "maximize": "source_distance"},
             "outputs/api-family")
```

### 单独核验实际含重叠请求的 Session

以下命令要求扩展分区。这个多 Agent 案例构造时实测峰值约 2.64 GiB。脚本对同一份 Artifact 注入两种服务时长，以半开区间统计请求峰值并核对所有依赖与汇合。原始时间按网关观测口径解释。

```bash
agentgen calibrate configs/workloads/agent-parallel.yaml outputs/parallel
python examples/parallel.py outputs/parallel
```
