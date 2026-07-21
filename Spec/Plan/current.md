# 当前执行计划

## 2026-07-22 — RLUpdate 模块化整理管线

本轮权威实施方案见项目根目录 `update.md`。当前工作目标是整理完整 `RLUpdate` 的 Module、
Interface、依赖方向和持续训练/评估管线，不再以单次标定或单个 Pair 实验作为计划主体。

当前决策：

- 默认复用 `outputs/Medium质量标定.csv` 和 `outputs/large质量标定.csv` 作为基础精度标定；
- 保留精度标定代码，但训练和推理不隐式重跑；
- 正式延迟统一为 `RLUpdate.src.eval` 输出的 `eval_latency_ms`，不再拆分 detector、
  controller 或 overhead 指标；
- accuracy、balanced、latency 通过统一 ObjectiveRoute 设置权重；
- 本轮只整理延迟标定代码和契约，不执行全量延迟标定；
- Pareto 与固定 Pair 验证使用明确容差，不要求浮点值或前沿集合逐项完全一致。

正式 `eval_latency_ms` 等于 `_benchmark_speed` 的 P50；mean、P90、P95、FPS 仅用于诊断。
新标定 schema 只接受 `eval_latency` 与 `eval_diagnostics`，旧 `raw_latency`、
`real_latency`、`latency_profile` 和 `controller_overhead_ms` 不进入筛选、训练或论文结论。

下方 2026-07-21 POMT 内容保留为历史设计背景；其中涉及旧延迟字段、controller latency、
立即重跑延迟标定或单次实验执行的描述，不再作为当前执行指令，也不保证命令仍可执行。

## 状态总览

---
### 2026-07-21 — 基于精度/延迟标定的 POMT-style 动作空间 PRUNE 计划

#### 1. 目标与边界

从标定 CSV 自动生成 Large、Medium 各自的精简 `(decoder_depth, query_budget)`
动作空间，不在代码中写死 Query 跳变点、候选列表或最终动作数量。

本阶段只改变候选动作集合，不改变 COCO 数据划分、bbox AP 口径、输入分辨率、
后处理配置和延迟测量协议。离线筛选结果必须与原始标定行一一可追溯。

#### 2. 已有输入与当前状态

正式输入：

| 数据 | 路径 | 当前完整性 |
|---|---|---|
| Large 精度 | `outputs/large质量标定.csv` | 正式输入；筛选程序运行时校验 schema、model、网格和 full-val 口径 |
| Medium 精度 | `outputs/Medium质量标定.csv` | 正式输入；筛选程序运行时校验 schema、model、网格和 full-val 口径 |
| Medium 延迟 | `outputs/rlupdate/rfdetr_medium_query300to1_benchmark_latency.json` | 正式输入；4 个 depth × 300 个 query，共 1200 点 |

不在对话中展开读取两份精度 CSV；完整性、字段和键集合由筛选程序执行并写入
`run_manifest.json`。

Medium 精度和延迟网格已经完成 1200 个动作的严格对齐。Large 仍需提供同模型、同网格
的正式延迟 JSON 后单独执行；禁止跨模型复用延迟表。

#### 3. 产物契约

新增离线入口：

```text
python -m RLUpdate.src.prune_action_space
```

输入路径全部由 CLI 提供。每个模型输出独立目录：

```text
outputs/rlupdate/pruned_action_spaces/<run_id>/
├── large/
│   ├── joined_grid.csv
│   ├── jump_regions.csv
│   ├── pareto_front.csv
│   ├── selected_pairs.csv
│   ├── latency_improvements.csv
│   ├── latency_improvements.json
│   ├── action_space.json
│   └── selection_report.json
├── medium/
│   └── ...
└── run_manifest.json
```

`selected_pairs.csv` 保存真实稀疏动作，至少包含：

```text
model_size, depth, query, action_key,
ap, ap_drop, ap50, ap75,
latency_median_ms, latency_min_ms, latency_max_ms,
raw_latency_ms, controller_overhead_ms,
measure_iters, warmup_iters,
is_global_pareto, is_depth_pareto,
jump_region_id, selection_reasons
```

`action_space.json` 同时保存：

- `selected_pairs`：严格 PRUNE 后的稀疏 `(D,Q)` 集合及其 AP、AP drop、延迟、加速比和效用；
- `pareto_front`：AP drop 约束内的完整精度/延迟 Pareto 前沿；
- `best_utility_action`：精度/延迟归一化后按 `0.5/0.5` 加权的最佳点；
- `fastest_feasible_action`：相对 D4/Q300 的 AP drop 不超过 0.030 时的最低延迟点；
- `depth_candidates`：筛选后仍被使用的 depth；
- `query_candidates_union`：兼容现有独立 Query scorer 的 Query 并集；
- `sparse_pair_count`：真实稀疏动作数；
- `cartesian_compat_count`：现有独立 depth/query 接口展开后的动作数；
- 输入文件摘要、筛选参数、代码版本和生成时间。

#### 4. Task 0 — 输入校验与对齐

实现统一 CSV 加载器，按 `(model_size, depth, query)` 对齐：

1. 精度表每个模型必须覆盖其声明的网格，`eval_scope=full_val`、`num_images=5000`。
2. 延迟 JSON 必须包含 `model_size`、`depth_candidates`、`query_candidates`、
   `latency_profile`、`raw_latency`、`controller_overhead_ms`、`warmup_iters` 和
   `measure_iters`。
3. 校验精度 CSV 与延迟 JSON 的 model、depth、query 键集合一致。
4. 检测重复键、缺失键、非有限数值和精度/延迟网格不一致；任一异常均 fail-fast。
5. `model_size=base` 的延迟 JSON 与 Large/Medium 精度文件不允许合并。

验收：每个模型的 `joined_grid.csv` 行数等于精度/延迟键集合的精确交集，并且两侧
不得存在未对齐键；正式 Large/Medium 结果必须分别使用对应模型的延迟 JSON。

#### 5. Task 1 — 延迟 JSON 解析与正式延迟选择

由代码解析延迟 JSON，不人工读取数值或预先填写跳变点。正式排序默认使用：

```text
L(D,Q) = raw_latency["D_Q"]
```

`raw_latency` 表示 detector-only forward 延迟，是跳变检测、Pareto、utility、Pair
选择和加速比的唯一正式延迟指标。`latency_profile` 与 `controller_overhead_ms` 属于旧版
近似 controller 路径的遗留诊断字段，不进入筛选与实验结论。当前 JSON 中每个动作只有
一个已经聚合的标量，不具备跨 repeat 的 min-max、MAD、标准差或复现率；不得从不存在
的重复样本推导这些统计量。

`warmup_iters` 与 `measure_iters` 必须写入报告。若后续 JSON 增加底层样本或多次重复，
再启用中位数、MAD 和重复复现率分支；输入能力由 schema 检测，不写死文件名。

验收：同一 JSON 重复运行产生完全一致的解析结果；正式结果明确标记
`latency_source=raw_latency`，legacy controller 字段不参与计算。

#### 6. Task 2 — 数据驱动的跳变与平台识别

不写死 Q1、Q224、Q225、Q159、Q177 等数值。对每个模型和 depth：

1. 按 Query 数值升序计算 `delta(q)=L(q)-L(q-1)`。
2. 正常相邻波动阈值从当前曲线的 `abs(delta)` 分布分位数自动估计，默认使用
   P99，分位数通过 CLI 配置。
3. 使用可配置前后窗口比较平台中位数；单点尖峰但前后平台不迁移时标为
   `transient_outlier`，不作为 PRUNE 边界。
4. 将相邻或轻微漂移的候选边界自动合并成 `jump_region`。
5. 若输入提供多次重复曲线，再增加同方向复现率门槛；单曲线 JSON 不伪造复现率。

当前 JSON 只提供聚合结果，扫描顺序与重复信息不足，因此边界标记为
`order_unconfirmed`。首次 PRUNE 保留候选区间两侧代表点，不能把单曲线候选描述为
已验证的算子结构边界。

#### 7. Task 3 — 精度约束与 Pareto 前沿

基准动作从输入数据自动推导为网格中最大 depth 与最大 query 的有效动作，并在报告
中记录；CLI 允许显式覆盖，但不在代码中绑定 `(4,300)`。

```text
AP_drop(D,Q) = AP_baseline - AP(D,Q)
```

默认同时生成三份实验 profile，阈值作为参数传入：

| Profile | 最大 AP drop | 用途 |
|---|---:|---|
| strict | 0.005 | 保精度 |
| balanced | 0.010 | 主实验 |
| aggressive | 0.020 | 速度上界 |

每个模型分别计算：

- 全部 `(D,Q)` 上的全局 AP-latency Pareto 前沿；
- 每个 depth 内的局部 Pareto 前沿；
- 每个 profile 下满足精度约束的可行集合。

不以单一加权 utility 作为唯一决策；utility 可保留为排序辅助字段。

#### 8. Task 4 — 自动压缩规则

每个 profile 的最终 `selected_pairs` 是以下集合的并集：

1. 自动推导的基准动作；
2. 满足 AP 约束的全局 Pareto 点；
3. 每个仍有可行点的 depth 上，延迟最低点和局部 Pareto 膝点；
4. 每个数据驱动跳变区间两侧最近的精度可行代表点；
5. 每个稳定延迟平台中，AP 约束内延迟最低的代表点。

随后删除严格支配点和数值近重复点。近重复容差、最小复现率、平台窗口、AP drop
均通过 CLI 或 JSON 配置传入。最终动作数量由数据决定，代码不设 Large/Medium 固定值。

安全约束：

- 每个输出动作必须存在于精度和延迟原始网格；
- 基准动作必须保留；
- 任一 profile 为空时 fail-fast；
- Query 下限由运行配置/模型能力传入。当前训练动作空间的 52 下限必须显式记录，
  不允许筛选器悄悄丢弃 Q<52；
- 输出目录非空时默认拒绝覆盖。

#### 8.1 筛选阈值定义

筛选器必须有阈值，但阈值通过 CLI/JSON 配置，不绑定具体 Query 编号。默认配置：

| 阈值 | 默认值 | 作用 |
|---|---:|---|
| `max_ap_drop` | strict=0.005、balanced=0.010、aggressive=0.020 | 精度可行域 |
| `jump_mad_scale` | 6.0 | 相邻延迟差分的鲁棒跳变阈值 |
| `jump_quantile` | 0.99 | 跳变阈值的分位数辅助下界 |
| `plateau_window` | 5 | 跳变前后稳定平台窗口 |
| `plateau_shift_scale` | 1.0 | 平台迁移量相对跳变阈值的最小比例 |
| `outlier_mad_scale` | 6.0 | 单点延迟尖峰标记 |
| `min_direction_rate` | 0.8 | 有重复曲线时同方向复现率，即至少 4/5 |
| `ap_epsilon` | 0.001 | 近重复动作的 AP 容差，即 0.1 AP 点 |
| `latency_epsilon_ratio` | 0.002 | 近重复动作的相对延迟容差，即 0.2% |
| `runtime_min_query` | 由运行配置传入 | 训练/部署允许的最小 Query，不由筛选器猜测 |

对每个模型和 depth，先计算相邻差分：

```text
delta(q) = L(q) - L(q-1)
center = median(delta)
sigma_robust = 1.4826 * median(abs(delta - center))
T_mad = abs(center) + jump_mad_scale * sigma_robust
T_quantile = quantile(abs(delta), jump_quantile)
T_jump = min(T_mad, T_quantile)
```

使用 `min` 是为了避免真实跳变本身抬高 P99 后导致所有候选都被过滤；最终还必须通过
前后平台迁移检查，不能只凭 `abs(delta) >= T_jump` 判定。

单曲线跳变成立条件：

```text
abs(delta(q)) >= T_jump
且 abs(median(after_window) - median(before_window))
    >= plateau_shift_scale * T_jump
```

有重复曲线时再增加：

```text
same_direction_count / repeat_count >= min_direction_rate
```

若 `sigma_robust=0`，使用非零差分的最小正值和机器数值容差构造阈值，并在报告中
记录退化原因；禁止把阈值静默设为 0。

阈值敏感性必须输出至少三档结果：默认值、较宽松值、较严格值。若候选动作数量对
阈值轻微变化剧烈波动，则该动作空间不进入训练，先补做延迟复测。

#### 9. Task 5 — 现有训练链路兼容接入

当前 `DecoderDepthActionSpace` 与 `QueryBudgetActionSpace` 相互独立，会把候选重新展开
为笛卡尔积。先实现两级接入：

**阶段 A：兼容模式，优先产出实验结果**

- 新增 `--pruned-action-space-json`；
- 从 `action_space.json` 读取 `query_candidates_union`，覆盖配置中的 Query 候选；
- depth 候选同样从文件读取；
- checkpoint、resolved config 和 run summary 记录动作空间文件及摘要；
- 报告 `sparse_pair_count` 与 `cartesian_compat_count` 的差异，禁止把兼容模式描述成
  严格稀疏联合动作空间。

**阶段 B：严格稀疏联合动作，阶段 A 有收益后再做**

- 新增 `JointDepthQueryActionSpace`，动作索引直接映射到 `selected_pairs`；
- policy 输出维度等于 `sparse_pair_count`；
- checkpoint 保存完整 pair 列表并在恢复时校验顺序；
- rollout、reward、latency lookup 和 eval 全部使用同一个 pair key；
- 不再生成未被筛选出的 `(D,Q)` 笛卡尔组合。

阶段 A 不修改 Stage C 训练结论；先用固定动作评估和已有 query scorer 链路验证 PRUNE
候选价值。只有兼容模式的并集膨胀明显时，才进入阶段 B。

#### 10. Task 6 — 验证实验

离线验证：

1. 校验所有输出动作均来自原始网格，AP/latency 可反查。
2. 比较原始 1200、稀疏 pair 数和兼容笛卡尔积数量，分别报告压缩率。
3. 对 strict/balanced/aggressive 输出 AP 下界、最小/最大延迟及 Pareto 覆盖率。
4. 自动生成 Large、Medium 独立报告，不跨模型共享候选集合。

硬件复测：

1. 仅复测每个 profile 的最终动作、跳变区间两侧及少量被淘汰近邻。
2. Query 升序、降序、固定随机顺序各扫描一次，每种顺序至少 5 个 repeat。
3. 标准延迟仍为重复中位数；报告 min-max、MAD、median IQR。
4. 边界位置随扫描顺序移动则标记为设备状态伪影，并重新生成动作空间。

端到端评估：

1. 使用相同 COCO val2017、batch size、AMP、后处理配置复测基准和选中动作。
2. 报告 bbox AP、端到端 latency、per-image latency、throughput 和动作分布。
3. 首轮只证明筛选流程与固定动作收益；没有训练对照时不声称动态策略提升。

#### 11. 测试

新增针对筛选器的纯 CPU 小测试：

- 完整网格对齐与缺失/重复键 fail-fast；
- JSON schema、模型标识和动作键不一致时 fail-fast；
- 单曲线中平台迁移的跳变被保留；
- 孤立尖峰被标记但不成为平台边界；
- Pareto、AP drop、膝点和近重复删除结果可复现；
- Large/Medium 分开筛选；
- 输出中不存在任何依赖固定 Query 数值的规则；
- `action_space.json` 往返加载保持 pair 顺序与摘要一致。

#### 12. 计划中的命令接口

实现后的离线筛选命令：

```bash
conda run -n rfrdp python -m RLUpdate.src.prune_action_space \
  --quality-csv outputs/Medium质量标定.csv \
  --latency-json outputs/rlupdate/rfdetr_medium_query300to1_benchmark_latency.json \
  --latency-source raw_latency \
  --output-dir outputs/rlupdate/pruned_action_spaces/medium_pomt05_ap3_raw_v2_20260721 \
  --profiles balanced:0.030 \
  --baseline-action 4_300 \
  --accuracy-weight 0.5 --latency-weight 0.5 \
  --jump-quantile 0.99 \
  --plateau-window 5 \
  --runtime-min-query 52
```

开发阶段可单独传入 `outputs/letency/base_latency_w400_m50.json` 验证 JSON 解析和跳变
检测，但不能与 Large/Medium 精度 CSV 生成正式结果。该命令只做离线分析，不占用
GPU，不覆盖标定结果。

#### 13. 完成标准

- 同一命令自动处理 Large 和 Medium，分别输出动作数和压缩率；
- 所有 Query 边界来自 CSV，不存在 Q224/Q225 等硬编码；
- Large/Medium 各 1200 个原始动作完整对齐后才生成正式 PRUNE 结果；
- balanced profile 的每个选中动作满足相对 D4/Q300 的 AP drop 不超过 0.030；
- action_space.json 直接包含带 AP/延迟指标的完整约束内 Pareto 前沿；
- 稀疏 pair 集合与兼容笛卡尔积数量分别报告；
- 训练/评估从 `action_space.json` 加载候选，并把文件摘要写入实验记录；
- 顺序复测完成前，跳变结论明确标记为待确认，不描述为已验证算子边界。

---
### 2026-07-15 — 全量 `(depth, query)` 精度标定 CPU 路径优化

**目标**：medium/large 对 `depth=1..4`、`query=1..300` 的每个动作独立执行
完整 COCO val2017 bbox 标定，并保持 `(D,Q) ↔ latency ↔ quality ↔ utility` 对齐。

**实现约束**：

- 每个 `(D,Q)` 使用真实 `run_layers=D` 和实际 decoder query 数 `Q`，不复用其他动作输出。
- 使用 `torch.inference_mode()`，标定阶段不计算 criterion/Hungarian loss。
- DataLoader 启用 `persistent_workers`，动作间不重复创建 worker。
- 每个动作收集 5000 张预测后只调用一次 `CocoEvaluator.update`，最终仍使用官方 `pycocotools` bbox stats。
- 动态低 query 后处理使用 `min(num_select, Q × num_classes)`，避免 Q=1/2/3 时 top-k 越界。
- 不使用输入 Tensor 磁盘缓存；保留正常 dataset decode/transform 路径。

**验证结果**：medium `(4,300)` 完整 5000 张验证，COCO bbox 原生 12 项与旧流程逐项差值为 0；耗时从 127.9 秒降至 55.9 秒，约 2.29×，减少 56.3%。

---
StageC引入了大量的推理延迟（Depth选层继续训练+DPO选择Query），但在推理延迟和精度方面退化严重，暂时搁置其代码的训练过程。

## 当前状态: 2026-05-27 实现完成

### 已完成 — Task 0: GreedyDepthPolicy 移除 + Stage B Stochastic 采样

**问题**: Stage B 的 `GreedyDepthPolicy` 强制 `deterministic=True`（argmax），导致 policy 坍缩时整个 batch 全选同一层数。

**修复**:
- `GreedyDepthPolicy` 类已注释（`train/det/adapter.py`），保留源码和移除原因说明
- 新建 `build_stageb_depth_controller`，直接返回 `IndependentRLController`（无 wrapper）
- Stage B 训练时 `model.training=True` → `deterministic=False` → Categorical 采样，保留 Stage A 分布
- `IndependentRLController` 新增 `fixed_query_budget` 参数，替换默认 300 queries
- CLI 新增 `--fixed-query-budget`（`AdaptConfig`）
- `checkpoint_adapter.build_independent_controller_from_checkpoints` 支持 `fixed_query_budget` 透传
- `train/det/__init__.py` 移除 `GreedyDepthPolicy` 导出
- `tests/RLUpdate/test_depth_cycle.py` 更新测试

**涉及文件**: `src/agents.py`, `src/checkpoint_adapter.py`, `train/det/adapter.py`, `train/det/__init__.py`, `train/cli.py`, `train/config.py`, `tests/RLUpdate/test_depth_cycle.py`, `RLUpdate/README.md`

### 已完成 — Task 1: ABPPO 训练模式 (A→B, 无 Stage C)

**新增 mode**: `ab_ppo`

**新增文件**:
- `train/ab/workflow.py` — `run_ab_ppo` 编排 Stage A (depth_ppo) → Stage B (detector_adapt)，无 Stage C
- `train/ab/__init__.py` — 模块导出

**修改**:
- `train/dispatch.py` — `MODE_RUNNERS` 注册 `"ab_ppo"`

**使用**: `python -m RLUpdate.train --mode ab_ppo --fixed-query-budget 192 --epochs 20 --detector-adapt-epochs 10`

### 已完成 — Task 2: 双条件 Best Checkpoint

- `depth_best.pth`: 按 mAP@50 最高保存（保持现有逻辑）
- `depth_best_latency.pth`: 最终 epoch 额外保存，供 post-hoc eval.py 测量延迟后选择最优
- `mix_best_latency.pth`: Stage C 同等逻辑
- `train/config.py` 新增 `save_best_latency_checkpoint` 函数

### 已完成 — Task 3: 自动化实验脚本

- 新建 `scripts/run_experiments.py`
- 读取 JSON 配置文件（N 组完整参数），串行执行每组 ABPPO 训练 + eval 评估
- 支持 `--skip-train` / `--skip-eval` / `--dry-run`
- 已完成实验目录自动跳过
- 结束后提示调用 `collect_results.py`

### 已完成 — Task1: Spec 文档同步

| 文件 | 更新内容 |
|------|---------|
| `Spec/Algorithm/network.md` | 移除 `GreedyDepthPolicy` 引用，更新为 `build_stageb_depth_controller` |
| `Spec/Train/commands.md` | 新增 ABPPO 命令和 `--fixed-query-budget` 参数 |
| `Spec/map.md` | 新增 `train/ab/workflow.py`、`scripts/run_experiments.py`、`AGENTS.md` 条目 |
| `Spec/PRD/stageb-distribution-checkpoint-experiments.md` | 全部 Task 的 PRD 文档 |

### 已完成 — Task2: 项目级环境约束

- 新建 `AGENTS.md`（项目根目录）：声明 `rfrdp` conda 环境、TORCH 不测试规则
- `tests/models/test_export.py`: 移除 4 个 `@pytest.mark.skipif(not torch.cuda.is_available(), ...)` 装饰器
- 所有 `importorskip("torch")` 模式已清除


## MixTrain 管线状态

- **端到端跑通**：`--mode mix_train` 完整 A → B → C 流程，20+20 epochs 在 COCO 2017 上完成验证
- **Stage 权重指定**：支持 `--stage-a-checkpoint` 复用 depth agent、`--stage-b-checkpoint` 复用 adapted detector，结合 `--run-stage-a` / `--run-stage-b` 控制各阶段是否重跑
- **Stage B 与 RL 控制器的关系**：Stage B（detector adapt）仅训练 decoder/head 参数，RL depth controller 冻结为 stochastic 采样模式（保留 Stage A 分布）。调整 Stage B 的 batch_size / grad_accum_steps 不影响 RL 策略权重，仅影响 detector decoder 的微调效果
-**StageC表现差**   Stage A +DPO带来了不可控的损失和额外的时间损耗，需要大幅度时间进行调整，先暂缓对其的训练；

### Stage A/B 已修复问题
- **CCM 嵌入坍缩**：CCM v2 输出 8 维连续 embedding，score = embedding.mean(dim=-1)。如果 CCM 对大多数图产出相似的 embedding（COCO 中大部分图中等复杂度），actor 的 logits 会坍缩到同一个 argmax。Stage B 改用 stochastic 采样后，坍缩发生时仍有一定探索。
- **GreedyDepthPolicy 已移除**：原 `deterministic=True` 强制 argmax 导致 batch 内全选同一层。已于 2026-05-27 替换为 `build_stageb_depth_controller`，保留 Stage A 学到的完整分布形态。

---

## CCM 额外控制器时间开销分析

CCM (`CountingComplexityModule`) 在 detector forward 中的额外开销：

| 组件 | 操作 | MACs (per image, H=W=20) |
|------|------|--------------------------|
| `proj` | Conv2d(256, 512, k=1) | ~52M |
| `counter` L1 | Conv2d(512, 256, k=3, d=2) | ~472M |
| `counter` L2 | Conv2d(256, 256, k=3, d=2) | ~236M |
| `counter` L3 | Conv2d(256, 256, k=3, d=2) | ~236M |
| `pool` | AdaptiveAvgPool2d(1) | 可忽略 |
| `regressor` | Linear(256, 8) | ~2K |
| `aux_head` | Linear(8, 3) | ~24 |
| **CCM 合计** | | **~1 GFLOP** |

对比：
- RF-DETR backbone (DinoV2): ~100–200 GFLOPs
- Transformer encoder: ~10–20 GFLOPs
- Transformer decoder per layer: ~5–10 GFLOPs

**结论**: CCM 额外开销约 **~0.5–1%** 总 FLOPs。Stage B 即使 batch_size=16，CCM 总开销 16 GFLOPs 仍可忽略。`StateEncoder + Actor/Critic` 的小 MLP 不计入此分析（<0.01%）。

`requires_grad=False` 下，CCM 不构建反向图，无额外显存开销。
