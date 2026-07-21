# RLUpdate 模块化整理与持续实验管线计划

## 1. 文档定位

本文描述的是 `RLUpdate` 的代码级整理方案，不是一次标定、一次 Pareto 筛选或一次固定
Pair 实验的操作记录。目标是提高代码可阅读性、Module 独立性、实验可复现性，并形成一条
可以持续复用的训练与评估管线。

本计划覆盖：

- 统一训练入口、配置解析和模式分发；
- Depth PPO、Query DPO、Detector Adapt、CCM、Mix 等训练 Module；
- 动作空间、策略、reward、rollout、checkpoint 和部署 Adapter；
- 基础精度标定、设备延迟标定、Pareto 筛选和固定 Pair 评估；
- 精度、平衡、延迟三种目标路由；
- artifact、日志、评估报告和测试。

## 2. 已确定的工程与实验口径

### 2.1 整理目标

1. `RLUpdate` 按稳定职责拆成深 Module，调用者只依赖小而明确的 Interface。
2. 训练模式只负责编排 Stage，不复制 PPO、DPO、评估、checkpoint 和报告实现。
3. 数据流保持单向，禁止训练算法反向依赖 Workflow 编排实现。
4. 所有实验入口最终都通过统一 Config、ObjectiveRoute、Evaluation 和 Artifact seam。
5. 保持现有 checkpoint 和命令的迁移兼容，不覆盖历史实验结果。

### 2.2 Eval 延迟定义

正式延迟只采用 `RLUpdate.src.eval` 在固定 `(D,Q)` 下产生的统一 eval 指标：

```text
real val image
  -> preprocessing
  -> model.eval()
  -> direct fixed (D,Q)
  -> detector forward
  -> detection output
```

正式筛选指标为 `eval_latency_ms`，定义为
`_benchmark_speed(...)["latency_ms_p50"]`。测量时：

- 使用真实验证集图像和统一 detector eval 路径；
- `model.eval()`、`torch.inference_mode()`；
- D/Q 作为 detector 固定执行参数直接注入；
- GPU 计时包含 warmup 和 CUDA synchronize；
- 记录 batch size、输入分辨率、AMP/精度、设备和样本范围；
- data loader 等待、预处理和后处理不进入 model-forward 计时区间；
- 固定 Pair 与动态策略均使用同一 eval 计时实现，不再拆分 detector、controller 或
  overhead 延迟；
- mean、P90、P95 和 FPS 只作为同次 eval 的诊断统计，不参与跳变、Pareto、reward 或
  checkpoint 选择。

新的正式 schema 只提供一份 `eval_latency` 动作映射和 `eval_diagnostics`。旧 JSON 中的
`raw_latency`、`real_latency`、`latency_profile`、`controller_overhead_ms` 不再由正式筛选
或训练入口读取；需要参考时只能作为历史实验资产使用。

### 2.3 基础精度标定

精度标定代码继续保留，但默认不重新执行。当前正式基础标定资产为：

```text
Medium: outputs/Medium质量标定.csv
Large:  outputs/large质量标定.csv
```

这些 CSV 作为动作先验供后续筛选、训练和推理复用。Config 中保存默认映射，CLI 可以显式
覆盖；业务代码不写死路径。

基础精度标定代表“基础 detector 权重在完整 COCO val 上的静态 D/Q 质量表”。Detector
Adapt 或后续训练改变权重后，不自动重跑1200点标定；新 checkpoint 的最终精度由通用
COCO eval 给出。报告必须区分：

- `baseline_quality_ap`：基础精度 CSV 中的先验值；
- `checkpoint_eval_ap`：当前训练 checkpoint 的实际 COCO eval 值。

只有基础权重、数据划分、输入分辨率、后处理或指标实现变化时，才显式执行精度重标定。

### 2.4 延迟标定执行状态

本轮只整理延迟标定 Module、Interface、CSV 契约和测试，不运行全量设备延迟标定。

当前已有 Medium 延迟数据可作为迁移和筛选开发输入，但必须在 manifest 中标记
`source=legacy`。新的 detector eval 延迟表何时重跑，由后续实验阶段单独决定，不能作为
本轮代码整理的完成条件。

### 2.5 Pareto 验证容差

Pareto 验证不要求浮点字符串、单点 AP 或整个前沿集合逐项完全一致。

默认容差：

```text
ap_equivalence_epsilon       = 0.001
ap_validation_tolerance      = 0.003
latency_equivalence_ratio    = 0.02
latency_validation_tolerance = 0.05
```

含义：

- 动作身份 `(model_size, depth, query)` 必须严格一致；
- 计算 Pareto 时，AP 差不超过 `0.001`、延迟差不超过 `2%` 可视为近似等价；
- 固定 Pair 完整 val 复测与基础标定 AP 的绝对差不超过 `0.003` 即通过；
- 设备延迟复测与标定值相对差不超过 `5%` 即通过；
- 最佳点在等价邻域内移动不判失败，但必须仍满足 AP gate 且未被显著支配；
- 结论关注前沿形状、可行域、路由推荐和加速方向，不追求测量噪声下的逐值相等。

## 3. 目标管线

```text
Step 0  TrainEntry
          │  CLI / Config / provenance
          ▼
Step 1  CalibrationRegistry
          │  默认基础精度 CSV + 当前设备延迟资产
          ▼
Step 2  ActionCatalog
          │  网格对齐 / 跳变 / Pareto / 稀疏 Pair
          ▼
Step 3  ObjectiveRoute
          │  accuracy / balanced / latency
          ▼
Step 4  Workflow Orchestration
          │  Depth / Query / Detector Adapt / CCM / Mix
          ▼
Step 5  RuntimeExecution
          │  合法 Pair -> detector
          ▼
Step 6  Evaluation
          │  COCO AP / detector latency / route gate
          ▼
Step 7  ArtifactStore
             checkpoint / log / CSV / report / manifest
```

每一步都是独立 Module。上游只通过 Interface 向下游传递类型化结果，不读取下游内部文件、
私有函数或字符串字典键。

## 4. 目标目录与依赖方向

建议逐阶段迁移到以下结构；迁移期间保留旧 import Adapter，不做一次性大规模移动。

```text
RLUpdate/
├── train/
│   ├── entry.py                 # TrainEntry
│   ├── cli.py                   # 仅参数声明
│   ├── config.py                # Config schema 与 resolver
│   ├── dispatch.py              # mode -> Workflow
│   ├── orchestration.py         # Stage graph 与 checkpoint 复用
│   └── workflows/
│       ├── depth.py
│       ├── query.py
│       ├── detector_adapt.py
│       ├── ccm.py
│       └── mix.py
├── action/
│   ├── catalog.py               # 稀疏 Pair 与动作合法性
│   ├── manifest.py              # action_space.json
│   ├── pareto.py                # 跳变、Pareto、utility
│   └── routes.py                # 三种 ObjectiveRoute
├── policy/
│   ├── depth.py
│   ├── query.py
│   ├── complexity.py
│   ├── ppo.py
│   ├── dpo.py
│   ├── rollout.py
│   └── checkpoint.py
├── runtime/
│   ├── decision.py              # ActionDecision
│   ├── detector_adapter.py
│   ├── masks.py
│   └── dispatch.py
├── evaluation/
│   ├── coco.py
│   ├── detector_latency.py
│   ├── policy.py
│   └── gate.py
├── calibration/
│   ├── registry.py
│   ├── quality.py
│   ├── latency.py
│   ├── tables.py
│   └── legacy.py
├── artifacts/
│   ├── store.py
│   ├── schema.py
│   └── provenance.py
└── deploy/
    ├── controller.py
    ├── checkpoint.py
    └── evaluate.py
```

单向依赖：

```text
TrainEntry
  -> Config
  -> Dispatch
  -> Workflow Orchestration
       -> Policy Training
       -> RuntimeExecution
       -> Evaluation
       -> ArtifactStore

CalibrationRegistry -> ActionCatalog -> ObjectiveRoute
ObjectiveRoute -> Workflow / Reward / EvaluationGate / CheckpointSelection
Evaluation -> RuntimeExecution
Deploy -> ActionCatalog / Policy / RuntimeExecution / Evaluation
```

禁止依赖：

- DepthPolicyTraining 不得导入 DetectorAdaptation Workflow；
- Workflow 不得读取另一个 Workflow 的私有函数或字符串 report key；
- Evaluation 不得依赖训练循环；
- RuntimeExecution 不得写 CSV、计算 reward 或运行 COCO evaluator；
- Policy 不得直接解析标定文件；
- ArtifactStore 不得理解 PPO、DPO 或 detector 业务语义。

## 5. 核心 Module 的整理方式

### 5.1 TrainEntry 与 Config

当前涉及：

```text
RLUpdate/train/__main__.py
RLUpdate/train/cli.py
RLUpdate/train/config.py
RLUpdate/train/defaults/*.json
RLUpdate/train/dispatch.py
```

整理内容：

1. `__main__.py` 只调用 `TrainEntry.run()`；
2. `cli.py` 只声明 CLI，不构造 action space，不推导训练摘要；
3. `ConfigResolver` 只做 schema、默认配置、CLI override 和路径解析；
4. 派生 Stage graph、checkpoint 复用和 skip 逻辑移入 Orchestration；
5. 默认值只有一个权威来源，删除 dataclass、JSON、CLI 三处重复默认；
6. 四个模型 JSON 只保留模型差异，公共 COCO/runtime 配置由基础配置继承；
7. 启动时输出完全解析后的 `resolved_config.json`。

新增统一配置段：

```json
{
  "objective": {
    "route": "balanced",
    "accuracy_weight": 0.5,
    "latency_weight": 0.5,
    "max_ap_drop": 0.03
  },
  "calibration": {
    "quality_source": "baseline",
    "quality_csv": null,
    "latency_source": "existing",
    "latency_table": null
  },
  "action_space": {
    "manifest": null,
    "profile": "balanced"
  }
}
```

`quality_csv=null` 表示从 CalibrationRegistry 按 model size 解析默认基础 CSV，不表示禁用
质量标定。无法解析时 fail-fast，不静默退回即时标定。

### 5.2 ObjectiveRoute

精度、平衡、延迟不是三个复制的训练 Workflow，而是同一 ObjectiveRoute Interface 的三个
Adapter：

| 路由 | 默认精度权重 | 默认延迟权重 | AP安全门 | 主要用途 |
|---|---:|---:|---:|---|
| `accuracy` | 1.0 | 0.0 | 保留 | 优先质量，延迟仅记录 |
| `balanced` | 0.5 | 0.5 | `ap_drop<=0.030` | 默认路由 |
| `latency` | 0.0 | 1.0 | `ap_drop<=0.030` | 约束内优先速度 |

权重是路由默认值，不是写死值。CLI 和 Config 可以覆盖，但必须满足：

```text
accuracy_weight >= 0
latency_weight >= 0
accuracy_weight + latency_weight = 1
```

ObjectiveRoute 统一向以下调用者提供决策：

- Pareto 推荐点和稀疏 Pair 排序；
- Depth reward 与 Query preference pair；
- Mix joint objective；
- eval gate；
- best checkpoint 选择；
- 最终报告的 route score。

各 Workflow 不再自行解释 `speed_coef`、`accuracy_coef`、latency profile 或
`save_best_latency_checkpoint`。

### 5.3 CalibrationRegistry

职责：解析并校验训练/筛选所需的基础标定资产。

Interface 输出：

```text
CalibrationBundle
├── model_size
├── quality_table
├── latency_table | None
├── source_hashes
└── protocol_metadata
```

规则：

1. Medium/Large 默认加载当前基础精度 CSV；
2. `accuracy` 路由可以在没有延迟表时运行；
3. `balanced` 和 `latency` 路由要求已有延迟资产，否则 fail-fast；
4. 本轮不触发任何自动标定；
5. 标定生成命令是显式维护入口，不从训练 Workflow 隐式调用；
6. 精度和延迟表按 `(model_size,depth,query)` 对齐；
7. legacy JSON 通过 Adapter 转换为统一内存表，业务代码不感知历史字段。

### 5.4 ActionCatalog 与 Pareto

当前涉及：

```text
RLUpdate/src/action_spaces.py
RLUpdate/src/action_space_manifest.py
RLUpdate/src/prune_action_space.py
RLUpdate/src/calibration_utility.py
```

整理内容：

1. `ActionCatalog` 是合法稀疏 `(D,Q)` 的唯一权威来源；
2. 不再把 depth union 与 query union 的笛卡尔积当作正式动作空间；
3. `calibration_utility.py` 的重复 Pareto/阈值实现合并到 `action/pareto.py`；
4. 跳变、可行域、Pareto、utility、近重复合并都是纯函数；
5. 阈值来自 RouteConfig，不在多处定义；
6. manifest 中每个 Pair 保存 AP、AP drop、detector latency、route score 和来源；
7. 训练、评估和部署只能通过 `ActionCatalog` 获取 Pair。

输出：

```text
joined_grid.csv
accuracy_jumps.csv
latency_jumps.csv
latency_improvements.csv
pareto_front.csv
selected_pairs.csv
route_recommendations.csv
selection_summary.csv
action_space.json
run_manifest.json
```

`route_recommendations.csv` 同时记录 accuracy、balanced、latency 三条路由的推荐点，不需要
为三种路由重复生成三套网格。

### 5.5 Policy Training

当前涉及：

```text
RLUpdate/src/agents.py
RLUpdate/src/ppo.py
RLUpdate/src/rollout.py
RLUpdate/src/reward.py
RLUpdate/src/complexity.py
RLUpdate/src/mix/*
RLUpdate/train/depth/workflow.py
RLUpdate/train/query/workflow.py
```

整理为：

- `DepthPolicyTraining`：action、rollout、reward、GAE、PPO update；
- `QueryPreferenceTraining`：preference collection、dominance、DPO update；
- `ComplexityTraining`：特征提取、CCM pretrain、artifact；
- `JointPolicyTraining`：组合 Depth/Query loss，不复制两边的数据收集逻辑。

统一类型：

```text
ActionDecision
RolloutBatch
RewardBatch
PreferenceDataset
PolicyArtifact
```

训练 Module 返回类型化 artifact，不返回含 `best_checkpoint`、`final_checkpoint` 等不稳定
字符串键的任意字典。

### 5.6 Workflow Orchestration

当前模式保留，但重新解释为 Stage graph：

| mode | Stage graph |
|---|---|
| `depth_ppo` | DepthPolicyTraining |
| `query_dpo` | QueryPreferenceTraining |
| `ccm_pretrain` | ComplexityTraining |
| `ab_ppo` | DepthPolicyTraining -> DetectorAdaptation |
| `depth_cycle` | Depth -> DetectorAdaptation -> Depth |
| `mix_train` | Depth -> DetectorAdaptation -> JointPolicyTraining |

Orchestration 只处理：

- Stage 顺序；
- StageInput/StageResult；
- checkpoint reuse/resume；
- skip 和失败传播；
- cycle/final report 汇总。

PPO、DPO、COCO eval、latency lookup、文件复制和 checkpoint payload 组装不得写在
Orchestration 中。

### 5.7 RuntimeExecution

当前涉及：

```text
src/rfdetr/models/lwdetr.py
RLUpdate/src/runtime_masks.py
RLUpdate/src/modeling.py
RLUpdate/src/agents.py 的 controller 部分
```

模型执行整理为：

```text
DetectorFeatures
  -> Policy（动态模式）或 FixedPair（静态模式）
  -> ActionDecision
  -> RuntimeExecution
  -> DetectionOutputs + RuntimeTrace
```

`ActionDecision` 至少包含：

```text
pair_index
depth
query_budget
requested_depth
requested_query
```

静态 fixed-action eval 直接构造 `ActionDecision`，不实例化 controller。动态模式才调用
Policy。`lwdetr.py` 只消费 ActionDecision，不计算 reward、不写日志、不解析 manifest。

batch 内不同 depth 的执行语义必须明确：

- batch size 1：自然支持逐图 Pair；
- batch size > 1：使用 Batch 级 Depth 策略或显式 Grouped Dispatch；
- 禁止把 `max(depth)` 执行后仅记录逐图 depth 描述为逐图加速。

### 5.8 Evaluation

当前涉及：

```text
RLUpdate/src/eval.py
RLUpdate/src/deploy_eval.py
RLUpdate/train/depth/workflow.py 中的 eval
RLUpdate/train/query/workflow.py 中的 eval
RLUpdate/train/mix/workflow.py 中的 eval
RLUpdate/train/det/runtime.py 中的 gate
```

统一 EvaluationRequest：

```text
checkpoint
dataset
action_mode = fixed | policy
action_catalog
objective_route
quality_metrics
latency_metrics
runtime_protocol
```

EvaluationResult 统一包含：

```text
coco_ap
coco_ap50
coco_ap75
eval_latency_ms
throughput
action_distribution
route_score
gate_decision
```

评估分两类：

1. `DetectorEvaluator`：固定 Pair 的通用 COCO eval 与 `eval_latency_ms`；
2. `PolicyEvaluator`：动态策略的 AP、动作分布和同口径 `eval_latency_ms`。

两者共享 dataset/model/postprocess 和计时实现；不再生成组件级延迟或 overhead 推算值。

### 5.9 ArtifactStore

当前配置、日志、checkpoint 和报告写入散落于 `config.py`、各 Workflow、Detector Adapter、
Mix 和脚本中。统一 ArtifactStore 后：

```text
run_dir/
├── resolved_config.json
├── run_manifest.json
├── train.jsonl
├── eval_summary.json
├── route_summary.csv
├── checkpoints/
│   ├── latest.pth
│   ├── best_accuracy.pth
│   ├── best_balanced.pth
│   └── best_latency.pth
└── stages/
    └── <stage_name>/stage_result.json
```

ArtifactStore 统一处理：

- 非覆盖输出目录；
- git commit、命令、seed、环境、设备和输入摘要；
- checkpoint 命名和 payload schema；
- JSON/JSONL/CSV 序列化；
- Stage artifact 引用；
- 失败状态和恢复点。

`scripts/run_experiments.py` 只生成 RunSpec 并调用 TrainEntry；
`scripts/collect_results.py` 只消费稳定 Artifact schema，不再解析自由格式日志。

### 5.10 Checkpoint 与 Deploy

当前 `checkpoint_adapter.py` 通过状态字典形状推断多种历史结构。整理后：

1. 新 checkpoint 使用显式 `schema_version`；
2. policy、CCM、query selector、detector 和 optimizer 状态分区保存；
3. LegacyCheckpointAdapter 集中处理旧 payload；
4. deploy 只消费 PolicyArtifact、ActionCatalog 和 RuntimeExecution；
5. 训练期 Agent 内部结构不再直接泄漏到 deploy；
6. ONNX/量化继续作为部署 Adapter，不反向影响训练 Module。

## 6. 持续执行管线

### Step 0：解析运行请求

输入：mode、model size、ObjectiveRoute、checkpoint、dataset、输出目录。

输出：`ResolvedRunConfig` 和 `run_manifest.json`。

### Step 1：解析基础标定资产

- 默认读取当前模型的基础精度 CSV；
- 读取显式指定或已有设备延迟资产；
- 本轮不自动执行精度或延迟标定；
- 记录文件摘要和 legacy 状态。

### Step 2：构建动作目录

- 严格对齐 D/Q 键；
- 计算跳变、可行域和容差 Pareto；
- 一次生成三种路由推荐；
- 输出 `ActionCatalog` 和分析 CSV。

### Step 3：选择 ObjectiveRoute

- `accuracy`：主要依据质量；
- `balanced`：默认0.5/0.5；
- `latency`：在 AP gate 内主要依据 detector latency；
- 路由贯穿 reward、preference、checkpoint、eval gate 和最终报告。

### Step 4：执行 Stage graph

- 独立 Stage 可以单独运行；
- 组合 mode 只编排 Stage；
- 每个 Stage 读类型化输入、写类型化结果；
- checkpoint 可显式复用，不根据目录猜测。

### Step 5：统一评估

- 训练中轻量 gate 与最终完整 COCO eval 使用同一 Evaluation Interface；
- 固定 Pair 与动态策略分别报告；
- 固定 Pair 与动态策略统一报告 `eval_latency_ms`；
- 所有指标注明协议。

### Step 6：汇总与恢复

- ArtifactStore 写稳定报告；
- collect_results 读取 schema；
- 中断后按 StageResult 和 latest checkpoint 恢复；
- 失败实验也保留状态与原因。

## 7. 标定维护入口

### 7.1 精度标定

保留独立命令，用于基础资产失效时显式更新：

```text
python -m RLUpdate.calibration.quality
```

默认训练和推理不调用该命令。更新基础 CSV 时必须生成新文件并更新 Registry，不覆盖旧表。

### 7.2 延迟标定

保留设备级独立执行入口，但不定义第二套延迟指标：

```text
python -m RLUpdate.src.refer_cali
```

该入口直接复用 `RLUpdate.src.eval._benchmark_speed`，对每个固定 D/Q 运行真实验证图片并输出：

```text
eval_latency.json
```

正式值为 P50；mean、P90、P95、FPS 写入 `eval_diagnostics`。文件不包含 controller、raw、
real 或 overhead 字段。本轮只实现/整理代码和测试，不执行全量 GPU 标定。

## 8. 实施阶段

### Phase 0：行为锁定与测试基线

目的：重构前锁定现有有效行为，不依赖完整训练。

工作：

- 为六种 mode 增加 CLI/config/dispatch contract 测试；
- 为 action、reward、rollout、PPO、DPO 增加核心行为测试；
- 为 Stage checkpoint 输入输出建立 characterization test；
- 把正式测试统一放在根目录 `tests/`；
- 不把 `outputs/` 中的历史测试当作测试集。

### Phase 1：Config、ObjectiveRoute 与 ArtifactStore

工作：

- 引入统一 ObjectiveConfig 和三种 Route Adapter；
- 收敛默认配置来源；
- 抽离 provenance、日志、报告和 checkpoint 写入；
- 保持旧 CLI 参数映射到新 Config；
- dry-run 输出 Stage graph、Route 和标定资产，不加载权重。

验收：六种 mode 的 resolved config 和现有命令语义兼容。

### Phase 2：CalibrationRegistry、ActionCatalog 与 Pareto

工作：

- 默认注册当前 Medium/Large 基础精度 CSV；
- 引入统一 calibration table 和 legacy Adapter；
- 合并重复 Pareto 实现；
- 一次输出三路由推荐；
- 加入 AP/延迟容差；
- 训练和 eval 从 ActionCatalog 读取合法 Pair。

验收：不运行新标定，也能使用现有资产生成可追踪 ActionCatalog。

### Phase 3：Evaluation 与 RuntimeExecution

工作：

- 抽离通用 COCO evaluator；
- 抽离固定动作 detector latency evaluator；
- `lwdetr.py` 消费 ActionDecision；
- static fixed-action 路径不实例化 controller；
- 统一 runtime trace 和 action distribution；
- 将各 Workflow 内重复 eval 替换为 Evaluation Interface。

验收：固定 Pair 的输出与旧路径在容差内一致；不执行全量延迟标定。

### Phase 4：训练 Module 与 Workflow Orchestration

工作：

- 从 depth/query/mix workflow 提取训练实现；
- Stage graph 统一 checkpoint reuse 和 skip；
- 移除 Depth 对 Detector Workflow 的反向依赖；
- Mix 组合训练 Module，不复制 rollout 和 preference collection；
- CCM 保持独立 Module，通过 Policy Interface 接入。

验收：各 Stage 可独立 smoke，组合 mode 只负责编排。

### Phase 5：Checkpoint、Deploy 与脚本

工作：

- 新 checkpoint schema；
- 集中 LegacyCheckpointAdapter；
- deploy 消费稳定 PolicyArtifact 和 ActionCatalog；
- run_experiments 改为 RunSpec 编排；
- collect_results 改为稳定 schema 聚合；
- 同步 `Spec/map.md` 和 `Spec/Train/commands.md`。

### Phase 6：集成验证

只运行低成本验证：

1. 全部单元测试；
2. 六种 mode dry-run；
3. 每个独立 Stage 的1 batch/1 step smoke；
4. 基于现有精度 CSV 和已有延迟资产生成三路由 ActionCatalog；
5. 一个固定 Pair 的小样本 COCO eval；
6. artifact schema 和 resume 测试。

不在本阶段执行：

- 全量1200点精度标定；
- 全量1200点延迟标定；
- 长 epoch 正式训练；
- CCM 与动态联合 Pair 的效果结论。

## 9. 测试矩阵

| 层级 | 必测内容 |
|---|---|
| Config | 默认来源、CLI override、三路由、非法权重、路径解析 |
| Calibration | 默认基础 CSV、legacy Adapter、键对齐、schema、hash |
| Action | 稀疏 Pair、Pareto 容差、route recommendation、无笛卡尔泄漏 |
| Policy | rollout、GAE、PPO、DPO、reward、checkpoint round-trip |
| Runtime | fixed/policy ActionDecision、query mask、depth执行、batch语义 |
| Evaluation | COCO指标、detector latency协议、gate、固定/动态模式 |
| Workflow | 六种mode、StageResult、reuse/resume、错误传播 |
| Artifact | 非覆盖、provenance、schema、失败记录、结果聚合 |
| Deploy | legacy checkpoint、ActionCatalog、静态/动态推理 |

## 10. 迁移规则

1. 每个 Phase 保持可运行，不等待全部目录迁移完成；
2. 旧 import path 使用薄 Adapter 转发一个迁移周期；
3. 旧 checkpoint 只读兼容，新 checkpoint 只写新 schema；
4. 历史 JSON/CSV 不修改、不覆盖；
5. 新 Module 有两个真实调用者后再引入 seam，避免假抽象；
6. 删除浅 Module 前执行 deletion test，确认复杂度已集中而非扩散；
7. 每次移动同时更新测试和 `Spec/map.md`；
8. smoke test 只证明管线可运行，不作为性能提升结论。

## 11. 完成标准

- `RLUpdate` 的入口、配置、编排、训练、运行时、评估、标定和产物职责清晰；
- 依赖方向符合本文约束，没有 Workflow 私有实现交叉调用；
- 六种训练 mode 通过统一 TrainEntry 和 Stage Interface 执行；
- accuracy、balanced、latency 三种路由使用同一 ObjectiveRoute Interface；
- 当前基础精度 CSV 默认用于后续实验，训练不会隐式重跑精度标定；
- 延迟标定 schema 不包含 controller/overhead，且本轮未执行全量延迟标定；
- ActionCatalog 是合法稀疏 Pair 的唯一来源，不产生未筛选笛卡尔组合；
- Pareto 和固定 Pair 验证采用明确容差，不要求逐值完全一致；
- COCO eval、detector latency、gate 和报告不再散落在多个 Workflow；
- checkpoint、日志、CSV 和 manifest 由 ArtifactStore 统一管理；
- 正式测试全部位于根目录 `tests/`，覆盖 Module Interface 和持续管线；
- `run_experiments.py` 与 `collect_results.py` 只依赖稳定运行和产物契约。
