# RLUpdate 当前实现说明

本文档用于说明 `/home/ardeon/ComputerVision/OnTraining/RDP1/RLUpdate` 当前这轮重构后的结构、训练链路、功能出入口，以及当前已经完成和未完成的状态，方便作为 Git 更新说明和后续维护入口。

## 1. 当前目录结构

`RLUpdate` 顶层现在只保留最小功能结构：

- `RLUpdate/train/`
  训练入口、配置解析、模式分发、depth/query/det 三类训练流程。
- `RLUpdate/src/`
  PPO、rollout、reward、complexity、controller、checkpoint 适配等核心实现。
- `RLUpdate/tests/`
  结构占位说明；实际可执行测试仍在仓库根 `tests/RLUpdate/`。

当前不再把 PPO、rollout、reward、complexity 这类核心逻辑散放在 `RLUpdate` 根目录，根目录只保留 [__init__.py](/home/ardeon/ComputerVision/OnTraining/RDP1/RLUpdate/__init__.py) 和这三个功能目录。

## 2. 训练主入口

统一训练入口是：

```bash
python -m RLUpdate.train
```

主调度链如下：

1. [train/__main__.py](/home/ardeon/ComputerVision/OnTraining/RDP1/RLUpdate/train/__main__.py)
   Python 模块入口。
2. [train/cli.py](/home/ardeon/ComputerVision/OnTraining/RDP1/RLUpdate/train/cli.py)
   负责解析 CLI、读取默认 JSON、合并覆盖项、写启动摘要。
3. [train/config.py](/home/ardeon/ComputerVision/OnTraining/RDP1/RLUpdate/train/config.py)
   负责统一的 `TrainConfig`、默认路径、输出目录、日志与 checkpoint 落盘。
4. [train/dispatch.py](/home/ardeon/ComputerVision/OnTraining/RDP1/RLUpdate/train/dispatch.py)
   按 `mode` 分发到具体 runner。

当前支持的 mode：

- `depth_ppo`
- `depth_cycle`
- `query_ppo`

其中 `query_ppo` 目前只保留接口，真实训练逻辑尚未实现，见 [train/query/workflow.py](/home/ardeon/ComputerVision/OnTraining/RDP1/RLUpdate/train/query/workflow.py)。

## 3. 从输入到输出的整体链路

### 3.1 配置输入

训练配置有两层来源：

- 默认 JSON：`train/defaults/coco_*.json`
- CLI 覆盖参数：如 `--mode`、`--epochs`、`--dataset-dir`、`--base-detector-pth`

配置在 [train/config.py](/home/ardeon/ComputerVision/OnTraining/RDP1/RLUpdate/train/config.py) 中汇总为：

- `model`
- `dataset`
- `runtime`
- `depth`
- `query`
- `adapt`

入口阶段会先写出：

- `resolved_config.json`
- `run_summary.json`

## 3.2 `depth_ppo` 链路

`depth_ppo` 是当前已经可运行的主训练链。

### Step 1: 构建 detector 和 PPO agent

[train/depth/workflow.py](/home/ardeon/ComputerVision/OnTraining/RDP1/RLUpdate/train/depth/workflow.py) 中：

- `build_depth_agent()`
  构建 `IndependentDepthPPOAgent`
- `collect_depth_rollout()`
  构建 RF-DETR wrapper、COCO dataset、controller

核心依赖：

- [src/action_spaces.py](/home/ardeon/ComputerVision/OnTraining/RDP1/RLUpdate/src/action_spaces.py)
  depth/query 动作空间
- [src/agents.py](/home/ardeon/ComputerVision/OnTraining/RDP1/RLUpdate/src/agents.py)
  depth/query PPO agent 与统一 controller
- [src/modeling.py](/home/ardeon/ComputerVision/OnTraining/RDP1/RLUpdate/src/modeling.py)
  detector wrapper 构建

### Step 2: detector 前向时接入 RL controller

RL controller 的 detector 侧接线点不在 `RLUpdate/train`，而在 RF-DETR 模型前向：

- [src/rfdetr/models/lwdetr.py](/home/ardeon/ComputerVision/OnTraining/RDP1/src/rfdetr/models/lwdetr.py)
- [src/rfdetr/models/transformer.py](/home/ardeon/ComputerVision/OnTraining/RDP1/src/rfdetr/models/transformer.py)

当前 forward 逻辑是：

1. backbone 先产生多尺度 feature map
2. `flatten_multi_level_features()` 把多尺度特征整理为 `memory + spatial_shapes`
3. RL controller 收到两类输入：
   - `top_feature`
     depth policy 的主状态输入
   - `complexity_input + complexity_spatial_shapes`
     complexity module 的输入

### Step 3: complexity module 先做复杂度分类

复杂度模块在 [src/complexity.py](/home/ardeon/ComputerVision/OnTraining/RDP1/RLUpdate/src/complexity.py)。

当前实现要点：

- 输入支持：
  - `[B, C, H, W]`
  - `[B, HW, C] + spatial_shapes`
- 真实训练路径使用的是 `memory + spatial_shapes`
- 只恢复第一层最高分辨率 token 对应的 `(H, W)` 特征图
- 通过 dilated conv stack + global average pooling + linear classifier 产生 4 类复杂度 logits

当前 COCO 分桶阈值已经改回：

- `0~2 -> class 0`
- `3~5 -> class 1`
- `6~10 -> class 2`
- `11+ -> class 3`

复杂度模块当前输出：

- `logits`
- `score`
- `bucket`
- `embedding`
- `feature_map`

其中要特别说明：

- 当前 `bucket = argmax(logits)`
- 当前 `embedding = softmax(logits)`
- 也就是说，当前 depth policy 条件输入使用的是 `4` 维复杂度概率向量
- 当前还没有把 pooled 的 `256` 维 complexity representation 作为 policy condition 接进去

这属于当前状态的一部分，不应误写成“已经完成 256 维 embedding 接入”

### Step 4: depth policy 选择 decoder 层数

[src/agents.py](/home/ardeon/ComputerVision/OnTraining/RDP1/RLUpdate/src/agents.py) 中：

- `IndependentDepthPPOAgent`
  负责根据 detector 状态和 complexity condition 选 `num_layers`
- `_StateEncoder`
  对 detector feature 与 complexity feature 做融合

当前决策输入是：

- detector 的 `top_feature`
- complexity module 产生的 `4` 维 softmax 概率向量

当前输出动作是：

- `num_layers`
- `raw_depth_action`
- `complexity_score`
- `complexity_bucket`

### Step 5: query budget 由 complexity bucket 直接映射

当前 `query PPO` 还没有实现，因此 query 侧暂时不是独立 PPO 决策，而是保留 CCM 风格的“复杂度分桶 -> query budget”调度逻辑。

逻辑位置：

- [src/agents.py](/home/ardeon/ComputerVision/OnTraining/RDP1/RLUpdate/src/agents.py)
- [train/depth/workflow.py](/home/ardeon/ComputerVision/OnTraining/RDP1/RLUpdate/train/depth/workflow.py)

当前行为：

1. complexity module 输出 `logits`
2. `argmax(logits)` 得到 `complexity_bucket`
3. `complexity_bucket` 直接映射到 `query budget`
4. 写回 action：
   - `num_queries`
   - `requested_num_queries`
   - `raw_query_action`

因此，当前 query 所需输入已经和 complexity module 对齐，但仍然只是“基于复杂度分类结果的调度”，不是独立的 `query_ppo` 训练。

### Step 6: rollout 缓存与 PPO 更新

rollout 相关逻辑在 [src/rollout.py](/home/ardeon/ComputerVision/OnTraining/RDP1/RLUpdate/src/rollout.py)。

当前每条 transition 会缓存：

- detector state
- depth action / old log prob / value / reward
- `complexity_input`
- `complexity_spatial_shapes`
- `complexity_score`
- `complexity_target`

随后在 [train/depth/workflow.py](/home/ardeon/ComputerVision/OnTraining/RDP1/RLUpdate/train/depth/workflow.py) 中：

- `compute_gae()`
- `ppo_clipped_actor_critic_loss()`
- `F.cross_entropy(complexity_output.logits, complexity_target)`

一起完成 PPO 更新与 complexity supervision。

当前 depth reward 由三部分构成：

- accuracy proxy reward
- speed reward
- complexity alignment reward

同时还带有：

- action collapse penalty
- complexity CE loss

### Step 7: 输出产物

`depth_ppo` 当前会写出：

- `resolved_config.json`
- `run_summary.json`
- `train_log.jsonl`
- `eval_summary.json`
- `final_report.json`
- `depth_latest.pth`
- `depth_best.pth`

这些统一由 [train/config.py](/home/ardeon/ComputerVision/OnTraining/RDP1/RLUpdate/train/config.py) 负责写出。

## 3.3 `depth_cycle` 链路

`depth_cycle` 是当前第二条已可运行链路，位于 [train/depth/workflow.py](/home/ardeon/ComputerVision/OnTraining/VibeRDP/RLUpdate/train/depth/workflow.py)。

它分三阶段：

1. `stage_a_depth_ppo`
   根据复杂度分类模块对 Backbone 特征做复杂度分层，并在 depth PPO 奖励引导下学习不同复杂度图像对应的 decoder 层数。
2. `stage_b_detector_adapt`
   固定使用 Stage A 的 depth 决策结果，对 decoder 和 detection head 做对应的适配训练，产出新的 detector 权重。
3. `stage_c_depth_ppo_retrain`
   以 Stage B 产出的 detector 权重为基础，并从 Stage A 的 depth agent checkpoint 热启动，在同一套 depth PPO 奖励逻辑下继续微调。

其中 detector adapt 逻辑在 [train/det/adapter.py](/home/ardeon/ComputerVision/OnTraining/VibeRDP/RLUpdate/train/det/adapter.py)。

当前 detector adapt 的关键点：

- 用 depth checkpoint 恢复 controller
- 用 `build_stageb_depth_controller` 构建 controller，Stage B 训练时通过 stochastic 采样保留 Stage A 学到的分布形态（不再使用 `GreedyDepthPolicy` 强制 argmax）
- 冻结大多数 detector 参数
- 只训练 decoder/head 相关层
- 最终把 detector 最佳权重统一复制为 `final_best.pth`

当前实现里，`Stage C` 不再是从零重新构建 agent，而是显式从 `Stage A` 的 depth checkpoint 热启动，再放到 `Stage B` 产出的 detector 环境上继续做 depth PPO 微调。

`depth_cycle` 最终会写出：

- `cycle_report.json`
- `final_report.json`
- 三个 stage 各自目录下的 checkpoint 和日志

## 4. 功能出入口总表

| 功能 | 入口 | 输出 / 落点 |
| --- | --- | --- |
| 训练 CLI | `python -m RLUpdate.train` | `resolved_config.json`, `run_summary.json` |
| mode 分发 | `train/dispatch.py::run_mode` | `depth_ppo` / `depth_cycle` / `query_ppo` |
| depth PPO 训练 | `train/depth/workflow.py::run_depth_ppo` | `depth_latest.pth`, `depth_best.pth`, `final_report.json` |
| depth cycle 训练 | `train/depth/workflow.py::run_depth_cycle` | `cycle_report.json`, 各 stage 输出目录 |
| detector adapt | `train/det/adapter.py::run_detector_adapt` | `final_best.pth`, detector adapt `final_report.json` |
| query PPO 占位入口 | `train/query/workflow.py::run_query_ppo` | 当前抛出 `NotImplementedError` |
| complexity 分类 | `src/complexity.py::CountingComplexityModule` | `logits`, `bucket`, `score`, `embedding` |
| depth 动作决策 | `src/agents.py::IndependentDepthPPOAgent` | `num_layers`, `raw_depth_action` |
| query budget 调度 | `src/agents.py::IndependentRLController` | `num_queries`, `raw_query_action` |
| rollout 缓存 | `src/rollout.py::PPOTransitionBuffer` | PPO minibatch |
| checkpoint 恢复 | `src/checkpoint_adapter.py` | depth controller / complexity module 恢复 |

## 5. 当前已经完成的状态

截至当前，这个 `RLUpdate` 已经完成了下面这些内容：

1. 顶层结构已精简为 `train / src / tests`
2. `python -m RLUpdate.train` 保留为统一训练入口
3. `depth_ppo` 已有真实可运行训练链
4. `depth_cycle` 已有真实可运行三阶段链
5. complexity module 已从 detector 多尺度 `memory + spatial_shapes` 取输入
6. complexity bucket 已按 COCO 场景回到 `2 / 5 / 10` 四档
7. query budget 已确保来自 complexity module 的 `logits -> bucket` 分类结果
8. detector adapt 已能接入 depth controller 做贪心动态深度训练

## 6. 当前尚未完成的状态

下面这些部分目前还没有完成，后续不要误认为已经具备：

1. `query_ppo` 仍然只是 TODO 接口，没有真实 rollout 和 PPO 更新
2. 当前 query 不是独立策略学习，而是 complexity bucket 的直接调度
3. 当前 depth policy 使用的是 `4` 维 complexity softmax 概率向量，不是 `256` 维 pooled complexity embedding
4. 当前 reward 里的精度项仍是 detector proxy，不是完整 mAP 闭环
5. 当前 latency reward 仍是近似 profile，不是真实在线时延测量

## 7. 当前推荐训练命令

当前保留的历史命令形式如下：

```bash
python -m RLUpdate.train \
  --mode depth_cycle \
  --model-size base \
  --dataset-dir /home/ardeon/datasets/coco2017 \
  --base-detector-pth /home/ardeon/datasets/weights/rf-detr-base.pth \
  --output-dir /home/ardeon/ComputerVision/OnTraining/RDP1/outputs/rlupdate_depth_02 \
  --device cuda \
  --num-workers 2 \
  --detector-adapt-epochs 40 \
  --detector-adapt-batch-size 16 \
  --detector-adapt-num-workers 2 \
  --epochs 20
```

如果只想验证入口与配置解析，不真正启动训练，可以加：

```bash
--dry-run
```

## 8. 当前一句话状态

当前 `RLUpdate` 已经是一个“`depth_ppo` / `depth_cycle` 可运行、复杂度模块已接入 depth 与 query 调度、但 `query_ppo` 尚未实现、complexity condition 仍是 4 类 softmax 向量”的最小可维护版本。
