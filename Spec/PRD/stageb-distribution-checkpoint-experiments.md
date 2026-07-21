# PRD: Stage B 分布保留 + Checkpoint 策略 + 自动化实验

## Problem Statement

当前 JointPPO (A→B) 管线存在三个关键问题：

1. **Task 0 — Stage B 的 GreedyDepthPolicy 导致动作坍缩**：Stage B detector adapt 阶段使用 `GreedyDepthPolicy` 强制 `deterministic=True`（argmax），当 Stage A 的 policy 已对大多数图像收敛到同一峰值时，整个 batch 内所有图像被分配相同 decoder 层数。Detector 只在单一深度上微调，丢失了 Stage A 学到的分布多样性，导致 Stage C 起点退化。

2. **Task 2 — Best checkpoint 保存策略不完整**：当前 `depth_best.pth` 仅按 mAP@50 最高保存，但推理部署需要同时考虑延迟。缺少按最低延迟独立保存 checkpoint 的机制，导致部署时无法在精度和延迟之间选择最优权衡点。

3. **Task 3 — 缺乏自动化实验能力**：调整 CCM 权重组合、PPO 超参数、学习率需要手动一次次跑训练，然后手动调 eval.py 和 summarize 脚本。没有批量参数扫描 + 自动评估 + CSV 记录的自动化流水线。

## Solution

### Task 0: 移除 GreedyDepthPolicy，Stage B 保留 Stage A 的完整分布

- 注释掉 `GreedyDepthPolicy` 类，Stage B 直接使用 `IndependentRLController`
- 新增 `build_stageb_depth_controller` 函数替代 `build_greedy_depth_controller`
- Stage B 训练时 model 处于 `training=True`，`IndependentRLController.get_action` 自然接收 `deterministic=False`，执行 Categorical 采样而非 argmax
- Controller 参数冻结 (`requires_grad=False`)，不产生梯度

### Task 2: 双条件 Best Checkpoint 保存

- 维持 mAP@50 最高的 `depth_best.pth` / `mix_best.pth` 保存逻辑
- 新增 latency 最低的 checkpoint 独立保存为 `depth_best_latency.pth` / `mix_best_latency.pth`
- Stage B detector adapt 的 `final_best.pth` 同样增加 latency 最小版本的保存

### Task 3: 自动化实验脚本

- 创建参数矩阵扫描脚本，支持 CCM 权重组合、PPO 超参数、学习率的笛卡尔积实验
- 每个实验自动调用 `python -m RLUpdate.train --mode` 进行训练
- 训练完成后自动调用 `python -m RLUpdate.src.eval` 评估精度和延迟
- 调用 `collect_results.py` 汇总所有实验结果为 CSV

## User Stories

### Task 0 — Stage B 分布保留

1. As a researcher, I want Stage B detector adapt to use stochastic depth sampling from Stage A's learned distribution, so that the detector is fine-tuned on diverse depth choices rather than a single argmax mode.
2. As a researcher, I want to preserve the per-image complexity-conditioned layer selection diversity that Stage A learned, so that Stage C retraining starts from a detector that handles all depth configurations well.
3. As a developer, I want the old `GreedyDepthPolicy` code preserved as comments with explanation of why it was removed, so that future readers understand the design decision.
4. As a developer, I want `build_stageb_depth_controller` to accept a `fixed_query_budget` parameter, so that Stage B can override the default 300 queries with a CLI-specified value.
5. As a developer, I want `IndependentRLController` to support a `fixed_query_budget` parameter that bypasses CCM bucket-based query mapping, so that Stage B can uniformly assign the same query budget to all images regardless of complexity.

### Task 2 — Best Checkpoint 策略

6. As a researcher, I want `depth_best.pth` saved based on the highest COCO mAP@50 across epochs, so that I can deploy the most accurate policy.
7. As a researcher, I want an additional `depth_best_latency.pth` saved based on the lowest measured latency during eval, so that I can deploy the fastest policy when latency is the primary constraint.
8. As a researcher, I want both best-mAP and best-latency checkpoints preserved independently without overwriting each other, so that I can compare the accuracy-latency tradeoff after training completes.
9. As a researcher, I want the latency measurement used for checkpoint selection to come from the same COCO eval pass (via `eval.py` speed benchmark), so that the latency metric is consistent with deployment conditions.

### Task 3 — 自动化实验脚本

10. As a researcher, I want to define a parameter grid of CCM weight combinations, PPO learning rates, and entropy coefficients in a single config, so that I can run dozens of experiments without manual intervention.
11. As a researcher, I want each experiment to automatically run Stage A training (JointPPO) and produce its output in a timestamped directory, so that results are organized and reproducible.
12. As a researcher, I want each experiment to automatically invoke `eval.py` with the trained checkpoint to measure both COCO mAP and GPU latency, so that accuracy and speed are evaluated consistently.
13. As a researcher, I want all experiment results automatically aggregated into a CSV via `collect_results.py`, so that I can sort and filter by any metric to find the best hyperparameter combination.
14. As a researcher, I want failed experiments to be recorded in the CSV with a failure status rather than crashing the entire batch, so that one bad config does not waste all prior results.

### Task 1 — Spec 文档同步

15. As a developer, I want the Spec/ directory docs to accurately reflect the current code state, so that future AI agents and developers have correct context about training modes, CCM implementation, algorithm details, and mAP evaluation logic.

### Task 2 — 项目级环境约束

16. As a developer, I want the conda environment `rfrdp` to be the documented default for all Python operations, so that environment setup is unambiguous.
17. As a developer, I want TORCH test skipping to be a project-level pytest configuration rather than per-test decorators, so that GPU tests are consistently skipped without GPU and CI pipelines are not broken by missing hardware.

## Implementation Decisions

### Task 0: GreedyDepthPolicy 移除

- **GreedyDepthPolicy 类**：注释掉，保留源码并添加注释说明移除原因（"forces deterministic=True, collapsing batch to single depth; replaced by stochastic sampling via IndependentRLController"）
- **新函数 `build_stageb_depth_controller`**：替代 `build_greedy_depth_controller`，直接从 Stage A checkpoint 构建 `IndependentRLController`，无 wrapper
- **`IndependentRLController.fixed_query_budget`**：新增 `int | None` 参数，默认 `None`。在 `get_action` 中优先级最高：如果设置，直接为所有图像分配该 query 值，跳过 CCM bucket 映射
- **CLI 参数 `--fixed-query-budget`**：加在 `AdaptConfig`，通过 `build_stageb_depth_controller` 传入 controller
- **`run_detector_adapt` 的 `controller_builder` 默认参数**：从 `build_greedy_depth_controller` 更新为 `build_stageb_depth_controller`
- **cascading update**：`run_depth_cycle` 和 `run_mix_train` 中对 `detector_runner` 的调用处需同步更新默认参数
- **`__init__.py` 导出**：移除 `GreedyDepthPolicy` 导出，新增 `build_stageb_depth_controller`
- **测试更新**：`test_depth_cycle.py` 中移除 `GreedyDepthPolicy` 引用
- **文档更新**：`README.md` 和 `Spec/Algorithm/network.md` 中更新 Stage B 描述

### Task 2: 双条件 Checkpoint 保存

- **mAP@50 最高**：保持现有逻辑不变（`run_depth_ppo` 外层循环，`run_mix_train` Stage C 循环）
- **Latency 最低**：新增独立的 `best_latency_ms` 追踪变量和 `save_best_latency_checkpoint` 辅助函数
- **Latency 数据来源**：mAP eval 过程中 `eval.py` 的 `_benchmark_speed` 已返回 `latency_ms_mean`；在 `run_epoch_mAP_eval` 中扩展返回值包含该字段
- **文件命名**：`depth_best.pth`（mAP 最高）+ `depth_best_latency.pth`（延迟最低），互不覆盖
- **Stage B checkpoint**：`final_best.pth` 增加 latency 感知版本，如 `final_best_latency.pth`

### Task 3: 自动化实验脚本

- **脚本位置**：`scripts/run_experiment_sweep.py`
- **参数网格定义**：JSON 或 Python dict，支持：
  - `ccm_complexity_loss_coef`: [0.01, 0.05, 0.1, 0.5]
  - `depth_learning_rate`: [1e-4, 3e-4, 1e-3]
  - `entropy_coef`: [0.005, 0.01, 0.02]
  - `speed_coef`: [0.5, 1.0, 2.0]
  - `complexity_coef`: [0.25, 0.5, 0.75]
- **执行流程**（每个参数组合）：
  1. 生成唯一 experiment ID（参数值拼接）
  2. `python -m RLUpdate.train --mode JointPPO ...` 训练
  3. `python -m RLUpdate.src.eval --joint-checkpoint ... --output-json ...` 评估
  4. 成功/失败状态记录
- **CSV 汇总**：实验结束后调用 `collect_results.py` 扫描所有输出目录生成汇总 CSV
- **容错**：单个实验失败不中断整体 sweep，记录错误信息后继续下一个

### Task 1: Spec 文档同步

- 更新 `Spec/Plan/current.md`：反映 Task 0 的 GreedyDepthPolicy 移除、CCM 开销分析
- 更新 `Spec/Algorithm/network.md`：移除 GreedyDepthPolicy 引用，更新 Stage B RL controller 描述
- 更新 `Spec/Train/commands.md`：新增 `--fixed-query-budget` 参数、JointPPO 模式命令、自动化实验脚本用法
- 更新 `Spec/map.md`：确保新文件和函数在速查表中

### Task 2: 项目级环境约束

- **Conda 环境**：在 `Spec/Train/commands.md` 头部明确标注 `conda activate rfrdp` 为默认环境；创建项目根目录 `.claude/settings.json` 配置 conda 环境名
- **TORCH 测试跳过**：在项目根目录创建 `pyproject.toml`（或 `pytest.ini`），添加：
  ```ini
  [tool.pytest.ini_options]
  markers = [
      "gpu: tests that require CUDA GPU",
  ]
  ```
  在 `tests/conftest.py` 添加 session-scoped autouse fixture：
  ```python
  @pytest.fixture(autouse=True)
  def skip_if_no_torch():
      pytest.importorskip("torch")
  ```
  使 TORCH 不可用时整个测试套件自动跳过，无需每个测试手动加 `skipif`

## Testing Decisions

- **测试外部行为，不测试实现细节**：验证 Stage B 训练后 action 分布熵 > 0（非坍缩），不验证内部采样逻辑
- **Task 0 测试**：`tests/RLUpdate/test_depth_cycle.py` 更新，验证 `build_stageb_depth_controller` 返回的 controller 在 training 模式下产生非确定性动作
- **Task 2 测试**：验证 `depth_best.pth` 和 `depth_best_latency.pth` 在训练完成后均存在且互不相同
- **Task 3 测试**：冒烟测试验证 parameter grid 解析和实验 ID 生成正确；用 `--dry-run` 模式验证命令拼接正确
- **Prior art**：参考 `tests/RLUpdate/test_depth_cycle.py` 的 mock controller 模式，`tests/conftest.py` 的 session-scoped fixture 模式

## Out of Scope

- Stage C 训练恢复或优化（当前仍搁置）
- Query DPO 独立训练实现
- CCM v2 embedding 维度调整（保持 8 维）
- ONNX 导出或量化部署
- 多 GPU 分布式训练支持
- `query_ppo` 模式实现

## Further Notes

- Task 0 是本次 PRD 的最高优先级项，因为它直接阻塞 JointPPO 训练管线的有效性
- Task 0 中 `fixed_query_budget` 默认 300 保持完全向后兼容
- Task 2 的 latency checkpoint 依赖 eval.py 的 `--speed-measure-iters` 足够大（≥120）以保证测量稳定
- Task 3 的实验脚本设计为可中断可续跑：已完成实验的目录存在则跳过
- Task 1 应在所有代码改动完成后执行，确保文档与代码一致
- Task 2（环境约束）中 TORCH 跳过逻辑需验证不影响 `tests/models/test_export.py` 中现有的 `@pytest.mark.skipif(not torch.cuda.is_available())` 装饰器
