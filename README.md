# VibeRDP

VibeRDP 是面向 RF-DETR 的动态推理研究框架，当前实现包含 POMT 风格的 `(D,Q)` 动作空间筛选、统一 eval 延迟标定、AP–延迟 Pareto 分析、稀疏 ActionCatalog 生成，以及 RLUpdate 的 depth/query 训练接口。

## 当前状态

已完成：

- COCO 全量精度标定入口；
- 统一 `eval_latency_ms` 延迟口径，正式值为 eval benchmark P50；
- 跳变检测、AP 约束、Pareto 和稀疏动作筛选；
- `selected_pairs.csv`、`pareto_front.csv`、`action_space.json` 等实验产物；
- 固定 `(D,Q)` Pair 的 eval 延迟复测入口；
- RLUpdate 训练、checkpoint、评估和测试基础设施。

待完成：

- Medium/Large 新 eval 延迟标定及目标设备 GPU 复测；
- backbone 输出后的复杂度分类器与逐图 Depth 决策闭环；
- YOLO-Master 风格混合专家路由；
- ActionCatalog 对全部训练、推理和部署路径的完整接入；
- 动态部署与 ONNX/TensorRT 闭环。

## 核心入口

```bash
# 精度标定
conda run -n rfrdp python -m RLUpdate.src.calibrate_quality --help

# eval P50 延迟标定
conda run -n rfrdp python -m RLUpdate.src.refer_cali --help

# 精度/延迟动作筛选
conda run -n rfrdp python -m RLUpdate.src.prune_action_space --help

# 测试
conda run -n rfrdp python -m pytest -q

# 开发机 smoke test；需要本机已有 COCO/Roboflow 数据集
conda run -n rfrdp python -m RLUpdate.src.smoke \
  --dataset-dir /home/ardeon/datasets/coco2017 \
  --output-json /tmp/pmdetr_smoke.json
```

开发机完成环境创建后，必须先通过 smoke test 和单元测试，再开始训练或修改模型结构。

数据集和权重不随仓库提交。默认数据集为 COCO val2017，模型权重由命令行参数显式提供。

## 当前正式约束

- 精度使用 COCO bbox AP，基准动作由同一模型网格自动推导；
- 正式延迟只有 `eval_latency_ms`，不使用 `raw_latency`、`real_latency` 或 controller overhead；
- `ActionCatalog` 是合法 `(D,Q)` Pair 的唯一来源，禁止重新展开未筛选笛卡尔积；
- 历史 Spec 只用于参考，不覆盖当前 `update.md` 和 `Spec/Plan/current.md`；
- 实验输出、模型权重、数据和 `Spec/History` 不进入 Git。
