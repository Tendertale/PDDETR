# PMDETR：面向设备标定的 `(D,Q)` 解码器 Pair 路由

PMDETR 研究 RF-DETR 在不同设备、运行时和精度条件下，解码器深度 `D` 与查询数
`Q` 组合的性能跳变。系统不再把深度和查询数作为两个独立动作，而是先把每个
`(D,Q)` 标定为一个不可分割的 **Pair**，再针对图像复杂度选择四个抽象 tier 之一。

## 我应该从哪里开始？

1. 先阅读 [文件功能索引](Spec/文件功能索引.md)，了解每个当前活跃文件的职责与阅读顺序。
2. 阅读 [设计说明](Spec/Plan/device-catalog-tier-routing-design.md)，了解论文方法、工件和边界。
3. 阅读 [命令参考](Spec/Train/commands.md)，区分服务器任务与本机 smoke。
4. 若要改训练逻辑，先阅读 [RLUpdate 中文说明](RLUpdate/README.md)，再进入对应模块。

## 核心流程

```mermaid
flowchart LR
  Q["服务器 QualityTable\n每个 (D,Q) 的 COCO AP"] --> C["设备 ActionCatalog"]
  L["目标设备 LatencyTable\n每个 (D,Q) 的 P50/P95"] --> C
  I["单张图像\nbatch size = 1"] --> E["冻结 RF-DETR Encoder"]
  E --> M["既有 CCM\n复杂度 embedding"]
  M --> R["TierRouter\n4 个 tier logits"]
  R --> X["Catalog 解析"]
  C --> X
  X --> P["一个固定 (D,Q) Pair"]
  P --> D["一次 Decoder 前向"]
```

## 不可破坏的约束

- 一张图像只选择一个 tier、一个 `(D,Q)` Pair，并只执行一次 decoder。
- 所有正式 Pair 执行都是 `batch_size=1`；禁止按深度、查询数或 Pair 重新分组。
- TierPPO 的检测器始终冻结，训练精度固定为 FP32。
- Actor 只接收图像特征和 CCM embedding；不能接收设备标识、延迟、Pair ID 或路由模式。
- Critic 只在训练期可见 Catalog 上下文；评估和部署不能构造 Critic、PPO、奖励或优化器。
- 新设备只需生成 LatencyTable 并构建新的 ActionCatalog，Router 不需要重新训练。
- 量化与部署均为可选的后续阶段：训练和学术评估固定使用 FP32，不依赖 PTQ、QAT、ONNX、TensorRT 或 DeploymentManifest。量化字段目前只保留为未来部署工件的身份声明。

## 目录导航

| 目录/文件 | 作用 |
|---|---|
| `RLUpdate/catalog/` | 质量表、延迟表和设备 ActionCatalog 的严格数据模型、构建与序列化。 |
| `RLUpdate/policy/` | CCM 接入、四 tier Actor、训练期 Critic、PPO 奖励和 Catalog 上下文。 |
| `RLUpdate/runtime/` | 将 tier 解析为一个 Pair，并把 Pair 安全地交给检测器执行。 |
| `RLUpdate/train/` | FP32 TierPPO、CCM 预训练、配置、工件保存和训练入口。 |
| `RLUpdate/evaluation/` | 无标签泄漏的确定性 COCO 评估和独立端到端延迟测量。 |
| `RLUpdate/deployment/` | **可选**部署阶段的 Manifest 校验与单图推理 Session；训练与 COCO 评估不会导入它。 |
| `src/rfdetr/models/decoder_execution.py` | 检测器原生的固定 `(D,Q)` 执行值对象。 |
| `src/rfdetr/models/lwdetr.py` | RF-DETR 前向中的 Pair 控制器接缝；不要在这里放 PPO 或设备逻辑。 |
| `tests/` | Catalog、策略、运行时、训练、评估和部署的本机 fake-model 测试。 |

## 常用命令

完整标定、COCO 实验和真实设备测试应在服务器运行；本机只做开发与 smoke。

```powershell
# 安装/同步本机开发环境
uv sync --group dev

# 正式训练与 Pair 测试必须确认 CUDA 可用
uv run python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"

# 本机定向测试
uv run pytest tests/catalog tests/calibration tests/policy tests/runtime tests/train tests/evaluation tests/test_calibrate_quality.py tests/test_import_boundaries.py -q

# 查看正式入口参数，不加载数据或权重
uv run python -m RLUpdate.train --help
uv run python -m RLUpdate.evaluation.cli --help
```

若准备打包到设备，再单独验证可选部署层：

```powershell
uv run pytest tests/deployment -q
uv run python -m RLUpdate.deployment.cli --help
```

服务器上的 QualityTable、LatencyTable、ActionCatalog、训练和评估命令见
[Spec/Train/commands.md](Spec/Train/commands.md)。

## 训练精度说明

当前正式 `tier_ppo` 路径固定使用 **FP32**：检测器冻结为 FP32，CCM、Router 与
Critic 也为 FP32。不要把 RF-DETR 其他通用训练选项的混合精度行为，误认为是
PMDETR TierPPO 的训练口径。
