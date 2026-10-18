# RLUpdate：PMDETR 的中文实现导航

`RLUpdate` 是 PMDETR 的正式研究实现层。它只处理“标定后的固定 `(D,Q)` Pair
如何被训练、评估和部署使用”，不承担上游 RF-DETR 的通用模型训练。

## 先理解依赖方向

```text
catalog ──> policy ──> runtime ──> RF-DETR decoder seam
   │            │
   │            └── train/tier（训练期 Critic 与 PPO）
   ├── evaluation（确定性、无 target 路由）
   └── deployment（可选：Manifest + 单图 Session）
```

依赖必须向下：Catalog 不了解模型，Policy 不了解设备 Pair 细节，检测器不了解
PPO、奖励或设备。这样可防止训练期信息渗入评估/部署。

## 模块职责

| 模块 | 主入口 | 负责什么 | 不负责什么 |
|---|---|---|---|
| `catalog` | `build_action_catalog()` | 合并服务器质量与设备延迟，生成四 tier Pair 表 | 训练 Router 或执行模型 |
| `policy` | `TierRouter`、`TierPPOAgent` | 图像复杂度到 tier 的映射；训练期价值估计 | 直接选择设备 Pair |
| `runtime` | `TierPairController` | tier → Catalog Pair → `DecoderExecution` | 重新分 batch 或记录训练状态 |
| `train/tier` | `run_tier_ppo()` | 冻结检测器的 FP32 PPO 训练与工件保存 | COCO 最终评估结论 |
| `evaluation` | `TierEvaluator` | 确定性路由下的 COCO 指标和端到端延迟 | 更新 Router 参数 |
| `deployment`（可选） | `TierInferenceSession` | 在打包到设备时校验工件并对一张预处理图像推理 | 训练、COCO 评估、图像 I/O、量化转换、PPO |

## 三类工件

| 工件 | 生成时机 | 必须包含 | 使用位置 |
|---|---|---|---|
| `QualityTable` | 服务器一次 | 检测器身份、验证协议、每个 Pair 的 AP/AP50/AP75 | Catalog 构建 |
| `LatencyTable` | 每个目标设备 | 设备/运行时、batch=1、每个 Pair 的 P50/P95/FPS | Catalog 构建 |
| `ActionCatalog` | 每台设备 | 上述两者的哈希、三条 route、四 tier Pair 映射 | 训练、评估、部署 |
| `RouterArtifact` | TierPPO 训练 | Router/CCM 权重、Catalog 哈希、检测器身份 | 评估、部署 |
| `DeploymentManifest`（可选） | 部署打包 | 权重、Catalog、route、精度、分辨率的身份 | 仅部署 Session；训练与评估不需要它 |

## 训练、评估、部署的严格边界

- **训练**：PPO 采样 tier；使用目标标注计算检测器 criterion loss；奖励使用 Catalog
  延迟，绝不以本机墙钟时间作为奖励。训练期 Critic 可读取 Catalog 上下文。
- **评估**：使用 argmax tier，并在低置信度时只向更保守 tier 提升一档；Router 不读取
  target，评估单独测量端到端延迟。
- **部署（可选）**：与评估使用同一确定性 Router，但只接收已预处理的单张图像；仅在
  部署打包时，Manifest 才会验证检测器、Router、Catalog、精度与量化身份。

## 推荐阅读顺序

1. `catalog/models.py` → `catalog/builder.py`
2. `runtime/controller.py` → `runtime/pair_executor.py`
3. `policy/router.py` → `policy/tier_agent.py`
4. `train/config.py` → `train/tier/workflow.py`
5. `evaluation/cli.py`；准备上线时再阅读可选的 `deployment/session.py`
6. 对应 `tests/` 文件验证每条边界

详细到文件级别的中文索引见 [剪枝方法参考](../Spec/Archive/剪枝方法参考.md)（已归档）。
