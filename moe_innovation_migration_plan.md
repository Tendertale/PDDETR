# YOLO-Master MoE 创新点迁移执行计划

状态：待执行

基线仓库：[Tencent/YOLO-Master](https://github.com/Tencent/YOLO-Master)

基线代码：`main`，提交 `6990b98`（2026-07-21 工作区快照）

本文将 YOLO-Master 的 MoE、MoA、MoT 创新拆成可独立迁移的垂直切片。默认迁移目标是另一个 Ultralytics/YOLO-like 检测项目；若目标项目不是该体系，应先实现“模块接口适配层”，不要直接复制训练脚本。

## 1. 迁移目标与不可变约束

### 1.1 目标

在保持目标项目原有数据划分、输入分辨率、后处理、指标实现和训练入口不变的前提下，引入以下能力：

1. **ES-MoE**：轻量路由器按输入内容选择 Top-K 专家，形成实例条件的稀疏计算。
2. **混合辅助损失**：负载均衡损失与 router z-loss 参与训练，同时避免 MoE/MoA/MoT 重复计数。
3. **MoA**：按局部、区域、全局感受野分配 attention head。
4. **MoT**：将 token 路由到不同 Transformer 专家，并使用软 Top-K 融合。
5. **诊断、剪枝与导出**：能够解释专家利用率，物理删除低利用率专家，并验证 ONNX/TorchScript 行为。

### 1.2 不可变约束

- 不改变 train/val/test 划分和样本过滤规则。
- 不把推理延迟、FLOPs、吞吐、显存和 wall-clock 时间混为一个指标。
- 每个性能结论必须使用同一数据、评估脚本、设备、精度、batch size、预热次数和同步方式。
- 输出目录使用新的实验目录，禁止覆盖已有结果。
- 迁移初期只允许新增模块、配置和适配代码；不修改基础检测损失的既有指标口径。

## 2. 创新点拆解与代码落点

| 创新切片 | 机制 | 基线实现 | 迁移价值 |
|---|---|---|---|
| ES-MoE 路由 | 空间/全局特征产生 logits，训练加噪声，推理选择 Top-K 专家 | `ultralytics/nn/modules/moe/routers.py:13-210` | 计算量按输入自适应，适合实时检测 |
| 专家混合 | 轻量 1×1、Ghost、倒残差等专家与 shared expert 融合 | `ultralytics/nn/modules/moe/experts.py:12-150`、`modules.py:236-388` | 在不改变主干接口的情况下增加表示多样性 |
| 专家专门化约束 | importance/usage 负载均衡与 z-loss | `ultralytics/nn/modules/moe/loss.py:33-213` | 防止路由塌缩和单专家过载 |
| 辅助损失聚合 | MoE/MoA/MoT 分别收集，再用 EMA 做尺度归一化 | `ultralytics/utils/loss.py:95-120, 406-409` | 可组合多个 mixture 模块，保持梯度可追踪 |
| MoA | Local/Regional/Global attention head 的 token 路由 | `ultralytics/nn/modules/moa/moa.py:251-662` | 以较低代价覆盖不同空间感受野 |
| MoT | LocalConv、Window、Deformable Transformer 专家软 Top-K 融合 | `ultralytics/nn/modules/mot/mot.py:462-840` | 将“专家差异”从 FFN 扩展到完整 Transformer |
| 配置驱动集成 | YAML 模块名、`parse_model`、统一宽深缩放 | `ultralytics/nn/tasks.py:1622-1776` | 迁移后可通过配置切换 baseline/单模块/联合模型 |
| 诊断与剪枝 | 统计利用率，按阈值物理删除专家并重构路由 | `ultralytics/nn/modules/moe/diagnostics.py:35-95`、`pruning.py:11-485` | 将研究模块转成可部署模型 |
| 导出稳定性 | 静态图兼容、专家完整性与数值一致性检查 | `tests/test_onnx_export_fix.py:22-155` | 避免训练可用但部署失败 |

## 3. 迁移接口契约

目标项目中的每个 mixture 模块必须满足以下最小契约，先做契约再接入具体网络：

```python
class MixtureBlock(nn.Module):
    def forward(self, x):  # 返回与替换模块相同的 shape、dtype、device
        ...

    @property
    def aux_loss(self):  # 训练态标量；eval 或无路由时返回同 device 的 0
        ...

    def routing_snapshot(self):  # 可选；返回 usage、importance、top-k 等诊断信息
        ...
```

迁移时必须保留以下行为：

- `forward` 的输入输出 shape 与被替换的 `C2f/A2C2f` 或 attention block 一致。
- aux loss 只在训练态写入注册表；评估态清零，不能读取上一步残留值。
- 采用模块实例作为 key 的 weak registry 或等价生命周期机制，禁止全局 list 泄漏。
- wrapper 与内部 block 只能计数一次；不得通过 `hasattr(module, "aux_loss")` 递归重复累加。
- router 默认允许主任务梯度回传；只有显式 `detach_routing=True` 时才隔离。

## 4. 分阶段执行计划

### 阶段 0：基线冻结与实验登记

**输入**：目标项目 commit、Python/PyTorch/CUDA、数据路径、设备、输出目录。

**动作**：

1. 固定目标项目 commit 和随机种子（至少 3 个 seed 用于正式比较）。
2. 用原始模型跑一次短 smoke 和一次完整验证，保存参数量、AP、延迟测量条件、checkpoint 与日志。
3. 建立实验表：`baseline`、`ES-MoE`、`MoA`、`MoT`、`MoA+MoT`、`ES-MoE+MoA+MoT`。

**验收**：基线训练/验证/导出入口可运行；原始指标可复现到项目允许的误差范围。

**回滚点**：阶段 0 的 commit 与输出目录，后续只在新分支/新目录执行。

### 阶段 1：迁移核心模块（先 ES-MoE）

**动作**：

1. 移植 `routers.py`、`experts.py`、`modules.py`、`loss.py`，保留构造参数：`num_experts`、`top_k`、`router_temperature`、`noise_std`、`balance_loss_coeff`、`router_z_loss_coeff`。
2. 在目标项目增加适配层，将目标项目原有 block 的 `[B,C,H,W]` 接口映射到 `UltraEfficientRouter`。
3. 默认从单个中高层 block 接入；不要一开始替换整个 backbone/neck。
4. 记录每次 forward 的 `usage_frequency`、`importance`、Top-K index 和 z-loss，供后续诊断。

**验收**：

- 随机输入前向、反向、`state_dict` 保存/加载、`deepcopy` 均通过。
- `top_k <= num_experts`，且每个 batch 至少保留一个专家。
- 小 batch 下 GroupNorm/数值稳定性无异常。

**验证命令（基线仓库参考）**：

```bash
pytest -q tests/test_moe.py
```

### 阶段 2：接入训练损失与路由温度

**动作**：

1. 在训练 step 开始或结束清理 registry；一个 step 只聚合一次。
2. 采用 `moe_loss + mot_loss + moa_loss` 的分类型聚合，并保留 EMA 尺度归一化；不要把每步 detached 数值直接当权重。
3. 将 `hyp.moe` 作为总 mixture loss 的唯一外部增益；记录各分量和总损失。
4. 训练初期使用较高 router temperature，按 epoch 退火到目标值；退火策略应写入实验配置。

**验收**：

- 主任务梯度能传到 router。
- registry 多次 forward 后大小不增长。
- eval 模式的辅助损失为 0，不污染验证结果。
- 日志明确显示 box/cls/dfl/mixture loss。

**验证命令**：

```bash
pytest -q tests/test_mixture_aux_loss.py tests/test_mixture_fixes.py
```

### 阶段 3：配置驱动接入

**动作**：

1. 将新模块加入目标项目的统一导出文件和模型解析器 `base_modules`；模块名必须能从 YAML 解析到实际 class。
2. 为每个模型规模提供独立 YAML：`baseline`、`es-moe`、`moa`、`mot`、`moa-mot`，再提供一个联合配置。
3. 沿用目标项目的 width/depth scaling；若新模块参数不应缩放，显式写适配规则。
4. 每个配置只引入一种主要变量，避免联合配置无法归因。

**参考联合结构**：

`ultralytics/cfg/models/master/v0_8/det/yolo-master-moa-mot-n.yaml` 使用 MoA backbone、MoE 中间层和 MoT neck，可作为迁移后的结构模板，但不能直接假定目标项目通道数兼容。

**验收**：

- YAML 构建成功，模块数量与配置一致。
- 不同 scale 下通道数、head 数、`top_k` 合法。
- baseline 配置行为与迁移前一致。

**验证命令**：

```bash
pytest -q tests/test_moa.py tests/test_mot.py
```

### 阶段 4：受控训练与消融

**动作**：

1. 先用 1 epoch/少量 batch 做 pipeline smoke，确认 checkpoint、日志、验证入口和异常处理。
2. 正式消融固定数据、增强、epoch、batch、优化器、学习率、设备和精度；只改变 mixture 配置。
3. 每个配置至少 3 个 seed；记录 AP50-95、AP small/medium/large、参数量、激活 FLOPs、显存、P50/P95 延迟、吞吐。
4. 分别比较：
   - baseline → ES-MoE：验证稀疏路由收益。
   - baseline → MoA：验证多感受野收益。
   - baseline → MoT：验证多 Transformer 专家收益。
   - MoA → MoA+MoT：验证组合是否互补。
   - ES-MoE → 全联合：验证总收益和额外代价。

**验收**：只报告同口径可比结果。单次 smoke 只能证明流程跑通，不能声称指标提升。

**参考消融脚本**：`scripts/compare_moa_ablation.py`、`scripts/compare_mot_ablation.py`。

### 阶段 5：专家诊断与剪枝

**动作**：

1. 在固定验证子集收集每层专家利用率、dominant expert、collapse ratio 和路由熵。
2. 先只生成 pruning plan，不直接覆盖 checkpoint；阈值从 `0.15` 起做敏感性分析。
3. 物理删除低利用率专家，重构 router 输出维度并同步更新 `top_k`。
4. 剪枝后在同一验证集对比精度、参数量、延迟和显存；保存原模型与 pruned 模型的映射关系。

**验收**：至少保留一个专家；若 `top_k` 超过保留专家数必须 fail-fast；剪枝后可加载、可验证、可导出。

**参考命令**：

```bash
python ultralytics/nn/modules/moe/pruning.py MODEL.pt \
  --output pruned_model.pt --threshold 0.15 --dataset coco8.yaml
```

### 阶段 6：导出与硬件基准

**动作**：

1. 先验证 PyTorch eager 与 eval 输出，再验证 ONNX/TorchScript；固定 opset、输入尺寸、batch、dtype。
2. 对 GPU 延迟执行 warmup、显式同步，报告 median/P95；CPU/NPU 单独记录线程数和编译后状态。
3. 对动态 Top-K 做两条路径：训练/研究路径保留路由；部署路径在必要时使用静态图可追踪的软 Top-K 或剪枝后的固定专家集合。
4. 检查导出图中所有专家参数均存在，且运行时输出与 PyTorch 误差在预设阈值内。

**验收**：导出文件可独立加载；数值误差、延迟、显存和吞吐均有测量条件。

**验证命令**：

```bash
pytest -q tests/test_onnx_export_fix.py tests/test_exports.py
python scripts/bench_moe_micro.py --bs 1 --runs 30 --warmup 10
```

## 5. 文件迁移清单

| 目标项目位置 | 迁移内容 | 依赖顺序 |
|---|---|---|
| `nn/modules/moe/` | router、expert、核心 MoE、loss、诊断、剪枝 | 1 |
| `nn/modules/moa/` | MoA block、wrapper、温度退火、aux 收集 | 2 |
| `nn/modules/mot/` | MoT expert、router、wrapper、aux 收集 | 2 |
| `nn/modules/__init__.py` | 公开导出 | 3 |
| `nn/tasks.py` 或模型 registry | YAML 解析、base/repeat module 注册 | 3 |
| `utils/loss.py` 或 criterion | mixture aux 聚合与日志 | 4 |
| `cfg/models/...` | 单变量和联合配置 | 5 |
| `tests/` | shape、梯度、loss、配置、导出回归 | 每阶段同步 |
| `scripts/` | 诊断、剪枝、消融、微基准 | 6 |

## 6. 风险、监控与停止条件

| 风险 | 监控 | 停止/处理 |
|---|---|---|
| 路由塌缩 | 利用率、熵、dominant expert | 提高 balance/z-loss，检查 temperature；不直接扩大专家数 |
| aux 重复计数 | registry 长度、wrapper 去重测试 | 清理 registry 并修正聚合入口 |
| 训练不稳定 | loss NaN、梯度范数、z-loss | 降低 noise/aux 系数，确认 dtype 与归一化 |
| 小 batch 统计异常 | GroupNorm、每专家样本数 | 保留 GroupNorm，避免依赖 BatchNorm |
| 迁移后配置解析失败 | YAML 构建 smoke | 补齐导出和 parser 注册，不绕过解析器硬编码 |
| 导出缺专家/数值漂移 | ONNX 节点和 max diff | 固定图路径或先剪枝；禁止以导出成功替代数值验证 |
| 剪枝损失精度 | 同一验证集前后 AP 差 | 回退原 checkpoint，调阈值并重新评估 |

以下任一条件出现时暂停迁移并回到最近检查点：连续两次修改仍无法通过同一回归测试；无法确认评估口径；数据划分或权重来源发生变化；输出目录可能覆盖历史实验。

## 7. 最终交付物

1. 目标项目中的可配置 `ES-MoE`、`MoA`、`MoT` 模块与单模块/联合 YAML。
2. 辅助损失、路由诊断、剪枝和导出工具。
3. 分阶段回归测试与消融结果表，包含失败实验和测量条件。
4. 一份迁移 README：依赖版本、训练/验证/导出命令、checkpoint 兼容性和已知限制。
5. 不覆盖原始 baseline 的独立 checkpoint、日志、配置和 benchmark 结果。

## 8. 执行前需补齐的信息

- 迁移目标仓库和 commit（若不是当前仓库）。
- 目标任务：检测、分割、姿态或 OBB。
- 数据集路径与评估 split。
- 目标硬件、PyTorch/CUDA/TensorRT 版本。
- 可接受的精度下降上限与延迟预算。

