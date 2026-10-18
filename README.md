# PMDETR：设备感知的检测器压缩与自适应推理研究仓库

更新：2026-10-14（Asia/Shanghai）
性质：项目级说明（定位、研究线、配置、现状、问题、方案、创新点）。

## 入口导航

| 文件 | 用途 |
|---|---|
| [AGENTS.md](AGENTS.md) | 项目级约束；日常维护仅 AGENTS 与 current |
| [current.md](current.md) | 当前任务、本轮结果、已知问题、近期历史与下一步 |
| [Encoder算法设计.md](Spec/Archive/Encoder算法设计.md) | 剪枝 unit、粒度、EMA、预算与两阶段设计（按需） |
| [Stage1改进指令](Spec/Project/Stage1改进指令_20261014.md) | 改进依据：问题证明（§1）、决策项（U1–U5）、工作包（WP0–WP4）、实验队列（E1–E6） |
| [RLUpdate 说明](RLUpdate/README.md) / [实验结果](实验结果/README.md) | Decoder 路由模块；结果报告索引（按需） |

## 0. 证据等级约定

本文每个数值都标明来源：

| 标记 | 含义 |
|---|---|
| **实测** | 本仓库代码在指定设备上实际运行的输出，并有报告或远端路径 |
| **转录未核** | 来自历史文档中的截图转录，列名、口径和原始样本未核对 |
| **估算** | 按结构解析计算（MACs、参数），不是计时结果 |
| **设计预测** | LUT 等模型给出的预测，不是最终硬件测量 |

AP 统一用 0–100 标度，差值单位为 pp。Catalog 代码内部使用 0–1 标度（0.005 = 0.5 pp），报告中一律换算成 pp。


---

## 1. 项目定位

### 1.1 一句话定位

在**保持检测器外部接口不变**的前提下，从两个互补方向降低 RF-DETR 的推理延迟：

- **Encoder 线**：静态的结构化压缩，降低每张图都要付的固定成本；
- **Decoder 线**：按单张图像的复杂度动态选择 Decoder 的计算量，降低可变成本。

两条线的延迟证据都按目标设备分别标定。

### 1.2 为什么要两条线：瓶颈随设备变化

| 设备 / 运行时           |                                                 Encoder 占比 |                           Decoder 及其余部分占比 | 证据           |
| ----------------------- | -----------------------------------------------------------: | -----------------------------------------------: | -------------- |
| RTX 4090，FP32，batch=1 | Encoder 前向 4.145 ms，占完整模型前向 7.449 ms 的 **约 56%** | 约 44%（Projector、两阶段提议、Decoder、检测头） | 实测，20261014 |
| 树莓派 5，ORT           | Encoder 2257.89 ms，占预处理 + Encoder + 后处理合计的 **约 94.7%** |                                            约 5% | 转录未核       |

推论：

- 在 CPU 边缘设备上，Decoder 路由的理论加速上限约为 1.056×，**Encoder 压缩是唯一有效的手段**；
- 在 GPU 上，Decoder 和其他部分占比接近一半，**Decoder 路由才有意义**。

两条线不是二选一，而是覆盖不同设备上的瓶颈。最终系统应当是"设备 Catalog 同时描述 Encoder 变体和 Decoder Pair"（见 §5）。

### 1.3 研究对象：RF-DETR Medium

| 部件         | 配置                                                         | 来源                                    |
| ------------ | ------------------------------------------------------------ | --------------------------------------- |
| Encoder      | DINOv2 Small 窗口化版本；12 层；hidden 384；6 heads；MLP 宽度 1536；patch 16 | `src/rfdetr/config.py`、`dinov2.py`     |
| 输入与 token | 576×576，36×36 = 1296 个 patch token；第 3、6、9 层为全局注意力，其余 9 层为 2×2 窗口注意力 | `dinov2.py` 中的 `window_block_indexes` |
| 输出         | 四个特征层（`out_feature_indexes=[3,6,9,12]`）→ Projector    | 配置                                    |
| Decoder      | 两阶段；4 层；300 个 query；训练时 group_detr=13             | `config.py`、`transformer.py`           |
| 基线精度     | val2017 AP 54.7428                                           | 实测                                    |
| 计算量       | Encoder 约 34.3 GMACs，其中 MLP 约 53.5%                     | 估算                                    |

---

## 2. 仓库结构与模块状态

| 路径                                                         | 所属研究线 | 状态                                                         |
| ------------------------------------------------------------ | ---------- | ------------------------------------------------------------ |
| `src/rfdetr/models/backbone/encoder_scores.py`               | Encoder    | 已实现：NViT 式 MLP/QK/V 评分、SNP 的 QK 与 V 评分原语       |
| `src/rfdetr/models/backbone/encoder_iterative.py`            | Encoder    | 已实现并运行：LUT、窗口 EMA、预算、mask、停止状态机          |
| `src/rfdetr/models/backbone/encoder_pruning.py`              | Encoder    | 已实现并运行：按索引裁切、稠密化、strict 重载、MACs 解析     |
| `scripts/run_encoder_stage1.py`                              | Encoder    | 已实现并运行：统一入口，包含 profile-lut、prune、densify、evaluate、distill、run-all |
| 第二阶段 QK/V（预算分配、VBMF 选秩、实际裁切流程）           | Encoder    | 已实现（代码），未运行：`scripts/run_encoder_stage2.py`        |
| `src/rfdetr/models/decoder_execution.py`、`lwdetr.py` 的 `set_pair_controller` | Decoder    | 已实现：固定 `(D,Q)` 的执行接口                              |
| `RLUpdate/catalog/`                                          | Decoder    | 已实现：QualityTable、LatencyTable、ActionCatalog（Pareto、跳变边界、三条 route、四个 tier） |
| `RLUpdate/policy/`、`RLUpdate/src/complexity.py`、`ccm_moe/` | Decoder    | 已实现：TierRouter、CCM（6 种变体）、PPO 奖励                |
| `RLUpdate/train/tier/workflow.py`                            | Decoder    | 已实现：FP32、batch=1 的 TierPPO                             |
| `RLUpdate/evaluation/`、`deployment/`                        | Decoder    | 已实现：确定性评估；部署 Session 为可选                      |
| `.remote_patch/RLUpdate/...`                                 | Decoder    | **只存在于远端 worktree，未合入主线**：三条 route 的 gate、评估协议文件、`fixed_fastest_pair` 对照 |
| `src/rfdetr/models/backbone/ffn_routing.py`                  | 历史支线   | Full/Light 动态 FFN 原型；已知冲突是总参数比原模型更多，已停止推进 |

---

## 3. 研究线 A：Encoder 结构化剪枝与蒸馏恢复

### 3.1 问题定义与边界

在固定以下内容的前提下，裁切 DINOv2-S 内部的冗余宽度：

- head 数和原始 head 索引；
- hidden size 384、token 布局、四个输出、Projector，以及 Decoder 的结构和权重。

目标是得到一个**可直接替换**的小型稠密 Encoder：完整 val2017 AP 下降的**最终验收指标为 ≤0.5 pp**；当前阶段（2026-10-18 起）**不设硬性 AP 门限**、只报告 ΔAP 与对照，详见 [Encoder 阶段验收指标](Spec/Project/Encoder阶段验收指标_20261018.md)。同时在目标设备上实测到加速。

合法的剪枝单元：

| 动作            | 单元                                   | 一组                | 一组的参数量 |
| --------------- | -------------------------------------- | ------------------- | -----------: |
| MLP（第一阶段） | fc1 一行及其 bias，加上 fc2 对应的一列 | 同一层 16 个通道    |       12,304 |
| QK（第二阶段）  | 同一 head 内 Q 和 K 同索引的行         | 6 个 head 各删 4 对 |       18,480 |
| V（第二阶段）   | V 的一行加上 O 对应的一列              | 6 个 head 各删 4 个 |       18,456 |

### 3.2 方法流程

```text
总参数预算 B = 20%·P0，其中 25% 预留给第二阶段
  → 第一阶段：在训练中迭代删除 MLP
      （NViT 式 Taylor 评分 → 窗口 EMA → 每次删一组得分最低的 16 通道
        → 当 LUT 预测达到目标、或预算/宽度/轮数耗尽时停止）
  → 一次性稠密化，strict 重载
  → 以原始检测器为教师做四输出特征蒸馏 + 检测损失恢复（只训练 Encoder，Decoder 冻结但梯度可以穿过）
  → 第二阶段（待实现）：在恢复后的模型上用任务敏感度分配剩余预算，由 SNP 评分决定 QK/V 删除索引
  → 第二次稠密化 → 再恢复一次 → 完整 val2017 AP 与实测延迟
```

### 3.3 实验配置（20261014 实际运行）

配置文件：`configs/encoder_stage1_remote_10ep.json`

| 项目       | 取值                                                         |
| ---------- | ------------------------------------------------------------ |
| 设备与精度 | RTX 4090；FP32；关闭 TF32 和 cuDNN benchmark；batch=1；输入 576 |
| LUT        | 12 层 × 宽度 1536…1152（步长 16），共 300 个点；3 个独立进程，每点预热 20 次、测 100 次；只查精确宽度点 |
| 基线 T0    | Encoder 前向 mean 4.2695 ms（LUT 采集时的基线）              |
| 目标与预算 | 延迟比例 0.75；总减参 20%（4,419,533 个参数），其中 Attention 预留 1,104,883，第一阶段上限 3,314,650 |
| 剪枝训练   | train2017 打乱；AdamW，lr_encoder 1.5e-5，layer_decay 0.8，component_decay 0.7，梯度裁剪 0.1；学生模型处于 eval 模式；损失 = 检测损失 + 1.0 × 四输出相对 MSE |
| 剪枝控制   | 每 100 步一个评分窗口；EMA decay 0.9；每轮删 1 组；最小宽度 1152；最多 288 轮 / 28,800 步 |
| 恢复训练   | 10 epoch；batch 1，梯度累积 4；cosine 衰减到 0；只训练 Encoder |
| 评价       | 完整 val2017 共 5000 张；原 Decoder 和后处理；实际延迟用 500 张图、预热 50 次、3 个独立进程 |

### 3.4 当前结果

| 状态             |             AP |  AP_S |          Encoder 参数 |       Encoder 延迟 |   完整模型前向延迟 |
| ---------------- | -------------: | ----: | --------------------: | -----------------: | -----------------: |
| 原始模型         |          54.74 | 35.95 |            22,097,664 |           4.145 ms |           7.449 ms |
| 稠密化、未恢复   | 49.54（−5.20） | 27.74 | 18,787,888（−14.98%） |                  — |                  — |
| 恢复 10 epoch 后 | 52.29（−2.46） | 31.23 |                  同上 | 3.923 ms（−5.35%） | 7.229 ms（−2.96%） |

- 剪枝在 269 轮后停止，状态为 `TARGET_UNREACHABLE_RESERVED_BUDGET`；
- LUT 设计预测比例 0.922；实测 Encoder 延迟比例 0.946；
- 精度状态为 `RECOVERY_AP_NOT_ACCEPTABLE`。

### 3.5 存在的问题

**研究层面**

- **A1 目标事先不可行。** 只裁 MLP 且最小宽度 1152 时，MACs 最多减约 13.4%（估算）。在 20% 总参数预算下，两阶段合计约减 20% MACs（估算），而实测的 MACs→延迟兑现率只有约 43%（12.5% MACs 换来 5.35% 延迟）。0.75 在两个阶段都达不到，运行前也没有做可行性检查。
- **A2 选的加速手段弱。** batch=1 时 GEMM 规模小；Encoder 只占完整模型前向的约 56%（Amdahl 效应）。官方 RF-DETR-S 是 53.0 AP，官方 T4 FP16 测速比 M 快约 20%（官方数字，口径不同）。剪枝后的 M（52.29 AP，快约 3%）被它压过。
- **A3 没有对照。** 9/12 层停在最小宽度，结果接近均匀裁剪，评分方法的价值无法归因。

**方法层面**

- **A4 每次删除前样本太少。** 每删一组只训练 100 张图；NViT 是约 51,200 张。剪枝后立即掉 5.2 pp。
- **A5 评分公式。** fc1 行的 w·g 对应"把 GELU 之前的值置零"；fc2 列的 w·g 之和才是删除通道的精确一阶 Taylor 项。
- **A6 恢复配方偏弱。** lr 比官方低 10 倍；第 0 层有效 lr 约 4e-7；eval 模式使 group_detr 从 13 退化为 1；有效 batch 4；Decoder 冻结。
- **A7 小目标恢复最差。** AP_S 损失最大，而特征蒸馏用的是全局 MSE，对小目标没有额外权重。

**工程与证据层面**

- **A8 恢复训练缺能力。** 没有中间 epoch 的 AP，不支持 resume，增强随机数不受 seed 控制，实测延迟脚本不在仓库里。
- **A9（已解决）文档状态矛盾已对齐**：上述三处表述已于本轮修正；遗留 F7 P1（keep 索引解析形状错误，`densify`/`evaluate-*` 会 `TypeError`，见 current.md 已知问题）。

### 3.6 预期解决方案

改动细节见 `Spec/Project/Stage1改进指令_20261014.md`。

| 问题   | 方案                                                         | 产出                                              |
| ------ | ------------------------------------------------------------ | ------------------------------------------------- |
| A1     | 训练前做可行性检查：用 LUT 和动态规划求"全部到最小宽度"和"预算内最优"两个延迟下限，目标不可行时直接拒绝运行；同时估算第二阶段上限 | `stage1_feasibility.json`；用户据此重定目标或边界 |
| A2     | 在同一测量口径下测 RF-DETR-N/S/M，作为必须超过的精度–延迟曲线；论文写法改为"同一 Medium 精度下的压缩"或"超过 S 的帕累托点" | 同口径的比较曲线                                  |
| A3     | 按相同宽度用随机或幅值选通道做稠密化，先比较蒸馏前 AP，再决定是否做完整恢复 | 评分是否有用的归因证据                            |
| A4     | 删除间隔与评分窗口分开（例如每 1000 步删一次），剪枝期支持梯度累积（用梯度差取单个样本的梯度） | 剪枝后立即掉点幅度下降                            |
| A5     | 新增 `taylor_mlp_fc2_squared` 评分                           | 与 NViT 原评分的对照                              |
| A6     | 学习率、逐层衰减、train 模式、可选的 Decoder 微调（需用户确认），各跑 2 epoch 做短程比较 | 恢复训练的主要瓶颈                                |
| A7     | 按前景和尺度加权的四输出蒸馏（`fg_weight=0` 时等于现有行为） | AP_S 的恢复情况                                   |
| A8、A9 | `evaluate-epochs`、resume、学习率记录、seed 修复、延迟脚本入库；同步文档 | 可复现、文档自洽                                  |

### 3.7 Encoder 线的创新点与贡献

每条都写明"证据要求"。证据未齐之前，只能写成"方法设计"，不能写成"已证明的贡献"。

1. **可直接替换的检测 ViT 结构化剪枝。**
   - 贡献：在固定 head、四输出、Projector 和 Decoder 的约束下，给出 DINOv2 检测骨干的合法剪枝单元（MLP 769 参数、QK 18,480、V/O 18,456）、mask 与稠密等价、strict 重载的完整链路。剪枝后的 Encoder 可以直接替换，下游 Decoder 和 Catalog 只需重新标定、不需要改结构。
   - 证据要求：完整 val2017 AP 达标；与 RF-DETR-S 同口径比较。

2. **硬件实测锚定的宽度 LUT 停止准则，加上训练前的可行性求解。**
   - 贡献：LUT 是 batch=1、按实际窗口/全局层结构、在实测基线上做差分、只查精确宽度点；再用动态规划求预算内的延迟下限，在训练前判断目标能否达到。这与 NViT 在 V100、batch 576 上测吞吐的 DeiT 分类 LUT 不同。
   - 证据要求：LUT 预测与实测之间的误差分析（当前设计预测 0.922、实测 0.946，基线不同，需要同一基线复核）。

3. **不同类型评分在预算层面组合，而不是分数相加。**
   - 贡献：MLP 用任务 Taylor 迭代评分；QK/V 的 SNP 结构评分只决定删除哪些索引；跨类型的预算由恢复后的任务敏感度分配。这样避免把量纲不同的分数直接相加。
   - 状态：第二阶段待实现。证据要求：与"固定比例分配"和"直接混合分数"的对照。

4. **面向检测的恢复训练。**
   - 贡献：以原始检测器四输出特征为蒸馏目标，Decoder 冻结但梯度可穿过；拟加入前景和尺度加权，专门处理小目标损伤。
   - 证据要求：AP_S 的恢复幅度与无加权版本对照。

明确不宣称的内容：不是 NViT 或 SNP 的完整复现；当前评分优于均匀或随机裁剪尚未证明。

---

## 4. 研究线 B：Decoder `(D,Q)` Pair 路由

### 4.1 问题定义与机制

在冻结的检测器上，按单张图像选择 Decoder 层数 D 和 query 数 Q，在给定精度约束下降低平均延迟。

| 组件          | 机制                                                         | 代码                                                       |
| ------------- | ------------------------------------------------------------ | ---------------------------------------------------------- |
| Pair          | `(D,Q)` 作为不可拆分的动作；每张图只执行一次 Decoder；batch=1 | `decoder_execution.py`、`catalog/models.py` 中的 `PairKey` |
| QualityTable  | 服务器上为每个 Pair 跑完整 val2017 的 AP/AP50/AP75           | `src/calibrate_quality.py`                                 |
| LatencyTable  | 在目标设备上测每个 Pair 的 P50/P95，batch=1                  | `src/calibrate.py`                                         |
| ActionCatalog | 合并两张表，保留 Pareto 点、同一 D 下 Q 的延迟跳变边界、各 route 最快的可行 Pair 和参考 Pair，再为三条 route 各生成四个 tier | `catalog/builder.py`                                       |
| Router        | 输入为 P4 特征（GAP+GMP）加 CCM 复杂度 embedding，输出 4 个与设备无关的 tier logits | `policy/router.py`                                         |
| 训练          | TierPPO。奖励 = 质量项（与参考 Pair 的检测损失差）+ 延迟项（**用 Catalog 中的标定延迟，不用墙钟**）；Critic 只在训练时存在 | `policy/pair_reward.py`、`train/tier/workflow.py`          |
| 评估与部署    | argmax 选 tier；置信度低时只向更保守的 tier 提升一档；评估时不读取标注 | `evaluation/`、`deployment/`                               |

### 4.2 对 Decoder 结构的分析：D 和 Q 截断在 RF-DETR 里意味着什么

1. **D 截断不需要重训。** RF-DETR 训练时每一层 Decoder 都有辅助损失（`aux_outputs`），中间层本身就能直接输出检测结果。`run_layers=D` 只执行前 D 层（`transformer.py:411-418`）。这与 RT-DETR 在推理时减少 Decoder 层数的做法一致。
2. **Q 截断的含义是"保留得分最高的 Q 个两阶段提议"。** `refpoint_embed[:Q]` 和 `query_feat[:Q]`（`lwdetr.py:252-254`）让两阶段 topk 只选 Q 个提议（`transformer.py:294-295`）。相当于丢掉低置信度的提议，对目标密集的图像风险更大。
3. **有一部分开销与 Q 无关。** 两阶段提议头作用在全部 1296 个 memory token 上；可变形注意力的 value 投影作用在 memory 上。这两部分不随 Q 减少。
4. **batch=1 的 GPU 上延迟受 kernel 启动开销主导。** 减少 Q 几乎不降延迟，只有在跳变边界才明显；减少 D 才是主要收益来源（`builder.py` 注释提到每层的延迟步长超过 0.2 ms）。因此 Q 轴的价值高度依赖设备，这正是"Pair 标定"的合理性所在。
5. **能省的部分有上限。** Decoder 的 MACs 远小于 Encoder 的约 34 GMACs（估算）。在 CPU 设备上 Decoder 和后处理只占约 5%（转录未核）。Decoder 路由的收益上限由 Decoder 在该设备上的延迟占比决定。
6. **路由本身有开销。** baseline 版 CCM 在 36×36 的 P4 上是一个 1×1 卷积加三层 3×3 空洞卷积（512→512→256→256），约 **5.5 GMACs**（估算），可能和整个 Decoder 在同一量级。代码里还有更轻的变体：`token_pool`、`light_conv`、`slim_dilated`、`es_moe`。

### 4.3 实验配置（代码缺省值）

| 项目              | 取值                                                         | 来源                              |
| ----------------- | ------------------------------------------------------------ | --------------------------------- |
| Pair 网格         | D ∈ {1,2,3,4} × Q ∈ {128,192,256,300}，共 16 个              | `calibrate.py:425-426`            |
| 延迟标定          | batch=1；预热 200 次，测 500 次                              | `calibrate.py:495-496`            |
| 质量标定          | 每个 Pair 跑完整 val2017，maxDets=100                        | `calibrate_quality.py`            |
| Catalog           | ap_epsilon 0.001；latency_ratio 0.02；Q 跳变阈值 10% 或 0.2 ms；accuracy/balanced/latency 三条 route 的 AP 下降上限分别为 0.5/1.0/3.0 pp | `builder.py:25-50`                |
| TierPPO（medium） | 20 epoch；每次更新采样 64 步；minibatch 16；lr 3e-4；quality_temperature 0.1；容差 0.05；质量惩罚系数 2.0；熵系数 0.01；CCM 用 baseline；FP32 | `train/defaults/coco_medium.json` |

### 4.4 现有结果（全部为转录未核）

| 设备                   | 配置     |    AP |     P50 | 相对 baseline |
| ---------------------- | -------- | ----: | ------: | ------------: |
| TensorRT（设备未注明） | baseline |  54.7 | 8.67 ms |             — |
|                        | balanced | 54.63 | 7.80 ms |        −10.0% |
|                        | latency  | 53.85 | 6.66 ms |        −23.2% |
| 树莓派 5，ORT          | baseline | 54.70 | 2401 ms |             — |
|                        | balanced | 54.40 | 2330 ms |        −2.96% |
|                        | latency  | 53.85 | 2282 ms |        −4.96% |

- 两张表的 AP 列疑似互相错位，FPS 与 P50 也对不上；
- 服务器上的 5000 张图汇总 `TIERPPO_TARGET_CATALOG_20260901_152732_RESULTS.md` 不在当前工作区；
- 固定 Pair 的结果和控制器开销诊断只在历史记录中被引用。

### 4.5 存在的问题

**B1（严重）质量奖励被损失汇总方式扭曲。**

- `_weighted_detection_losses` 的 total 把 `weight_dict` 里的全部项加在一起，包括辅助层 `*_i` 和 `enc` 项（`workflow.py:156-170`）。
- 辅助输出的数量随执行的 D 变化：D 层只有 D−1 个辅助输出（`lwdetr.py:288`、`810-845`）。
- 分类损失按 query 求和、再按 num_boxes 归一，Q 越小，负样本项越少。
- 结果：浅层、少 query 的 Pair 的 total 损失会被系统性压低；`task_delta.clamp_min(0)` 之后，质量惩罚可能长期为 0，奖励因此偏向最快的 Pair。
- 这个判断来自代码路径，需要用同一张图在不同 D 下的损失数值核对一次。

**B2 路由开销没有计入奖励和 Catalog。** 奖励里的延迟只取 Pair 的标定延迟，CCM 和 Router 的开销（baseline 约 5.5 GMACs，估算）不在其中。训练目标与端到端收益不一致。

**B3 收益上限受设备上 Decoder 占比约束，且 Router 只能控制 Decoder。** 路由发生在完整 Encoder 和 Projector 之后，所以控制不了最大的那部分成本，在 CPU 设备上几乎没有收益空间。

**B4 缺少"自适应路由"必须超过的基线：**

- 静态 Pair 的凸包：随机混合两个固定 Pair，可以得到任意平均延迟；
- `fixed_fastest_pair`：目前只在远端 worktree 有实现；
- 逐图 oracle 上界：每张图都选最便宜且足够好的 Pair，用来量化"自适应"到底有多少空间。

没有这三项，看不出收益来自自适应，还是只来自"选了一个更快的固定 Pair"。

**B5 用 PPO 是方法过重。** 每张图只做一次决策，没有状态转移，这是一个 4 臂的上下文 bandit。PPO 的价值函数和 GAE 在这里没有作用，还降低样本效率；而且 batch=1 的 rollout 只有 64 步。

**B6 复杂度监督是启发式的。** 面积阈值 1024/9216 和手工权重（`complexity.py`；面积阈值在 rollout / CCM 预训练代码中，无独立 `complexity_targets.py`）不等于"这张图需要哪个 Pair"。CCM 预测的是目标数量和尺度，不是"Pair 是否够用"。

**B7 标定集和评估集重合。** QualityTable 和 route 阈值都在 val2017 上确定，最终评估也在 val2017 上（台账 Q06 未决），存在选择性泄漏。

**B8 Catalog 用数据集级 AP 做逐图决策。** 每个 tier 的约束来自整张数据集的 AP 下降，而混合路由后的 AP 不等于各 Pair AP 的线性组合。route 的 AP 约束只能在事后整体评估中验证。

**B9 代码和证据分散。** route gate 和评估协议只在远端 worktree（`.remote_patch` 是它的补丁副本），另外还有 `router-latency-opt`、`feat-quantized` 两个独立 worktree。历史结果文件不在仓库，树莓派数据只有截图转录。

**B10 与 Encoder 线耦合。** Encoder 的特征一改变，QualityTable、Catalog 和 Router 都会失效（见 README 中的约束），联合实验（台账 S06）没有做。

### 4.6 预期解决方案

| 问题 | 方案                                                         |
| ---- | ------------------------------------------------------------ |
| B1   | 质量信号只用最后一层的损失（排除 `*_i` 和 `enc`），分类损失改成与 Q 无关的归一方式；或者改用逐图的匹配召回率或 IoU 代理。先做一次数值核对，确认偏差的方向和幅度 |
| B2   | 在 LatencyTable 或 Catalog 中增加 `controller_overhead_ms`（CCM+Router 在目标设备上的实测值），奖励和 route 选择都使用 Pair 延迟加开销；在同一口径下比较各 CCM 变体的开销与路由收益 |
| B3   | 定位上：训练与压缩在 GPU 上进行；两条线的投入比重按目标部署设备的耗时占比决定，CPU 类设备上 Encoder 对于模型的运行时间影响占主导。 |
| B4   | 评估时固定输出四组：Original、fixed_fastest、静态凸包曲线、逐图 oracle 上界；先算 oracle 上界，如果空间很小，就停止在路由策略上投入 |
| B5   | 离线枚举 16 个 Pair 在训练子集上的逐图质量代理，生成 oracle 标签，先用监督学习或上下文 bandit 训练 Router，PPO 只作为对照 |
| B6   | 用 oracle 标签（每张图"足够好的最便宜 tier"）直接监督 CCM 或 Router，原有复杂度分数只作辅助 |
| B7   | 在 train2017 中留出一个子集用于标定 QualityTable 和阈值；最终只在 val2017 全量上报告一次 |
| B8   | Catalog 的约束只用于构造候选；route 是否达标只以事后完整评估为准（远端协议的 gate 已经是这个思路，应合入主线） |
| B9   | 把远端 worktree 的 route gate 和评估协议合入主线；把历史结果整理成摘要入库；补测树莓派的原始逐帧记录 |
| B10  | 两条线共用一份"检测器身份"：Encoder 变体每变一次，都按固定流程重新标定 QualityTable 和 LatencyTable，并重新训练或微调 Router |

### 4.7 Decoder 线的创新点与贡献

1. **把 `(D,Q)` 作为不可拆分、带跳变感知的动作空间。**
   - 贡献：设备上延迟的非线性（kernel、分块、注意力实现的切换点）直接编码进动作空间，并在 Catalog 中保留跳变边界，而不是把 D 和 Q 当成两个独立旋钮。
   - 证据要求：至少两种设备上的 Pair 延迟曲面，显示不可分性和跳变。

2. **Router 与设备解耦：输出抽象 tier，由设备 Catalog 解析成具体 Pair。**
   - 贡献：换新设备时只需测 LatencyTable 并重建 Catalog，不需要重训 Router。
   - 证据要求：在 A 设备上训练的 Router 直接用于 B 设备的 Catalog，与在 B 上重训的 Router 比较精度和延迟。这是该点能否成立的关键实验。

3. **只用标定延迟的奖励，以及严格的训练/评估/部署隔离。**
   - 贡献：奖励不受墙钟噪声影响；Actor 只看图像特征；Critic 只在训练时存在；评估和部署不读取标注。
   - 证据要求：B1、B2 修复之后，奖励与端到端收益一致。

4. **三条 route 的目标契约（accuracy/balanced/latency）及对应的正式达标条件。**
   - 贡献：同一个 Router 和同一个检测器，在不同精度要求下使用同一套评估协议。
   - 证据要求：每条 route 都超过静态凸包和 fixed_fastest。

明确不宣称的内容：

- "推理时可以减少 Decoder 层数"本身不是新内容（RT-DETR 已有这种做法）；
- 在 B4 的三项基线出来之前，不宣称自适应路由优于静态配置。

---

## 5. 两条线的关系与联合方向

1. **依赖关系**：Encoder 变体 → 特征改变 → QualityTable、Catalog、Router 都需要重新标定。Encoder 线的"可直接替换"约束（第 3.7 节第 1 条）正是为了让 Decoder 线只需重新标定、不需要改结构。
2. **联合 Catalog**：把动作从 `(D,Q)` 扩展为 `(Encoder 变体, D, Q)`。Encoder 变体包括原始版和剪枝稠密版。Catalog 按设备给出联合 Pareto 前沿：CPU 设备上前沿主要由 Encoder 变体决定，GPU 设备上主要由 D 决定。
3. **提前路由（可选研究点）**：用浅层 Encoder 特征提前决定后面走哪个 Encoder 变体，让动态推理也能覆盖 CPU 设备上的主要成本。前提是两个 Encoder 变体的显存或内存开销可以接受（注意历史 Full/Light 支线遇到的"总参数变多"问题）。
4. **四组对照（承接台账 S06）**：B0 原始模型；D0 原始 Encoder + 路由；E0 剪枝 Encoder + 完整 Decoder；DE 剪枝 Encoder + 重新标定后的路由。四组用同一套协议、在同一设备上比较。

---

## 6. 统一实验协议（两条线共用）

| 项目     | 约定                                                         |
| -------- | ------------------------------------------------------------ |
| AP       | COCO AP@[.50:.95]，0–100 标度，差值单位 pp；最终评估用完整 val2017 共 5000 张；标定和调参用 train2017 留出的子集 |
| 延迟口径 | 三种范围分开报告：Encoder 前向 / 完整模型前向 / 解码后图像到 CPU 预测（含预处理、H2D、后处理），不能混用 |
| 计时     | batch=1；预热 50 次、测 500 张不重复的图；3 个独立进程；AB/BA 交替；报告 mean、P50、P95 和按轮次计算的差值区间 |
| 设备     | 至少两种：RTX 4090 FP32（研究基线）+ 一种部署形态（TensorRT FP16 GPU，或树莓派 5 ORT）；每种设备分别建 LUT 和 LatencyTable |
| 必备基线 | 官方 RF-DETR-N/S/M 在同一口径下的精度–延迟曲线；Decoder 线另加 fixed_fastest、静态凸包、逐图 oracle |
| 证据标记 | 按 §0 的四个等级标注，不混写                                 |
| 项目约束 | 不配置 hash；远端原始文件留在服务器，本地只存摘要和远端路径  |

---

## 7. 路线图（按依赖顺序）

| 优先级 | 事项                                                         | 研究线 | 是否需要 GPU     |
| ------ | ------------------------------------------------------------ | ------ | ---------------- |
| P0     | 文档对齐；Encoder 运行前可行性检查；Decoder 奖励偏差的数值核对 | A/B    | 否，或只需分钟级 |
| P0     | 同一口径下测官方 N/S/M 的精度与延迟                          | 共用   | 是，较短         |
| P1     | 评价已有 epoch 6/8/10 的 AP；Encoder 对照组的蒸馏前 AP；Decoder 的 oracle 上界与静态凸包 | A/B    | 是，中等         |
| P1     | 修复奖励偏差、把路由开销计入延迟；合并远端 worktree 的 route gate | B      | 否               |
| P2     | Encoder 恢复配方的短程比较；用新方法重新剪枝                 | A      | 是，较长         |
| P2     | 用 oracle 标签训练 Router（监督或 bandit），PPO 作对照；跨设备迁移实验 | B      | 是               |
| P3     | 第二阶段 QK/V 剪枝；联合 Catalog；四组对照；树莓派实测       | A+B    | 是               |

---

## 8. 需要用户决定的事项

| 编号 | 事项                                                         |
| ---- | ------------------------------------------------------------ |
| R1   | Encoder 的延迟目标和边界：在当前边界下把目标调到可行值，还是降低最小宽度，或放开 token 数 |
| R2   | 恢复训练是否允许微调 Decoder 权重（结构不变）；这会影响 Decoder 线是否需要重新标定 |
| R3   | 论文的主要部署设备（GPU TensorRT 还是树莓派），决定两条线在论文中谁是主线 |
| R4   | 如果 Decoder 线的 oracle 上界很小，是否把这条线降为"设备标定框架"类贡献 |
| R5   | 远端 worktree 和历史结果入库的范围                           |

