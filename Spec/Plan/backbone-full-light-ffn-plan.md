# Backbone Full/Light FFN 动态路由 — 详细执行计划

状态：实现中（P0 微剖析 + Fixed-Light + Dynamic Top-1 原型已可 smoke）  
日期：2026-07-25  
范围：仅 DINOv2 backbone 的 FFN 路径；**不改 Decoder**；本期 **不接入 CCM**、**不做全网格 Quality/Latency 标定**。

---

## 0. 目标与非目标

### 0.1 最终想达到的系统目标（远期，非本期必达）

```text
图像
  → Backbone（可选：Full/Light FFN 动态路由，减特征提取算力）
  → 特征
  → CCM（用户指定一种变体，无 MoE）→ Tier → Catalog → (D,Q)
  → Decoder(D,Q)（结构不动）
```

两级资源分配：

| 层级 | 控制什么 | 本期是否做 |
|---|---|---|
| Backbone Full/Light FFN | 候选层 FFN 算力路径 | **本期验证** |
| CCM → (D,Q) | Decoder 配置 | **P2+ 以后** |

### 0.2 本期唯一目标

用证据回答：

1. 哪些 FFN 层值得动？（剖析）  
2. 固定轻量 FFN 能否 **wall-clock 加速** 且 **AP 可接受**？  
3. 仅当 2 成立时：Full/Light **动态路由** 能否形成更好的 **精度–延迟折中**？

### 0.3 本期明确不做

- Decoder 任何结构改动  
- Attention / win-non-win MoE  
- CCM-MoE；CCM 与 Catalog 接入  
- 全网格 Quality / Latency 标定与 Catalog 重建  
- 等容量多专家扩容叙事、论文级正式命名定稿  
- 默认的 cost loss、目标 Light 使用率（如 60%）  
- 默认单独实现与原 FFN 完全相同的 Fixed-Full 模块  

### 0.4 术语（内部，非正式论文名）

| 名称 | 含义 |
|---|---|
| **baseline** | 原始 RF-DETR；候选层为原版 FFN |
| **Fixed-Light** | 仅候选层 \(S\) 的 FFN 固定为更窄 MLP；无 Router |
| **Dynamic** | 候选层上 Full/Light Top-1 真稀疏动态路由 |
| **Fixed-Full** | 仅当 Dynamic 中 Full 路径 **≠** 原 FFN 时，用于排除封装/权重偏差的对照；默认不实现 |

成功叙事（动态阶段）：精度接近 baseline，平均延迟接近 Light，形成折中——**不要求** 同时精度高于 Full 且延迟低于 Light。

---

## 1. 总流程与决策树

```text
P0   性能剖析（+ 可选精度敏感性）
     → 输出候选层集合 S，或「本期不替换 FFN」

P0.5 baseline vs Fixed-Light(S)
     → 无 Router
     → 不加速或 AP 不可接受 → 停止（可调 Light 宽度/S 再试，仍不加 Router）

P1   Full/Light dynamic routing（Top-1 真稀疏）
     → 仅 P0.5 通过后
     → 验收：精度–延迟折中，非「全面优于固定策略」

P2+  仅 P1 Go 之后（另立项）
     → 更长训练 / 是否需要成本正则（由数据驱动）
     → 冻结 backbone → 含 MoE 的全网格标定 → CCM → Catalog
```

```text
P0: 哪些 FFN 贵？候选 S？
  ├─ 不值得动 → 停
  └─ S 确定
       ▼
P0.5: baseline vs Fixed-Light
  ├─ 不加速 或 AP 不可接受 → 停（可不加 Router）
  └─ 加速且 AP 可接受
       ▼
P1: Dynamic Top-1
  ├─ 无折中收益 → 停在 Fixed-Light 或放弃
  └─ 有折中收益 → P2+
```

---

## 2. P0 — 性能剖析（必须先做）

### 2.1 目的

决定 **候选替换层 \(S\)**，而不是形式化走过场。  
**默认从最后两层 FFN 起看**，但 **最终 \(S\) 由实测耗时与（建议）精度敏感性决定**，P0 必须能改变设计。

### 2.2 测量条件（写进实验记录）

| 项 | 要求 |
|---|---|
| batch size | 1 |
| 分辨率 | 目标部署分辨率 |
| 精度 | FP32（与当前研究口径一致，除非另有声明） |
| Decoder Pair | **固定一个** `(D,Q)`（控制变量） |
| 设备 | 目标 GPU |
| warmup | ≥ 20 |
| 计次 | ≥ 50–100，`cuda.synchronize` 或 CUDA Event |
| 输入 | 固定若干代表图或短 val 子集（记录 seed / 列表） |

### 2.3 必须采集的指标

```text
端到端推理延迟 T_e2e
├─ Backbone
│  ├─ 每个 ViT Block
│  │   ├─ Attention
│  │   └─ FFN
│  ├─ Embeddings / 其他 backbone 内开销
│  └─ MultiScaleProjector（特征投影）
├─ Decoder（固定 D,Q）
└─ 后处理 / 同步 / 其他
```

产出表（示例列）：

| 模块 | ms | 占 e2e % | 备注 |
|---|---|---|---|
| e2e | | 100% | |
| backbone | | | |
| block_i attn | | | 逐层 |
| block_i ffn | | | 逐层 |
| last-2 ffn 合计 | | | 默认候选参考 |
| projector | | | |
| decoder | | | |

工具：优先 **CUDA Event** 包模块；可选 `torch.profiler` 作 kernel 级补充。

### 2.4 决策方式（无硬比例门槛）

**不使用**「FFN 占 e2e &lt; 5%–8% 则一律暂缓」作为硬门槛。

综合考虑：

1. 项目希望再省多少 **毫秒**  
2. 当前端到端绝对延迟  
3. 候选 FFN 的 **绝对 ms** 与实现成本  
4. 若方法有效，是否计划扩展到更多层  

**P0 出口（必须写进记录）：**

```text
决策：替换层 S = { ... }  或  本期不替换 FFN
理由：耗时数据 +（可选）敏感性 + ms 预算 + 实现成本
默认候选：最后两层 FFN；若数据否定则改 S
```

### 2.5 可选：精度敏感性

对耗时最高的 1–2 个 FFN 层做极短 Fixed-Light 试探或记录「该层变窄风险」，避免只换最贵层却 AP 先崩。非阻塞，但推荐。

### 2.6 代码落点（实现时）

| 位置 | 动作 |
|---|---|
| `WindowedDinov2WithRegistersLayer` | 可选计时钩子：attn / ffn 分段 |
| `backbone.forward` / 脚本 | e2e、backbone、projector、decoder 分段 |
| `scripts/` 或 `RLUpdate` 诊断脚本 | 一键出表，写入 `outputs/profile/...` |

### 2.7 验收

- [ ] 完整延迟表落盘  
- [ ] 书面决定 \(S\) 或不做  
- [ ] 测量条件完整可复现  

**未完成 P0 不得进入完整动态路由开发；可进入 P0.5 的前提是 \(S\) 已定。**

---

## 3. P0.5 — 固定轻量路径（无 Router）

### 3.1 目的

回答更简单、更关键的问题：

> **固定轻量 FFN 能否真正 wall-clock 加速，且 AP 是否可接受？**

若此处不成立，**Router、Top-1、成本正则、专家使用率均无研究必要**。

### 3.2 对照设置

| 配置 | 实现 |
|---|---|
| **baseline** | 原始模型；**不**再实现一套与原 FFN 相同的 Fixed-Full |
| **Fixed-Light** | 仅将 \(S\) 中层的 `mlp` 换成固定更窄 FFN |

仅当后续 Dynamic 的 Full 路径与原 FFN **实现不等价** 时，再增加 **Fixed-Full** 封装对照（排除权重复制/封装偏差）。

### 3.3 Fixed-Light 设计约束

- 输入输出 dim = `hidden_size`，与原 MLP 接口一致  
- 内部宽度按比例缩小（如 `mlp_ratio` 减半或 1/4；具体比例作为实验旋钮）  
- 无路由、无多专家、无噪声  
- Attention、Decoder、Projector 结构不变  

### 3.4 训练 / 评估协议（最小）

| 项 | 建议 |
|---|---|
| 初始化 | 从 baseline 检测权重加载；Light 层重新 init 或从原 FFN 压缩 init（记录哪种） |
| 训练 | 短 finetune 或与项目一致的最小可比较协议；**同一协议比 baseline** |
| 评测 Pair | 与 P0 相同的固定 `(D,Q)` |
| 延迟 | 目标 GPU、bs=1、同分辨率；报 **候选层 FFN wall-clock** 与 **e2e** |
| 精度 | COCO AP（可用约定 val 协议；全量或可复现子集，需写明） |

### 3.5 验收（Go / No-Go）

**Go（同时满足）：**

1. **延迟**：在目标硬件上，`Fixed-Light` 的候选层 FFN wall-clock **或** e2e **低于** baseline（以项目关心的指标为主，两者都记）  
2. **精度**：AP 相对 baseline 在 **项目自定可接受预算** 内  

**No-Go：**

| 现象 | 行动 |
|---|---|
| 不加速 | 调 Light 宽度 / 改 \(S\) 后再试一轮；仍失败则 **停止**，不加 Router |
| 加速但 AP 不可接受 | 加宽 Light 或换 \(S\)；仍失败则 **停止** |
| FLOPs 降但 wall-clock 不降 | 判定加速失败；记录 bs=1 / kernel 原因 |

禁止仅用「FLOPs 下降」或「参数量下降」宣布 P0.5 成功。

### 3.6 代码落点

| 位置 | 动作 |
|---|---|
| `dinov2_with_windowed_attn.py` Layer | 配置：`ffn_mode=baseline|fixed_light`，`light_ratio`，`ffn_replace_layers=S` |
| 配置 / CLI | 暴露上述开关 |
| 测试 | shape 与 baseline 一致；Light 参数量更小 |

### 3.7 交付物

- Fixed-Light 可运行配置与 checkpoint（若训了）  
- 对比表：baseline vs Fixed-Light 的 AP、FFN ms、e2e ms  
- Go/No-Go 结论  

---

## 4. P1 — Full/Light 动态路由（仅 P0.5 Go 后）

### 4.1 目的

在 **已证明轻路径物理上有用** 的前提下，验证：

> Top-1 真稀疏的 Full/Light 动态路由，能否在 baseline 与 Fixed-Light 之间取得 **更好的精度–延迟折中**。

### 4.2 范围冻结

| 项 | 取值 |
|---|---|
| 替换层 | P0 确定的 \(S\)（非写死 last-2，除非 P0 选了 last-2） |
| 路径数 | Full + Light（两路径） |
| 路由 | Top-1 |
| 执行 | **真稀疏**：每层每步只执行 1 个路径的 FFN |
| Attention | 不改 |
| Decoder | 不改 |
| CCM / 全标定 | 不做 |

### 4.3 Full 路径与 Fixed-Full

| 情况 | 要求 |
|---|---|
| Full = 与原 FFN **同结构**，权重从原 FFN 复制 | 不强制单独 Fixed-Full 模块；Full≈baseline 层 |
| Full 封装/结构与原 FFN 不同 | 增加 Fixed-Full 对照，排除实现偏差 |

### 4.4 真稀疏实现要求

- 推理（及建议训练）**只** `forward` 被选中的路径  
- **禁止**「两条都算再 mask」冒充稀疏  

单测：

- 未选路径 forward 次数 = 0  

**注意：真稀疏 ≠ 真实更快。** 还必须测 wall-clock（见验收）。

动态路由额外开销需知情：Python 分支、索引、kernel launch、bs=1 利用率等——计入实测，不靠理论 FLOPs。

### 4.5 Router（最小）

- 输入：该层 token 表示（图像级 mean pool 可先做；记录风险：抹平局部复杂度）  
- 输出：2-way logits → Top-1  
- 训练：检测主损失；**默认不加** cost loss / 目标使用率  
- 仅当出现「永远 Full」或「乱用 Light 掉点」等数据后，再 **另开** 成本正则设计（不预设 60% Light）

层间：优先 **每层独立 router 参数**（避免强制同选）；若实现求简可共享，须在报告中声明。

### 4.6 训练

- 初始化：Full ← 原 FFN 权重；Light ← P0.5 或合理 init；router 随机  
- 短/中程检测 finetune；记录协议  
- eval：noise=0，Top-1 确定性  

### 4.7 验收（改写后的折中标准）

在目标 GPU、bs=1、与 P0.5 可比协议下，报告三方：

| 策略 | 预期角色 |
|---|---|
| baseline | 精度高，延迟高 |
| Fixed-Light | 延迟低，精度可能低 |
| Dynamic | 精度接近 baseline，平均延迟接近 Light |

**P1 Go 当（合取，允许项目微调阈值）：**

1. **相对 baseline**  
   - 平均或 P50 **延迟下降**（e2e 和/或候选 FFN，以项目主指标为准）  
   - AP 掉点可接受，**或** 掉点明显小于「同等延迟下乱砍」的预期，且优于「只看延迟」的不可用区  

2. **相对 Fixed-Light**  
   - **AP 更高**（恢复足够精度）  
   - 延迟允许略高于 Fixed-Light，但应 **仍明显低于 baseline**（否则动态无平均加速意义）  

3. **折中**  
   - 在精度–延迟平面上，Dynamic 比「只用 baseline」或「只用 Fixed-Light」更可取  
   - **不要求** 精度 > baseline 且延迟 < Fixed-Light  

4. **工程**  
   - 可训练、稳定  
   - 真稀疏单测通过  
   - 若 Full≠原 FFN：Fixed-Full 封装消融通过  

**P1 No-Go：** 无折中收益；或延迟不降；或相对 Light 不回精度；或无法稳定训练。

### 4.8 交付物

- Dynamic 配置 + checkpoint  
- 三方对比表：AP、e2e ms、FFN ms、（可选）Light 选择率  
- Go/No-Go 与是否进入 P2+ 的建议  

---

## 5. P2+ — 仅 P1 Go 之后（本期只列提纲，不展开工程）

顺序固定：

1. （可选）由 P1 日志决定是否加 cost 项 / 使用约束——**数据驱动，无预设 60%**  
2. 充分训练并 **冻结** backbone（含动态 FFN）  
3. **重新** 测量含该 backbone 的 Quality + Latency 全网格（**禁止复用** 无该改动的旧表）  
4. 用户指定 **一种** CCM 变体（无 CCM 内 MoE）→ pretrain / TierPPO  
5. Catalog = Quality ⋈ Latency；端到端评估  

训练边界：

```text
先训 backbone 动态 FFN → 冻结 → 再训 CCM/Router
```

---

## 6. 与现有 PMDETR 边界的关系

| 边界 | 本期 |
|---|---|
| Decoder 结构 / Pair 网格语义 | 不动 |
| batch size = 1 | 延迟与评测保持 |
| CCM 多变体 | 不接入；远期消融用 |
| 旧 Quality/Latency | 不用于结论；P2+ 才建新表 |
| 已有 `ccm_moe` 代码 | **不**作为 backbone 主路径；与本计划解耦 |

---

## 7. 风险与应对

| 风险 | 应对 |
|---|---|
| bs=1 下窄 FFN 不省 wall-clock | P0.5 No-Go；停止动态 |
| mean-pool router 塌缩 | P1 记录选择率；先不加复杂 cost，可试固定策略上界 |
| 与未来 CCM 双重复杂度决策 | 时间解耦：backbone 先冻结再 CCM；职责：FFN 算力 vs (D,Q) |
| 动态路由 Python 开销吃掉收益 | 计入 wall-clock；过重则简化 router 或维持 Fixed-Light |
| 写死 last-2 与 Profile 脱节 | \(S\) 仅来自 P0 出口文档 |

---

## 8. 建议目录与实验产物

```text
outputs/
  profile/<date>_p0/          # 延迟表与 S 决策
  fixed_light/<date>_p05/     # AP + latency vs baseline
  dynamic/<date>_p1/          # 三方对比与 Go/No-Go
```

配置记录模板（每阶段一份 JSON/Markdown）：

- 设备、分辨率、精度、`(D,Q)`、权重路径  
- \(S\)、Light 宽度比  
- 训练 epoch/数据协议  
- 指标表与结论  

---

## 9. 阶段检查清单（执行用）

### P0

- [ ] 测量条件记录完整  
- [ ] 逐层 Attn/FFN + e2e 表  
- [ ] 候选层 \(S\) 或「不做」书面结论  

### P0.5

- [ ] Fixed-Light 可跑  
- [ ] baseline vs Fixed-Light：FFN ms、e2e ms、AP  
- [ ] Go / No-Go  

### P1（仅 Go 后）

- [ ] Top-1 真稀疏单测  
- [ ] wall-clock：模块 + e2e  
- [ ] 三方 AP–延迟表  
- [ ] 折中 Go / No-Go  

### P2+（仅 P1 Go 后）

- [ ] 冻结 backbone  
- [ ] 新 Quality / Latency（含动态 backbone）  
- [ ] CCM 变体 + Router  
- [ ] Catalog 与端到端  

---

## 10. 实施顺序（开发任务拆分）

| 序号 | 任务 | 依赖 | 完成定义 |
|---|---|---|---|
| T1 | P0 计时钩子 + 报表脚本 | 无 | 延迟表 + \(S\) 决策文档 |
| T2 | 配置化 Fixed-Light 替换 \(S\) 层 FFN | T1 | 可加载 baseline 权重并替换层 |
| T3 | P0.5 训练/评测与延迟脚本 | T2 | 对比表 + Go/No-Go |
| T4 | （条件）Dynamic：两路径 + Top-1 稀疏 + 层 router | T3=Go | 单测稀疏 + 可训 |
| T5 | P1 三方评测与折中结论 | T4 | 报告 + Go/No-Go |
| T6 | （条件）P2+ 另开计划 | T5=Go | 见第 5 节 |

---

## 11. 权威结论摘要

1. **先 Profile 定 \(S\)**（默认看 last-2，可改）。  
2. **P0.5 = baseline vs Fixed-Light**；不默认实现 Fixed-Full。  
3. 固定 Light 不加速或 AP 不可接受 → **不做动态路由**。  
4. **P1 验收 = 精度–延迟折中**，不是同时打赢 Full 与 Light。  
5. 真稀疏必须测 **wall-clock**，forward 计数只是必要非充分。  
6. 成本正则、正式命名、全网格标定、CCM **全部后移** 到证据之后。  

本文档为 backbone Full/Light FFN 路线的执行权威；与 `device-catalog-tier-routing-design.md` 的 Catalog 体系在 **P2+** 再汇合。
