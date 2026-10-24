# 当前任务

更新：2026-10-18（Asia/Shanghai）。本文同时记录历史状态与下一步，不再维护独立台账或执行 Spec。

## 目标与状态

Encoder 剪枝第一阶段（MLP 迭代剪枝 → 稠密化 → 蒸馏恢复 → AP / 延迟评价）**已实现并已运行**，但精度与延迟均未达标。第二阶段（Attention 一次性 QK/V 剪枝：SNP/VBMF 评分、batch-16 宽度 LUT、精确 DP 预算分配、稠密化、恢复与评价）**代码已实现，未运行**。当前主线是按[Stage1改进指令](Spec/Project/Stage1改进指令_20261014.md)修正方法、代码与文档；该文件是改进依据，§1 问题表是对现状的证明。算法与配置见[Encoder算法设计](Spec/Archive/Encoder算法设计.md)；项目级总览见 [README](README.md)。

## 20261014 运行结果（实测，RTX 4090，RF-DETR Medium）

配置 [encoder_stage1_remote_10ep.json](configs/encoder_stage1_remote_10ep.json)；远端根目录 `/home/ardeon/ComputerVision/PMDETR_agent_runs/stage1_mlp_distill10_20261014`，产物在 `results_retry2`，延迟数组在 `results_retry2/latency_measured_20261014T163357`。原始日志、权重、预测留在服务器。

- **剪枝**：269 轮、26,900 次更新，删 3,309,776 参数；停止 `TARGET_UNREACHABLE_RESERVED_BUDGET`；最终宽度 `[1152,1152,1152,1152,1184,1328,1152,1152,1248,1152,1152,1152]`，Encoder 减参 14.98%；LUT 预测比例 0.922（目标 0.75 未达）。
- **恢复**：10 epoch，295,720 次更新，12 小时 33 分；检测损失 5.729→5.329，特征 MSE 0.0929→0.0701。

| 模型（完整 val2017） | AP | 相对原始 |
|---|---:|---:|
| 原始 RF-DETR Medium | 54.7428 | — |
| 稠密剪枝、未恢复 | 49.5415 | -5.2013 pp |
| 稠密 + 蒸馏 10 epoch | 52.2851 | -2.4577 pp（未达标） |

| 实测延迟（FP32，batch 1，500 图 × 3 进程） | 原始 | 剪枝恢复后 | 下降 |
|---|---:|---:|---:|
| Encoder 前向 | 4.1451 ms | 3.9233 ms | 5.35% |
| 完整模型前向 | 7.4493 ms | 7.2289 ms | 2.96% |
| 解码后图像至 CPU 预测 | 9.3816 ms | 9.1789 ms | 2.16% |

Encoder 实测比例 0.9465。详见[AP 报告](实验结果/阶段1MLP剪枝蒸馏_val2017评价_20261014.md)、[延迟报告](实验结果/阶段1MLP稠密蒸馏_实际延迟_20261014.md)。

## 20261015 运行结果（实测，RTX 4090，v2 恢复配方）

配置 [encoder_stage1_remote_v2_10ep.json](configs/encoder_stage1_remote_v2_10ep.json)（恢复段：encoder+decoder 微调、lr 1.5e-4/1e-5、warmup 500 步、student_mode=train、fg_weight=2.0、bs=16/accum=1）；远端根目录 `/home/ardeon/ComputerVision/PMDETR_agent_runs/stage1_mlp_v2_trainmode_20261014`，代码镜像 `workspace/`，原始日志、权重、预测留在服务器。

- **剪枝**：269 轮、26,900 次更新，删 3,309,776 参数；停止 `TARGET_UNREACHABLE_RESERVED_BUDGET`；宽度 `[1152,1152,1152,1152,1168,1328,1152,1152,1264,1152,1152,1152]`，Encoder 减参 14.98%；LUT 预测比例 0.920（目标 0.75 未达）。
- **恢复**：10 epoch、73,930 次更新，约 10.5 小时。

| 模型（完整 val2017） | AP | 相对原始 |
|---|---:|---:|
| 原始 RF-DETR Medium | 54.7428 | — |
| 稠密剪枝、未恢复 | 49.6913 | -5.0515 pp |
| 稠密 + 蒸馏 10 epoch | 52.4119 | -2.3309 pp（未达标） |

v2 增强配方较 1014 轮仅多追 0.13 pp（52.29→52.41）。中间 epoch AP（evaluate-epochs）：epoch6 51.95（-2.79 pp）→ epoch8 52.25（-2.50 pp）→ epoch10 52.41（-2.33 pp），仍在爬升但已减速

## 20261018 运行结果（实测，RTX 4090，v2 恢复 20 epoch 续跑）

配置同一文件 [encoder_stage1_remote_v2_10ep.json](configs/encoder_stage1_remote_v2_10ep.json)（远端为 `epochs=20`、`resume_from_epoch=10`，从 v2 的 epoch10 检查点续到 20）；远端根目录 `/home/ardeon/ComputerVision/PMDETR_agent_runs/stage1_mlp_v2_trainmode_20261014`，日志 `run_resume20.log`。

- **恢复**：蒸馏 epoch 11→20，2026-10-17 15:37:28 起、10-18 02:29:25 止（约 10 h 52 min），每 epoch 7,393 步、累计 147,860 次更新；随后 `evaluate-epochs`（02:29–02:33）与 `evaluate-after`（02:33–02:35）完成，进程已退出，GPU 空闲。
- **损失仍下降**：检测损失 epoch11 6.358 → epoch20 5.891，特征 MSE 0.1020 → 0.0855。

| 模型（完整 val2017） | AP | 相对原始 |
|---|---:|---:|
| 原始 RF-DETR Medium | 54.7428 | — |
| 稠密剪枝、未恢复 | 49.6913 | -5.0515 pp |
| 稠密 + 蒸馏 20 epoch | 52.1774 | -2.5655 pp（未达标） |

- 中间 epoch AP：epoch15 51.6351（-3.11 pp）→ epoch20 52.1774（-2.57 pp）；**较 10-epoch 的 52.4119 反而低 0.23 pp**，`quality_state=RECOVERY_AP_NOT_ACCEPTABLE`、`user_acceptance=PENDING`。续跑起点 epoch 11 损失（6.358）明显高于 10-epoch 结束时的水平，与续跑重新 warmup（500 步、lr 1.5e-4）后的扰动一致；损失持续下降而 AP 不升，说明延长蒸馏不是补回 2.3 pp 的有效方向。

- **补充核验（2026-10-18 13:12，Asia/Shanghai）**：SSH 主机 `ArdeonLinx` 无相关训练/评价进程，RTX 4090 利用率 0%、显存 41 / 24564 MiB、无 GPU 计算进程。`status.json` 明确记录 `completed / evaluate-after`，时间 02:35:06；旧 tmux 服务进程中保留的启动命令不代表训练仍在运行。
- **评价与损失记录**：`ap_before.json`、`ap_epoch_10/15/20.json`、`ap_after.json` 的图像 ID 均与 baseline 逐项相同（5,000 个唯一 ID，val2017，maxDets=100）。现有恢复损失文件仅含 epoch 11–20，共 73,930 条完整 batch 记录，未发现无法解析的记录或非有限 loss；续训日志有两条 `invalid value encountered in divide` 警告，未见 Traceback / OOM，后续评价已完成。
- **口径差异与权重状态**：epoch 20 比 epoch 10 低 0.2345 pp。最终报告仍只提供 LUT 比例 0.92036（目标 0.75）；硬件延迟实测见下节。本轮未更改远端配置或 Stage 2 权重选择，原始日志、预测和权重仍留在服务器。

## 20261018 延迟实测（20 epoch 蒸馏模型）

使用 RTX 4090、FP32、batch 1，对 `stage1_dense_recovered.pth`（20 epoch 恢复后）运行 500 张 val2017 图像 × 3 轮；每轮使用 500 个唯一图像 ID，5 个预热 batch。三个延迟边界分别记录如下：

| 边界 | mean ms/img | P50 ms/img | P95 ms/img | 汇总样本数 |
|---|---:|---:|---:|---:|
| Encoder 前向 | 3.898 | 3.887 | 3.989 | 600 |
| 完整模型前向 | 7.215 | 7.213 | 7.290 | 600 |
| 端到端（数据读取/变换至 CPU 预测） | 11.451 | 11.322 | 12.116 | 3,000 |

纯前向边界每轮按两种模型顺序各测 100 次 batch，故每轮 200 个计时样本；端到端边界每轮对同一组 500 图各跑两遍，故每轮 1,000 个计时样本。三轮样本数按实测计时记录汇总，不代表不同图像数。端到端边界包含数据读取和预处理，与 20261014 报告中不含这部分的“解码后图像至 CPU 预测”口径不同，不直接比较绝对值。

远端配置：`latency_500x3_20261018_config.json`；报告：`latency_500x3_20261018/latency_summary.md`、`latency_report.json`；原始分轮统计与日志保留在同一实验目录：`/home/ardeon/ComputerVision/PMDETR_agent_runs/stage1_mlp_v2_trainmode_20261014/latency_500x3_20261018`。实验退出码 0，GPU 已空闲。

## 已知问题

- **P1（已修并端到端验证）**：`encoder_pruning.py` keep 索引解析兼容两种形状；本轮远端 densify/恢复全程通过。
- **已修并已验证**：`run-all` 复用旧产物前的出处校验在本轮续跑中实际生效（masked/dense 复用通过、剪枝未重跑）；`check_encoder_stage1.py` 误报修复同上。
- **等价门禁 flaky → 已改**：原 1e-4 逐元素比较 detector 输出对 decoder 混沌放大过严（噪声探针下 1e-5 级 encoder 差异放大到 logits 1.6+）；本轮在 `run_encoder_stage1.py` 把门禁改为确定性权重级精确相等（MLP 切片 `torch.equal` + masked 通道全零 + 非 encoder 全等），encoder 四输出保留 1e-4 比较，detector 输出差异仅记录在 `stage1_dense_reload.json`。
- 方法层面的问题（0.75 目标事先不可达、评分口径、恢复配方、无对照组、无官方小模型比较）见改进指令 §1；配置中约 10 个键无代码读取，`alpha/beta` 只写日志。
- 恢复 bs>1 已实测（bs=16 全程无 OOM）；epoch 6/8/10 中间 AP 已补测（见上节）；`resume_from_epoch` 已实测（20261017–18 从 epoch10 续到 20）。
- **远端代码镜像滞后**：`stage1_mlp_v2_trainmode_20261014/workspace/` 下无 `src/rfdetr/util/training_progress.py`，`run_encoder_stage1.py` 也无 `TrainingProgress` 引用，因此 20261017–18 续跑日志只有每 epoch 的 JSON 记录、无 per-batch 进度条/ETA；下次远端训练前需重新同步本地脚本与源码。
- 服务器磁盘 85%（`/` 465G，剩 68G），本目录 20 个 329 MB 检查点约占 6.6 GB。

## 本地临时目录清理（2026-10-18）

已清理 `.analysis/`、`.agents/`、`.pytest_cache/`、`pytest-of-ArdeonWork/`、`.remote_patch/`、`.review_tmp_encoder_motivation/`、`.tmp_encoder_motivation/`、`.tmp_stage2_check/` 及 Python `__pycache__/`。未发现 `实验结果.tmp*`。`.agents/skills/experiment-runner/SKILL.md` 随 `.agents/` 删除，其他本地目录和 Git 历史中未找到副本；远端实验前需从备份恢复或重建。`RLUpdate/` 是 Decoder 路由另一条工作线，与 Encoder 剪枝无关。

## 近期历史

- **2026-10-19（Encoder 诊断 P1：D1–D5）**：按[技术设计](Spec/Project/Encoder诊断修复技术设计_20261019.md)完成 P0（新增 `encoder_diagnostics.py`/`run_encoder_diagnostics.py`、`run_encoder_stage1.py` 加 D7 `output_kd` 与 D8 续训语义、6 个配置；真实权重 CPU smoke 通过）与 P1（远端 6 动作串行，22:04–23:12 全部 completed）。报告：[Encoder诊断_20261019.md](实验结果/Encoder诊断_20261019.md)；远端 `diag_20261019/`。关键数值：D1 gemm 比例 0.928–0.932 ≫ 0.766（GEMM tile 量化，graph 0.931–0.936 未达 0.8765 MACs 比例）；D2 误差不以均值偏移为主（mean_fraction≈0.12），block 11 growth 占总增长 52–57%（窗口注意力、宽度 1152、输出即 tap3）；D3 各段 reverse ΔAP 20.6–31.0%、S2 略大，损伤不集中；D4 C0(given)=43.08、C1 random=24.20、C2 magnitude=21.50、C3 wanda=37.53——Taylor 选通道显著有效（+5.55pp），剪枝期训练贡献 +6.61pp；D5 ridge_local=51.96、ridge_teacher=51.53（较 C0 +8.87/+8.45，ridge_local 距 v2_ep10 仅 0.46pp）→ **一次性剪枝+LS 补偿成为新管线候选**。下一步建议（待用户确认）：D6 A1 恒等恢复、D7 R0–R3 短程臂，每项单独确认；D5 的 ridge 补偿检查点已具备。期间修复 3 个阻断性 bug（键名、两处设备不匹配），本地已改并同步。GPU 空闲、磁盘剩 62G。**D6（已授权，10-19 跑完）**：identity evaluate-before=54.7428（门禁通过）→ v2 配方 2ep 恢复后 AP=54.0710（−0.6718pp）→ 判据触发“恢复配方本身造成掉点，优先修配方”；剪枝掉点中相当部分来自配方本身。D7 R0–R3、D9、D5+短程恢复对比：未授权未运行。

- **2026-10-18（远端代码同步）**：以本机工作区为准同步远端正式仓库 `/home/ardeon/ComputerVision/PMDETR`。按 Git 清单取 211 个非忽略文件（约 2.62 MB）打包传输，文本统一为 LF；未传 `.git`、缓存、权重、实验结果等 ignored 内容，未提交、未暂存。同步前比对确认远端 11 个冲突路径（RLUpdate 标定/训练/评估、`ffn_routing.py`、两项测试）均为本机同特性的旧快照——服务器运行修复（`prepare_repo_paths` 导入引导、production Medium wrapper 深度迭代解包、autocast 稀疏写入 dtype 修复、压缩热启动）已全部在本机，其余差异是本机更新（`calibrate.py` batch_size≥1 放开、`calibrate_quality.py` 新增 `--resume`）。远端旧 `src/rfdetr/utilities/` 两个文件已删除；`util/decorators.py`、`util/training_progress.py`、encoder 模块、Spec/configs/scripts 已到位；远端独有 untracked 脚本（`run_medium_*` 等）保留。`git status` 验证通过。实验目录 `workspace/` 镜像未动。
- **2026-10-18（SSH 只读核验）**：`ardeonwork`（ArdeonLinx）上的正式 `PMDETR` 仓库在 `main`，比 `origin/main` ahead 1，工作区有 10 个已跟踪文件修改、10 个未跟踪文件，均未暂存；实验 `workspace/` 不是 Git worktree，仍引用 `rfdetr.utilities.decorators`，且缺少本地新增的 `util/training_progress.py`。续跑日志与 status 均于 02:35 完成；无 Python 训练进程，tmux 仅有 bash pane，GPU 0%/41 MiB。根分区 465G、已用 374G、可用 68G（85%）；正式仓库 2.4G，续跑目录 8.9G，镜像 5.1M。只读核验，未改远端。
- **2026-10-18（工具目录合并）**：`src/rfdetr/utilities/` 仅含 `decorators.py`，已并入 `src/rfdetr/util/`，更新 `main.py` 导入并移除空目录；扫描未发现其他旧路径引用。核对实际训练调用链后，默认训练循环接入公共 `TrainingProgress`，训练启动/每轮开始即时输出，持续显示 batch 进度、epoch ETA、当前 loss 和轮平均 loss 并 flush；`progress_bar=True` 分支也显示当前与平均 loss。实际调用 `train_one_epoch` 的两轮 CPU smoke 和 tqdm 分支 CPU smoke 均通过，未运行 GPU 训练。

- **2026-10-18（验收指标）**：新增 [Encoder 阶段验收指标与正式实验设计](Spec/Project/Encoder阶段验收指标_20261018.md)：冻结 ①参数量（≥19.5%）②covered MACs（≥20.0%）④稠密化等价门禁（权重精确 + 四输出 ≤1e-4）⑤NRMSE/cosine 诊断门限；**③ AP 下降取消硬性门限、只报告 ΔAP（绝对 + 相对未剪枝恢复对照）**，0.5 pp 保留为**最终验收指标**（交付阶段启用）。给出 A0–A5 / B0–B5 实验配置表与预期结果表。结构性结论（本机结构计算，无需权重）：原始 Encoder 22,097,664 参数 / 34.800 G covered MACs（MLP 52.9%、attention 46.0%）；当前 MLP 剪枝 −14.98% 参数、−12.35% MACs；两阶段 25% attention 预留下 uniform 分配只到 −19.41% MACs（不达 20%），MAC-aware 或 50% 切分可到 21–23%。③定位（参考，不判定）：当前最好 2.3309 pp，距最终 0.5 pp 差 1.83 pp；将来若在 20% 压缩下启用 0.5，需恢复比例 r≥92.6%（估算）。补充 §2.2 压缩上限：Stage 1 单阶段上限 16.04%/13.22%；两阶段设计边界 40.11%/47.74%；理论极限 85.54%/85.19%；建议当前压缩目标 ① 20%、② 22–23%。同步改动：`run_encoder_stage1/2.py` 支持 `max_absolute_ap_drop=null`（`quality_state=AP_REPORT_ONLY`）；`encoder_stage1.example.json` 与 Stage 2 示例/远端配置改为 `null`；README 指向最终 0.5 pp 指标并注明当前只报告；历史运行配置（v1 0.5、v2 1.5）保留原值。
- **2026-10-18（Stage 2 本地核验）**：修正 12 层测试配置的 `stage_names/out_features` 不一致；检查项现 13/13 PASS（含 strict checkpoint roundtrip 与端到端计时图像计数）。审查补正：V-RMS 半集统计改为先合并平方和再开方；Stage 2 恢复报告读取 Stage 2 摘要而非 Stage 1；`run-all` 复用 LUT/评分/分配/检查点前比对上下文与配置，单动作入口执行 Stage 2 配置校验；延迟脚本不再让预热消耗计时图像，端到端范围从数据读取至 CPU 预测，保留 batch 延迟并按图像计数统计 per-image P50/P95，示例/远端配置附 batch 1/16 测量段。远端模板改为每轮抽样 500 图 × 3 独立进程；仅抽样量与 Stage 1 实测对齐，旧结果的“解码后图像至 CPU 预测”不含本脚本的数据读取/预处理，端到端绝对数不可直接相减。校准仅接受实际支持的 `student_mode=eval`。本地 `py_compile`、Stage 1 状态原语（4/4 PASS）通过；缺少本地模型权重，Stage 1 真权重检查、完整 val2017 AP 与目标设备延迟未执行。Stage 2 恢复沿用 Stage 1 的 `TrainingProgress`，CPU 输出演示确认 `stage2/recovery` 的 epoch/batch、进度条、ETA、当前 loss、轮平均 loss 与 `flush=True`。不把 LUT 预测当成实测。
- **2026-10-18（v1/v2 对比）**：新增 [Stage 1 v1/v2 对比报告](实验结果/阶段1MLP剪枝_v1v2对比_20261018.md) 与[对比图](figures/stage1_v1_v2_20261018/stage1_v1_v2_comparison.png)（只整理远端已有产物，未跑 GPU）。核心结论：两组剪枝结构近似复制（269 轮、同删 3,309,776 参数、9/12 层到下限、逐层最多差 1 组、保留通道 Jaccard 0.854）；v2 最终 AP +0.1268 pp 来自稠密基座 +0.1499 pp，恢复增益 −0.0230 pp；20ep 续跑 AP −0.2345 pp（AP_S −1.17 pp）。当时 v2 延迟未测，后于本日完成，结果见本节；补充测得完整模型参数 33,687,458 → 30,377,682（−9.825%）。
- **2026-10-18**：核对远端训练状态（只读，未运行新实验）。20-epoch 续跑已于 10-18 02:35:06 全部结束（distill → evaluate-epochs → evaluate-after 均 completed），主机当前 GPU 空闲、无 python 训练进程、无待续跑命令；结果 AP 52.1774（-2.57 pp）低于 10-epoch 的 52.4119，见上节。同时发现远端代码镜像未同步 `training_progress`，故该轮日志无 per-batch 进度输出。
- **2026-10-17**：第二阶段（Attention 一次性 QK/V 剪枝）代码落地，未运行。入口 [run_encoder_stage2.py](scripts/run_encoder_stage2.py)，动作 `profile-attn-lut`（batch-16、12 层 × QK/V × 宽度 64→16 步 4 共 312 点 + 3 次基线，3 轮独立进程）→ `calibrate`（512 图 SNP+V-RMS+Taylor 双遍统计、半量稳定性 Spearman）→ `allocate`（精确 DP，objective/latency_only/sensitivity_only/uniform 四方案，预算=Stage 1 检查点 B_remaining）→ `densify`（QK 温度折叠 + masked/dense 等价门禁 + strict 重载）→ `evaluate-before/distill/evaluate-after/evaluate-epochs`（复用 Stage 1 恢复与评价，`STAGE2_FILES` 独立命名）。适配说明：VBMF 应用于 width×width 核 `Rq Rk^T`（其谱等于 tokens×tokens 注意力矩阵的非零谱；tokens 矩阵秩受限，论文全矩阵噪声模型在其上无定义）。配置 [encoder_stage2_attn.example.json](configs/encoder_stage2_attn.example.json) / [remote](configs/encoder_stage2_attn_remote.json)；延迟脚本 [measure_encoder_latency.py](scripts/measure_encoder_latency.py)（本地新写；远端 `measure_stage1_latency.py` 只读拉取因权限被拒）。实验 S0–S5 未执行，待用户确认与 20-epoch Stage 1 运行结果。
- **2026-10-15**：基于当前本地代码完成 Encoder 科研 Pipeline 图稿：[可编辑 PPT（主流程＋机制细节）](figures/encoder_pipeline_20261015/Encoder_Pruning_Pipeline_v2.pptx)、[主图 PNG](figures/encoder_pipeline_20261015/encoder_pipeline.png)、[机制图 PNG](figures/encoder_pipeline_20261015/encoder_mechanisms.png)，同目录提供 SVG。图中区分 LUT 可行性/停止控制与任务评分排序，呈现联合梯度、EMA、索引稠密化、四输出等实例前景蒸馏；标明新增强未实测及 Stage 2 完整流程待实现。本轮只生成图稿，未修改算法或运行实验；图稿已交付，实验下一步保持下节既有待确认状态。
- **2026-10-14**：第一阶段远端运行（同上结果）；代码审查修复 7 处（F1–F6 有效，F7 修错成上面 P1）；历史资料压缩归档；文档瘦身——`Encoder算法设计.md` 239→82 行、本文档精简、问题台账 / 交付要求 / 剪枝方法参考 / 旧执行 Spec 移入 `Spec/Archive/`（仅保存），README 换为项目级总览版。
- **2026-10-13**：第一阶段执行 Spec 冻结（正文见 `Spec/Archive/`（该执行 Spec 已由用户删除））；统一 JSON 入口 `run_encoder_stage1.py` 与 `check_encoder_stage1.py` 落地。
- **更早**：文档三件套整理、历史候选定义、旧实验结果——见 `Spec/Archive/` 与 [历史摘要](实验结果/历史资料摘要_截至20261012.md)，均不生成当前待办。

## 训练终端可视化（2026-10-15 本轮完成）

用户反馈训练终端看不到 epoch/batch/ETA/进度条/loss：原因是 `prune_stage1` 与 `distill_stage1` 内层循环只向 JSONL（`write_record`）和 `report()` 写文件，无任何终端输出。本轮修复：

- 新增公共组件 `src/rfdetr/util/training_progress.py`（纯 stdlib）：`TrainingProgress` 在每个 epoch 开始即时提示，按 batch/时间间隔输出 `epoch/epochs、batch/batches、20 格进度条、本轮 ETA、elapsed、当前 loss`，并在 epoch 结束输出各 loss 的 batch 均值；全部 `flush=True`。
- `scripts/run_encoder_stage1.py`：两个内层循环接入——剪枝段 `stage1/prune`（每 epoch `start_epoch`，每 batch `update`，窗口停止判定后仍先更新进度再 break，epoch 末 `finish_epoch`）；恢复段 `stage1/recovery`（同样接入，`finish_epoch` 在 checkpoint 保存前打印均值摘要）。仅改展示，不改优化器/loss/配置语义。
- 新增 Devin PostToolUse hook `.devin/hooks.v1.json` + `.devin/hooks/check_training_output.py`：在写入类工具执行后返回 `additionalContext`，要求检查新建/修改的训练脚本满足上述可视化要求；不做其他边界检查。
- `AGENTS.md` 新增「训练终端可视化」一节记录该要求与 hook 位置。
- 验证（已实际运行）：stdlib 离线 harness 验证 start/update 在 batch 1、10、末批输出，字段、进度条、`batch_mean_loss`（输入 2、4、3 → 3.0000）、每行 flush 计数均正确；mock `perf_counter` 验证按时间间隔触发；`py_compile` 三个文件通过；hook 子进程返回合法 `hookSpecificOutput.additionalContext`。未运行 GPU 实验；下一次训练将直接使用默认输出看到终端进度。

## 下一步

20261015 一轮已跑完：恢复 AP -2.33 pp 仍未达标，v2 恢复增强收益很小（+0.13 pp），epoch 6→10 的 AP 爬升已减速（51.95→52.25→52.41），0.75 延迟目标依旧不可达（LUT 0.92）。待用户决定改进指令 §U1–U5 的方向（延迟目标口径、评分口径、对照组/官方小模型比较、恢复配方是否继续加强）。

20261018 续跑到 20 epoch 已结束并评价：AP 52.1774（-2.57 pp），比 10-epoch 的 52.4119 低 0.23 pp，损失下降但 AP 不升；延长蒸馏不作为补回精度的方向，恢复配方/方法层面需按 §U1–U5 决策后再跑。远端当前无训练任务、GPU 空闲、无待续跑进程。

Stage 2 代码已通过本地 CPU 结构/配置/延迟计数检查，尚未在真权重与目标设备上验证。S0–S5 实验未执行：待用户确认实验队列和 Stage 1 起点。远端配置当前 `stage1_checkpoint` 仍指向 20-epoch `stage1_dense_recovered.pth`（52.1774）；若以 AP 优先，建议改用 `stage1_recovered_epoch_10.pth`（52.4119）并同步修改延迟配置中的 Stage 1 路径。batch-16 注意力 LUT 是 Encoder 设计口径（非 Decoder batch-1 规则），最终延迟配置同时报告 batch 1/16；部署目标口径须在 GPU 实验前确认。
