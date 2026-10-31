# 当前任务

- 本轮（2026-10-28）完成剪枝 Encoder + 固定 Decoder RF-DETR 到 Raspberry Pi 5（aarch64、ONNX Runtime CPU EP）的部署链路搭建与远端验证。
新增 `src/rfdetr/deploy/edge_export.py`（位置编码烘焙、归一化折叠进 patch-embed Conv、uint8 NHWC 输入、opset 17 legacy 导出）与 `scripts/export_edge_onnx.py`；`deploy/rpi5/`（`edge_runtime.py` 纯 numpy/cv2/ORT 运行时、`bench_rpi.py`、`run_rpi.sh`、`requirements-rpi.txt`）；服务器脚本 `scripts/quantize_edge_int8.py`、`fp16_cast_diagnose.py`、`eval_edge_onnx_coco.py`、`package_rpi5_bundle.py`。全部执行在 `ardeonwork` 服务器（i7-14700，CPU only），运行根目录 `/home/ardeon/ComputerVision/PMDETR_agent_runs/edge_rpi5_20261028/`。7 个 FP32 ONNX 一致性门禁全部通过（top-100 匹配率 1.000）；完整 val2017 ORT-CPU AP：stage2@576 fp32=0.5324（PyTorch 基线 53.2436，PIL 对齐差距 ~0.003）、medium@576 fp32=0.5474（基线 54.7428）；8 个 INT8 QDQ 模型（256 图 Percentile、stride=16 分块校准）全部 ORT 可加载可推理，stage2@576 int8_full AP=0.5005、int8_encoder AP=0.5273。FP16 诊断：修复 occ 转换的 mixed-type Cast 边界后，ORT 优化图 Cast 766 个、Cast 占 kernel 时间 6.7%、延迟 212.0ms vs FP32 172.3ms（1.23×，CPU 上不可用）。bundle `rpi5_bundle.tar.gz`（1227.3 MB，16 模型 + 200 张 e2e 图片 + Pi 运行时）已在 x86 冒烟通过（consistency/forward/e2e_serial/e2e_pipelined/RSS 全模式）。下一步：树莓派可访问后由用户在 Pi 上执行 `run_rpi.sh` 实测；ORT aarch64 wheel 选定 onnxruntime==1.28.0（cp311–cp314 均有 wheel）。x86 4 线程 forward 参考（非 Pi 数值）：stage2@576 fp32 154.8 ms / int8_full 124.5 ms / int8_encoder 170.2 ms（只量化 Encoder 时 QDQ 开销大于收益），medium@576 fp32 174.5 ms，nano@384 fp32 72.6 ms。
- 续轮（2026-10-28 深夜）INT8 掉点归因与 int8_mixed 配方：固定 seed 20261028 的 1000 图 val2017 子集（`subset_val1000.json`）上跑 A–K 分组敏感性（Encoder/Projector/Decoder × skip-act-act × 校准方案）；Encoder 量化掉 2.0pp、Decoder 掉 0.34pp、Projector 仅掉 0.04pp → 按 ≤0.3pp 规则选定 **int8_mixed = 仅 Projector 组 + MinMax 校准 + act×act MatMul 排除**（识别 16 个激活×激活 MatMul：Encoder 12 + Decoder 4）。子集 AP：stage2@576 mixed 0.5258（FP32 0.5265，−0.07pp）；medium@576 0.5395 vs 0.5399；stage1@576 0.5253 vs 0.5272；stage2@384 0.4473 vs 0.4487；nano@384 0.4709 vs 0.4725。`bench_rpi.py` 新增四模式 e2e 对比（serial / shared4 / shared4_nospin / pinned31，墙钟 fps×轮数）；干净环境（taskset 0,2,4,6、空闲、~5GHz）下 stage2@576：fp32 serial 5.97fps、三种管道均 ~5.9、pinned31 4.77/3.53；int8_mixed serial 5.04/5.27、shared4_nospin 最优 5.71/5.81（约 +10%）、pinned31 4.84/3.64；预处理仅占 ~2%。注意：int8_mixed forward 反而慢于 fp32（只量化 8 个 Projector MatMul，QDQ 开销无收益，价值在模型体积与 AP 保持）。新 bundle `rpi5_bundle_v2.tar.gz`（1757.2 MB、21 模型、200 图）已生成并提取，x86 冒烟进行中。期间发现一次 serial r2 异常慢（~1011ms/图、两次独立运行同值）：隔离复测证明基准本身无该问题（3 轮稳定 6fps @5GHz），归因于共享服务器外部负载（一次确证与打包任务重叠）；`scaling_governor=powersave`、intel_pstate active。
- 续轮（2026-10-29 凌晨）**量化节点名 bug 修复与 int8_mixed v3**：lead 核查发现 `quantize_edge_int8.py` 的排除规则按 quant_pre_process **之前**的节点名计算，预处理后节点改名（`.../MatMul/MatMulAddFusion`）导致排除失效——旧 int8_encoder 实际 0 个权重量化（52.73 AP 无效）、旧 int8_full/G/E 泄漏量化 class_embed/bbox_embed/sampling_offsets 等头节点。修复：全部按名选择移到预处理后模型 + 量化后自动校验（按组统计权重量化数、排除节点必须全 FP32、所选组/role ≥1 量化，写入 quant_meta）+ 新增 `--encoder-roles qkv,o,fc1,fc2` 与 `--check` 普查模式。校验确认旧 B/C/D 干净复用（encoder 72、proj 8 量化；act×act MatMul ORT 本来就不量化，skip-act-act 对结果无影响）。修复后矩阵（1000 图子集）：E_dec_v2 0.5249（−0.16pp）、F 0.5252、G_v2 0.5035、H_v2 0.5038、I 0.5028、J 0.5045、K 0.5047（MinMax 最优）；role 臂 qkv 0.5253（−0.12）、o 0.5270（+0.05）、fc1 0.5227（−0.38）、fc2 0.5113（−1.52）。按 ≤0.3pp 规则选定 **int8_mixed v3 = Encoder(qkv,o) + Projector + Decoder 全组 + MinMax**：stage2@576 AP 0.5238（−0.27pp，一次通过）；其他模型 0.5376/0.5242/0.4456/0.4678（−0.23~−0.47pp）。修复后 int8_full 子集 AP 掉 1.3~3.0pp（medium_576 0.5161、stage2_576 0.5035）。v3 量化 90 节点（48 enc + 34 dec + 8 proj）、模型 ~61-78MB（比 int8_full 的 ~31-36MB 大、比 fp32 小 ~40%），但速度真实收益：stage2@576 forward 137.5ms vs fp32 162.3ms（3 次独立进程复测一致），e2e serial 6.90/7.04fps vs fp32 ~5.9。bundle `rpi5_bundle_v3.tar.gz`（1623.9MB、22 模型 = 7 fp32 + 7 int8_full修复版 + 7 int8_mixed_v3 + fp16diag，已删 int8_encoder 与旧 mixed）x86 冒烟通过。注意测量环境敏感性：fp32 forward 在不同时刻测得 157-185ms（turbo/热漂移），报告以同轮 3 次复测为准。TODO：接入 Decoder RL 动态路由（逐图 (D,Q) Pair：共享 Encoder 引擎 + 各固定 Pair Decoder ONNX，可参考 `origin/codex/deploy2` 分支中的 `forward_export_fixed_decoder`）。
- 本轮（2026-10-28/29）Windows↔Pi 5 直连链路已配通：Windows 以太网 2（Realtek USB GbE）= 192.168.50.1/24，Pi 5 eth0 = 192.168.50.2/24（`/etc/netplan/50-cloud-init.yaml` 改静态、dhcp4 off、无网关无 DNS；另写 `/etc/cloud/cloud.cfg.d/99-disable-network-config.cfg` 防 cloud-init 覆盖）。Pi 路由表仅 `192.168.50.0/24 dev eth0`，两侧均无默认网关/DNS，不影响各自上网；IPv6 link-local（`ubuntu@fe80::8aa2:9eff:fe1b:fb4f%48`）作为备用通道仍可用，双向 ping 与 SSH 均已验证。本机 `~/.ssh/config` 新增 `Host rpi5` → `ubuntu@192.168.50.2`（key 认证）。下一步：把 `rpi5_bundle.tar.gz` 传到 Pi 并在 Pi 上执行 `run_rpi.sh` 实测。
- 本轮（2026-10-27）完成 Encoder 剪枝原理与评分规则梳理（仅读代码，结果在对话中交付，未改代码、未跑实验）：覆盖 ViT 可剪单元（MLP 通道 / QK 对 / V-O 对）、多 batch LUT + 联合 DP 预算切分、Stage 1 NViT 评分→窗口 EMA→`score/延迟节省` 选组→掩码→判停、稠密化等价门禁、fc2 岭回归补偿、蒸馏恢复损失构成、X2 κ 重定预算、Stage 2 SNP/VBMF + V 残差评分 + Taylor 敏感度 + γ 二分 DP、QK 温度折叠与 O 投影 LS。下一步由用户决定是否落成图稿或定向诊断 LUT 与实测落差。随后按用户要求输出面向导师的剪枝原理 PPT 逐页文本（19 页，含上屏要点、图示建议、讲稿，仅对话交付）；下一步可按需生成 .pptx。
- 上一轮完成 2026-10-09 至 10-26 已运行 Encoder 实验的历史配置对比（仅整理既有输出）。

## 2026-10-25 Encoder Pipeline v2 远端执行

- **2026-10-27 结果**：正式 18/18 步已于 10-26 19:53 完成，进程退出。报告 `pipeline_report.md/json`、实测 `latency_final/latency_report.json` 均留在远端根目录。三个 batch 16/32/64 的最终 Encoder 延迟比为 0.8902/0.9085/0.9017，均未达到 0.75（`MISSED`）；X1/X2/X3/X4 AP 为 50.5198/52.9756/52.6257/53.2436，基线 54.7428；最终 Encoder 参数下降 19.16%、covered MACs 下降 16.26%。设计规划虽标记 `FEASIBLE`，其 floor 预测出现负延迟比例，且 Stage 2 预测达标但实测近乎没有额外加速，不可把 LUT 预测当硬件验证。下一步：待用户决定是否定向诊断 LUT/实际延迟落差，不自动扩展 GPU 实验。

- OOM 之前已完成的步骤（正式运行）：三个 batch 的 MLP / Attention LUT、预算规划（正式方案判定为 `FEASIBLE`，之前的 `TARGET_INFEASIBLE_BY_DESIGN` 只属于冒烟）、Stage 1 剪枝（16,000 步、80 轮，以 `STAGE1_PARAM_CAP_REACHED` 停止）、剪枝后评价（未恢复 AP 48.16）、fc2 补偿（AP 50.52，因更高而采用）。X2–X4 和正式延迟结论都还没有。恢复训练的 8×3 梯度累积约束已写入[管线 v2 计划](Spec/Project/Encoder剪枝管线v2计划_20261020.md) §4.3 和 C10。
- 17:01 恢复训练按用户确认调整为实际 batch=8、梯度累积=3（有效 batch≈24）；原 batch=16 在 Stage 1 恢复第 1 epoch 的 4240/7393 batch 因 CUDA OOM 退出，尚无恢复检查点。旧 `pipeline.log` 和失败状态/损失记录留存；配置仅改 `recovery` 两个字段并同步远端。断点续跑进程 PID 3585323，日志 `pipeline_resume_bs8x3.log`；前六步已跳过，当前从 Stage 1 恢复第 1 epoch 重训，后续 Stage 2 恢复也沿用 8×3。下一步检查首轮显存、进度和每轮产物，失败时先定位再续跑。
- 冒烟先后在 `plan_budget`（Attention LUT 缺少 `execution=eager`）和 `stage1_prune` 稠密化校验（误将 Stage 1 配额目标与全流程 0.75 比较）受阻；两处最小修复已同步远端，复用原 LUT，真实冒烟检查点校验通过。
- 冒烟重跑后 14/14 步完成，进程退出。冒烟预算标记 `TARGET_INFEASIBLE_BY_DESIGN`；冒烟未训练，不能将 X3 AP 或 batch 2/4 延迟视为正式结果。
- 正式全流程已在远端后台启动（PID 2973182）；根目录 `/home/ardeon/ComputerVision/PMDETR_agent_runs/pipeline_v2_20261023/`，日志 `pipeline.log`、状态 `pipeline_status.json`，冒烟产物独立放在 `smoke/`。下一步：监控进程、GPU、磁盘与步骤状态；失败时修复并断点续跑；完成后核对 batch 16/32/64 延迟、X1–X4 AP、参数、MACs 和目标判定。
- 本地回归 3 项通过；已检查实际训练进度调用链，冒烟日志及无需 GPU 的输出演示均可见 epoch/batch、进度条、ETA、当前 loss、轮平均 loss，且及时 flush。原始日志、权重、预测留在远端。

更新：2026-10-23（Asia/Shanghai）。本文同时记录历史状态与下一步，不再维护独立台账或执行 Spec。

## 目标与状态

Encoder 剪枝是一条连续流程：步骤 1（MLP 迭代剪枝 → 稠密化 → 蒸馏恢复）**已实现并已运行**，但精度与延迟均未达标；步骤 2（在步骤 1 的恢复稠密权重上进行 Attention 一次性 QK/V 剪枝：SNP/VBMF 评分、宽度 LUT、精确 DP 预算分配、稠密化、恢复与评价）**代码已实现，未运行**。步骤 2 不是独立研究线，也不脱离步骤 1 单独验收。当前主线是按[Stage1改进指令](Spec/Project/Stage1改进指令_20261014.md)修正方法、代码与文档；该文件是改进依据，§1 问题表是对现状的证明。算法与配置见[Encoder算法设计](Spec/Archive/Encoder算法设计.md)；项目级总览见 [README](README.md)。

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

与 20261014 的 10-epoch 恢复模型 Encoder 前向 3.923252 ms 相比，本次 20-epoch v2 为 3.897916 ms，仅快 0.025336 ms（0.65%），确实不明显。两版剪枝结构基本相同，蒸馏继续训练只更新权重、不改变通道宽度和计算图，因此本来就不预期产生明显额外加速；且两次测量流程不同，本次没有同轮原始模型基线，0.65% 不能视为已证实的性能提升。

纯前向边界每轮按两种模型顺序各测 100 次 batch，故每轮 200 个计时样本；端到端边界每轮对同一组 500 图各跑两遍，故每轮 1,000 个计时样本。三轮样本数按实测计时记录汇总，不代表不同图像数。端到端边界包含数据读取和预处理，与 20261014 报告中不含这部分的“解码后图像至 CPU 预测”口径不同，不直接比较绝对值。

远端配置：`latency_500x3_20261018_config.json`；报告：`latency_500x3_20261018/latency_summary.md`、`latency_report.json`；原始分轮统计与日志保留在同一实验目录：`/home/ardeon/ComputerVision/PMDETR_agent_runs/stage1_mlp_v2_trainmode_20261014/latency_500x3_20261018`。实验退出码 0，GPU 已空闲。

## 20261018 CPU Encoder 延迟消融

远端 Intel Core i7-14700，PyTorch CPU 单线程、FP32、batch 1；同一组 500 张 val2017 图像 ID 在三轮独立进程中复用，每模型每轮预热 50 次并计时 500 次。只计 Encoder 前向，不含预处理、Projector、Decoder 或后处理。Nano 使用原生 384 输入；Medium 与两种蒸馏模型均为 576。

| 模型 | 分辨率 | Encoder 参数 | mean ms/img | P50 | P95 |
|---|---:|---:|---:|---:|---:|
| RF-DETR Nano | 384 | 21,821,184 | 194.121 | 193.971 | 195.593 |
| RF-DETR Medium | 576 | 22,097,664 | 492.617 | 492.536 | 494.691 |
| Medium v1 蒸馏（10 epoch） | 576 | 18,787,888 | 433.775 | 433.672 | 435.786 |
| Medium v2 蒸馏（20 epoch） | 576 | 18,787,888 | 433.774 | 433.671 | 435.850 |

在同为 576 输入的配对比较中，MLP 剪枝将 Encoder 参数减少 14.98%；v1、v2 相对未剪枝 Medium 的平均延迟都下降约 58.84 ms（11.95%）。两种蒸馏权重的延迟均值只差约 0.0014 ms，没有观察到有意义的额外差异。Nano 使用 384 原生分辨率，只作为参考，不能据此与 Medium 做同分辨率速度归因。

报告与分轮原始记录留在服务器：`/home/ardeon/ComputerVision/PMDETR_agent_runs/cpu_encoder_ablation_20261018/results/cpu_encoder_latency_summary.md`、`cpu_encoder_latency_report.json`、`round_1.json` 至 `round_3.json`；测量脚本和配置位于实验目录根下。三轮均完成，CPU 任务已退出，GPU 未参与。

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

- **2026-10-23（Encoder 诊断 P2 完成：D7 四臂 + D5+短恢复 + D9 dry-run，已授权）**：远端 17:01–23:36 串行全部 completed。D7@2ep（同一 v2 未恢复起点）：R0=52.05、R1(layer_decay=1.0)=48.30(−3.75)、R2(component_decay=1.0)=51.73(−0.32)、**R3(output_kd)=52.48(+0.44，唯一正向，达 ≥+0.15pp 判据→候选，需第二 seed)**；R1/R2 证明层深/组件衰减有保护作用不可移除。D5+（ridge_local 起点走 R0 配方）：eval-before=51.955 复现起点、ep1=51.64、**ep2=52.45**（≈R3、较 R0@2ep +0.40，与 D6"配方初期伤模型"一致先降后升）；LS 补偿抬起点策略成立，可与 R3 配方组合。D9 dry-run（LUT→calibrate→allocate 全 completed）：objective 方案用 1,108,104/1,109,757 预算，预测 encoder forward **30.604ms、ratio 0.6836**（相对 stage1 起点再降 ~31.6%，covered-MACs 估降 9.2%；`DESIGN_PREDICTION_NOT_FINAL_MEASUREMENT`）。R0@2ep=52.05 已接近 v2@10ep=52.41，恢复收益集中前 2 epoch。报告：[Encoder诊断_20261019.md](实验结果/Encoder诊断_20261019.md)；产物 `diag_20261019/D7_R{0..3}/`、`D5_ridge_2ep/`、`D9_stage2_dryrun/`。待用户决定：R3 第二 seed 确认、"剪枝→LS补偿→R3 短恢复"新管线、Stage 2 是否开跑。
- **2026-10-23（Stage 1 六项核心功能核对与边界修复）**：按用户要求在锁定的 6 类文件范围（`encoder_iterative.py`、`encoder_scores.py`、`encoder_pruning.py`、`run_encoder_stage1.py`、`check_encoder_stage1.py`、`configs/encoder_stage1*.json`）内核对 MLP 宽度 LUT 延迟预测、窗口 NViT 均值与 EMA 更新、按 EMA 删组与 LUT 判停、最小宽度与 QK/V 预留限制（`TARGET_UNREACHABLE*`）、训练期 `fc1`/`bias`/`fc2` 与 AdamW 状态掩码及阶段末稠密裁切、统一 JSON 入口与本地结构检查脚本，确认 6 项功能均已实现；排查并修复 7 处细节/边界问题（`check_encoder_stage1.py` 调用 `_compare_masked_and_dense` 漏传 `plan`、`apply_group_mask` 扣除预算前增加 `block` 范围校验、`legal_groups` 每层只保留 `offset=0` 最低分组、`_training_metadata` 补齐 `evidence_type`、`TARGET_UNREACHABLE` 且不稠密化时报告状态并以退出码 2 结束、`distill_stage1` 尾部残余梯度缩放覆盖全部可训练参数、新增 `controller_mask_and_stop` 本地原语自检）。本地 `.venv` 下 `check_encoder_stage1.py` 对 `example` / `remote_10ep` / `remote_v2_10ep` 配置均验证通过，未运行远端训练。
- **2026-10-19（Encoder 诊断 P1：D1–D5）**：按[技术设计](Spec/Project/Encoder诊断修复技术设计_20261019.md)完成 P0（新增 `encoder_diagnostics.py`/`run_encoder_diagnostics.py`、`run_encoder_stage1.py` 加 D7 `output_kd` 与 D8 续训语义、6 个配置；真实权重 CPU smoke 通过）与 P1（远端 6 动作串行，22:04–23:12 全部 completed）。报告：[Encoder诊断_20261019.md](实验结果/Encoder诊断_20261019.md)；远端 `diag_20261019/`。关键数值：D1 gemm 比例 0.928–0.932 ≫ 0.766（GEMM tile 量化，graph 0.931–0.936 未达 0.8765 MACs 比例）；D2 误差不以均值偏移为主（mean_fraction≈0.12），block 11 growth 占总增长 52–57%（窗口注意力、宽度 1152、输出即 tap3）；D3 各段 reverse ΔAP 20.6–31.0%、S2 略大，损伤不集中；D4 C0(given)=43.08、C1 random=24.20、C2 magnitude=21.50、C3 wanda=37.53——Taylor 选通道显著有效（+5.55pp），剪枝期训练贡献 +6.61pp；D5 ridge_local=51.96、ridge_teacher=51.53（较 C0 +8.87/+8.45，ridge_local 距 v2_ep10 仅 0.46pp）→ **一次性剪枝+LS 补偿成为新管线候选**。下一步建议（待用户确认）：D6 A1 恒等恢复、D7 R0–R3 短程臂，每项单独确认；D5 的 ridge 补偿检查点已具备。期间修复 3 个阻断性 bug（键名、两处设备不匹配），本地已改并同步。GPU 空闲、磁盘剩 62G。

- **2026-10-19（Encoder 诊断 P1：D1–D5 远端已完成）**：报告 [Encoder诊断_20261019](实验结果/Encoder诊断_20261019.md)；产物 `diag_20261019/`（远端）。同步 10 个代码/配置文件并修复 3 处阻断性 bug（summary 键名、wanda/RidgeStats 设备不匹配）后 6 动作全部 completed。关键数值：D1 gemm 时间比例 0.929–0.932 ≫0.766（判据触发：宽度变化后 GEMM 效率下降/tile 量化），graph 比例 0.931–0.936 未达 ≤0.92（未触发）；D2 未恢复模型 mean_fraction≈0.12 <0.5（未触发）、block 11 growth 占总增长 52–57%（触发：宽度 1152、窗口注意力、即 tap 3）、fg/bg 1.19–1.44 <1.5（未触发）；D3 各段 reverse ΔAP 0.75–1.10 pp，最大 S2 占比 ~30% <50%（未触发，损伤不集中）；D4 C0 43.08 vs C1/C2/C3 = 24.20/21.50/37.53，C0−max=+5.55 pp（未触发"Taylor 无效"，即 Taylor 选通道显著有效），剪枝期训练增益 49.69−43.08=6.61 pp；D5 ridge_local AP 51.955（+8.87 vs C0）、ridge_teacher 51.533（+8.45）均 ≥1.0（触发：一次性剪枝+LS 补偿可作新管线候选，ridge_local 距 v2_ep10 仅 0.46 pp）。下一步建议按 §8：做 ridge_local 补偿模型的短程恢复对比（D7 口径），D6/D7/D9 均待用户确认。GPU 已空闲。→ 同日补跑 D6（已授权）：identity evaluate-before AP=54.7428 精确复现基线（加载链路正确），v2 配方 2-epoch 蒸馏后 AP=54.0710，掉点 0.6718 pp ≥0.3 → 判据触发"恢复配方本身造成掉点，优先修配方"。训练 14:35→16:44（14,786 步，TrainingProgress 全程输出正常）。D7/D9 与 D5+短恢复仍待确认。
- **2026-10-18（工具目录合并）**：`src/rfdetr/utilities/` 仅含 `decorators.py`，已并入 `src/rfdetr/util/`，更新 `main.py` 导入并移除空目录；扫描未发现其他旧路径引用。核对实际训练调用链后，默认训练循环接入公共 `TrainingProgress`，训练启动/每轮开始即时输出，持续显示 batch 进度、epoch ETA、当前 loss 和轮平均 loss 并 flush；`progress_bar=True` 分支也显示当前与平均 loss。实际调用 `train_one_epoch` 的两轮 CPU smoke 和 tqdm 分支 CPU smoke 均通过，未运行 GPU 训练。

- **2026-10-18（验收指标）**：新增 [Encoder 阶段验收指标与正式实验设计](Spec/Project/Encoder阶段验收指标_20261018.md)：冻结 ①参数量（≥19.5%）②covered MACs（≥20.0%）③AP 下降（≤0.5 pp，绝对 + 相对未剪枝恢复对照）④稠密化等价门禁（权重精确 + 四输出 ≤1e-4）⑤NRMSE/cosine 诊断门限；给出 A0–A5 / B0–B5 实验配置表与预期结果表。结构性结论（本机结构计算，无需权重）：原始 Encoder 22,097,664 参数 / 34.800 G covered MACs（MLP 52.9%、attention 46.0%）；当前 MLP 剪枝 −14.98% 参数、−12.35% MACs；两阶段 25% attention 预留下 uniform 分配只到 −19.41% MACs（不达 20%），MAC-aware 或 50% 切分可到 21–23%。③可行性算术：当前 D=5.05 pp、r=0.539，要 ≤0.5 pp 需 D≤1.08 或 r≥90%，当前证据预计不达，需用户决定是否保留 0.5 门限。
- **2026-10-18（v1/v2 对比）**：新增 [Stage 1 v1/v2 对比报告](实验结果/阶段1MLP剪枝_v1v2对比_20261018.md) 与[对比图](figures/stage1_v1_v2_20261018/stage1_v1_v2_comparison.png)（只整理远端已有产物，未跑 GPU）。核心结论：两组剪枝结构近似复制（269 轮、同删 3,309,776 参数、9/12 层到下限、逐层最多差 1 组、保留通道 Jaccard 0.854）；v2 最终 AP +0.1268 pp 来自稠密基座 +0.1499 pp，恢复增益 −0.0230 pp；20ep 续跑 AP −0.2345 pp（AP_S −1.17 pp）。当时 v2 延迟未测，后于本日完成，结果见本节；补充测得完整模型参数 33,687,458 → 30,377,682（−9.825%）。
- **2026-10-18**：核对远端训练状态（只读，未运行新实验）。20-epoch 续跑已于 10-18 02:35:06 全部结束（distill → evaluate-epochs → evaluate-after 均 completed），结果 AP 52.1774（-2.57 pp）低于 10-epoch 的 52.4119
- **2026-10-17**：第二阶段（Attention 一次性 QK/V 剪枝）代码落地，未运行。入口 [run_encoder_stage2.py](scripts/run_encoder_stage2.py)，动作 `profile-attn-lut`（batch-16、12 层 × QK/V × 宽度 64→16 步 4 共 312 点 + 3 次基线，3 轮独立进程）→ `calibrate`（512 图 SNP+V-RMS+Taylor 双遍统计、半量稳定性 Spearman）→ `allocate`（精确 DP，objective/latency_only/sensitivity_only/uniform 四方案，预算=Stage 1 检查点 B_remaining）→ `densify`（QK 温度折叠 + masked/dense 等价门禁 + strict 重载）→ `evaluate-before/distill/evaluate-after/evaluate-epochs`（复用 Stage 1 恢复与评价，`STAGE2_FILES` 独立命名）。适配说明：VBMF 应用于 width×width 核 `Rq Rk^T`（其谱等于 tokens×tokens 注意力矩阵的非零谱；tokens 矩阵秩受限，论文全矩阵噪声模型在其上无定义）。配置 [encoder_stage2_attn.example.json](configs/encoder_stage2_attn.example.json) / [remote](configs/encoder_stage2_attn_remote.json)；延迟脚本 [measure_encoder_latency.py](scripts/measure_encoder_latency.py)（本地新写；远端 `measure_stage1_latency.py` 只读拉取因权限被拒）。实验 S0–S5 未执行，待用户确认与 20-epoch Stage 1 运行结果。
- **2026-10-15**：基于当前本地代码完成 Encoder 科研 Pipeline 图稿：[可编辑 PPT（主流程＋机制细节）](figures/encoder_pipeline_20261015/Encoder_Pruning_Pipeline_v2.pptx)、[主图 PNG](figures/encoder_pipeline_20261015/encoder_pipeline.png)、[机制图 PNG](figures/encoder_pipeline_20261015/encoder_mechanisms.png)，同目录提供 SVG。图中区分 LUT 可行性/停止控制与任务评分排序，呈现联合梯度、EMA、索引稠密化、四输出等实例前景蒸馏；标明新增强未实测及 Stage 2 完整流程待实现。本轮只生成图稿，未修改算法或运行实验；图稿已交付，实验下一步保持下节既有待确认状态。
- **2026-10-14**：第一阶段远端运行（同上结果）；代码审查修复 7 处（F1–F6 有效，F7 修错成上面 P1）；历史资料压缩归档；文档瘦身——`Encoder算法设计.md` 239→82 行、本文档精简、问题台账 / 交付要求 / 剪枝方法参考 / 旧执行 Spec 移入 `Spec/Archive/`（仅保存），README 换为项目级总览版。
- **2026-10-13**：第一阶段执行 Spec 冻结（正文见 `Spec/Archive/`（该执行 Spec 已由用户删除））；统一 JSON 入口 `run_encoder_stage1.py` 与 `check_encoder_stage1.py` 落地。
- **更早**：文档三件套整理、历史候选定义、旧实验结果——见 `Spec/Archive/` 与 [历史摘要](实验结果/历史资料摘要_截至20261012.md)，均不生成当前待办。

## MLflow 进度监控接入（2026-10-23）

- 新增 opt-in `src/rfdetr/util/experiment_tracking.py`：默认不导入 MLflow、不产生网络请求；新进程设置 `MLFLOW_TRACKING_URI` 后，为 Stage 1/2、诊断、探索脚本和 `Model.train()` 创建 run，记录配置参数、阶段状态、batch/epoch、ETA、当前与轮平均 loss。保留现有终端输出，不启用 AutoML，也不上传权重或原始数据。
- 实测本地 SQLite smoke（MLflow 3.17.2，独立临时 store）：CPU 两 batch 示例生成并完成 run，查询确认参数、batch/epoch、当前/轮平均 loss 和阶段指标均存在；训练进度仍按原格式即时输出。另以 CPU toy loop 实际调用 `train_one_epoch`，普通和 tqdm 两个分支均通过，未运行 GPU。
- 当前项目 `.venv` 尚未安装 MLflow。实际训练环境需先安装 `mlflow` 并设置 `MLFLOW_TRACKING_URI` 才会启用；本轮未启动 Tracking Server，也未连接、重启或改动正在运行的实验。已启动的进程不会追溯写入 MLflow。

## 下一步：搭建 Encoder 剪枝管线 v2（2026-10-23 定）

目标只是把整条 pipeline 搭好并跑通一次，不再做边界探索或二次确认实验。设计依据 [管线 v2 计划](Spec/Project/Encoder剪枝管线v2计划_20261020.md)，按 P2 结论做以下调整：

- **恢复配方**：E4/E6 直接用 R3（v2 配方 + `output_kd`，即 `encoder_stage1_R3_2ep_remote.json` 的 recovery 段，epochs 改 10）。取消计划中的 G1/G2 配方门禁和 R3 第二 seed。
- **LS 补偿位置**：Stage 1 只在稠密化之后做一次逐层顺序 `ridge_local`（D5 已验证：C0 +8.87 pp；D5+ 2ep 后 52.45）。计划中的逐轮 LS 本轮不实现。Stage 2 保留 O 投影 LS。
- **Stage 2 宽度下限 32**：D9 dry-run 用的是下限 16，所以它预测的 0.684 不能直接沿用。

任务（按依赖顺序；T1–T6 是本地代码，T7 是远端运行，需授权）：

| # | 任务 | 文件 | 完成标准 |
|---|---|---|---|
| T1 | 多 batch LUT：MLP LUT（1536→768，步长 64）与 Attention LUT（64→32，步长 4）按 b16/32/64 分别剖析、分别落盘；新增 `MultiBatchLUT`（context 一致性校验、`ratios`/`max_ratio`） | `run_encoder_stage1.py`（`profile_lut`/worker/`_load_lut`）、`run_encoder_stage2.py`（`profile_attn_lut`/worker）、新增 `encoder_budget_allocator.py` | 生成 `mlp_width_lut_b{B}.json`、`attention_width_lut_b{B}.json` |
| T2 | 分配器 `plan-budget`：联合 DP 做可行性检查和两阶段切分（T=0.75、参数 ≤25.5%）→ `pipeline_budget.json`；`rebudget_stage2`：用 X2 实测延迟算 κ 和剩余预算 | `encoder_budget_allocator.py`、`run_encoder_stage1.py` 新动作 | 输出 Stage 1 配额（各 batch 的延迟比例和参数）与 Stage 2 剩余预算 |
| T3 | Stage 1 v2：按 `score / 延迟节省` 选组，`stop_state_v2` 读配额，粒度 64、下限 768；稠密化后做逐层 `ridge_local`（复用 `encoder_diagnostics.accumulate_mlp_stats/solve_ridge`，逐层 λ 取 D5 实测值） | `encoder_iterative.py`、`run_encoder_stage1.py`（`_validate_config` 的 v2 分支、`prune_stage1`、`densify_stage1`） | 由 `pipeline_version: 2` 开启；旧配置行为不变 |
| T4 | Stage 2 v2：`latency_constrained` 分配（对 γ 二分）、预算来源 `pipeline_rebudget`、QK/V 下限 32、稠密化门禁通过后做 O 投影 LS | `encoder_attention_budget.py`、`encoder_diagnostics.py`（`refit_o_proj`）、`run_encoder_stage2.py` | 同上 |
| T5 | 统一入口 `run_encoder_pipeline.py`：E0 LUT → E1 plan-budget → E3 剪枝+稠密化+LS → X1 评价/测速 → E4 R3 恢复 10ep → X2 评价/测速/κ → E5 Attention LUT+calibrate+allocate+densify+O-LS → X3 → E6 R3 微调 10ep → X4；按产物断点续跑，每个出口写 `pipeline_status.json` | 新增脚本；`measure_encoder_latency.py` 增加相对 source 的比例输出 | 一条命令、一个配置跑完全程 |
| T6 | 配置与检查：`configs/encoder_pipeline_v2_remote.json` 单文件；check 脚本接受新键；本地 CPU 极小规模走一遍入口（每个动作只确认能执行） | `configs/`、`check_encoder_stage1/2.py` | 本地入口能从 E0 走到 X4，不报错 |
| T7 | 远端：同步代码到 `/home/ardeon/ComputerVision/PMDETR`，按 T5 入口执行 E0–X4 | — | 需授权；任一硬门禁（计划 §5 的 C1、C2、C4–C9）失败即停 |

T7 跑完后，X1–X4 的 AP、实测延迟（b16/32/64）、参数、MACs 写入 `实验结果/Encoder管线v2_<日期>.md`，并在此处记录。

**进度（2026-10-23）**：T1–T6 已实现并提交到分支 `encoder-pipeline-v2`（PR #4）。分配器的执行方案改为"参数上限内延迟最低"（floor plan），因为最省参数的方案可能把 MLP 配额压到 0。相关代码已同步到远端正式仓库。远端 `--smoke` 已后台启动，日志 `PMDETR_agent_runs/pipeline_v2_20261023/smoke.log`，结果未核对。T7 正式运行交由其他 agent 执行，命令：`cd /home/ardeon/ComputerVision/PMDETR && /home/ardeon/miniconda3/envs/rfrdp/bin/python -u scripts/run_encoder_pipeline.py --config configs/encoder_pipeline_v2_remote.json`。

### P2 结论（已并入上表，保留作参考）

P2 已出结论（详见[诊断报告](实验结果/Encoder诊断_20261019.md)）：

1. **恢复配方**：R3 `output_kd` 是唯一正向改动（+0.44pp @2ep），按判据需第二 seed 确认后才能采纳为新默认；层深/组件衰减应保留（R1/R2 均为负）。
2. **管线选择**：`剪枝→LS补偿→短恢复` 已验证（51.96→52.45@2ep）；可尝试 ridge_local 起点 + R3 配方组合（两机制独立，潜在叠加）。
3. **Stage 2**：D9 设计预测 encoder 再降 ~31.6%（30.6ms、ratio 0.684）；是否开跑取决先定恢复配方与起点权重（v2 ep20 vs 新管线产物）。
4. 远端 GPU 空闲，无待跑任务；任何远端实验需单独授权。

历史待决参考：改进指令 §U1–U5 的方向决策仍开放（延迟目标口径、评分口径、恢复配方加强）；20261018 结论"延长蒸馏不补精度"已被 P2 数据再次印证（R0@2ep 52.05 ≈ v2@10ep 52.41）。
