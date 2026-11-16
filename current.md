# 当前任务

## 正在执行：2026-11-13 服务器完整训练与监控

- 服务器：`ssh ardeonwork`；复用干净工作目录 `/home/ardeon/ComputerVision/PMDETR-2Prune-Pi5`，分支 `2Prune-Pi5`，启动提交 `4c436d996529b028dd69d878101ec932f80a579b`。原 `/home/ardeon/ComputerVision/PMDETR` 有旧修改，已保留。
- 本机与服务器 `configs/decoder_pipeline_remote.json` 均已设置 `latency_tables[name=rpi5].required=false`，先完成服务器验证；12 步 dry-run 已通过。
- 2026-11-13 00:07:36（Asia/Shanghai）在 tmux `pmdetr_decoder_20261113` 启动完整 decoder pipeline，Python `/home/ardeon/miniconda3/envs/rfrdp/bin/python`。断开 SSH 不影响训练。
- 输出根 `/home/ardeon/ComputerVision/PMDETR_agent_runs/`：encoder `pipeline_v2_20261111`，decoder `decoder_v1_20261111`。decoder 下 `latest_run.log` 指向本次日志，`launch_pipeline.sh` 为启动脚本，进程退出后写 `last_exit_code.txt`；两侧 `pipeline_status.json` 为阶段状态依据。
- 阶段二附加要求：压缩恢复 checkpoint 生成后，先完成 `--only quality_table latency_table_server` 所对应的两步，再继续 Catalog → CCM → PPO → 评估选优。完整命令已顺序包含两步，不启动重复 GPU 作业。
- Watcher：用户同意使用当前可用的 `gpt-6-luna`（工具不支持 `gpt-6.1-luna`），只读、每半小时巡检；主智能体处理异常并按同一 pipeline 命令续跑。
- Stage 1 已核实结果：恢复训练于 2026-11-13 14:23:53 完成（10 epochs，约 11.94 小时），`stage1/ap_after.json` 完整 COCO val2017 5000 张评估：baseline AP 54.7428077793，candidate AP 53.2770248390，下降 1.4657829403 AP 点（0–100 标度）；此前补偿 AP 48.7470653715 → 50.8303273193。`latency_stage1/latency_summary.md` 实测 encoder mean ms/img：b16 2.897→2.604、b32 3.093→2.833、b64 3.092→2.808。以上非最终 X4。
- 最新进度（2026-11-14 03:47）：Stage 2 恢复训练于 03:43:54 完成（10 epochs，42081.6 秒）；`stage2/stage2_final_report.md` / `ap_after.json`：完整 val2017 X4 AP 51.9829608929，baseline 54.7428077793，下降 2.7598468864 AP 点；Stage 2 恢复前 AP 41.8376081180。`stage2_dense_recovered.pth` 已生成，当前 `latency_final` 自 03:45:48 运行中，尚无 FAILED。
- `stage2/stage2_allocation.json`：`latency_gate.status=PASS`，MEASURED 候选/Stage1 比 b16=0.9424139447、b32=0.9383330991、b64=0.9298394411，三档均更快；但 `allocation_status=TARGET_UNREACHABLE`，不能把门禁通过解读为达成 target ratio=0.75。最终完整延迟报告与 decoder 下游产物仍待生成。
- Encoder 全流程于 2026-11-14 04:39:37 完成。`pipeline_report.md`：最终 Encoder 相对source耗时比 b16=0.8434515049、b32=0.8397016279、b64=0.8034901454，target≤0.75 判定 `MISSED`；门禁 `PASS` 只表示相对Stage1更快。最终Encoder参数下降25.45%，X4 AP如上。报告已同步本机 `outputs/server_training_20261113/encoder/`；端到端 b32 耗时波动较大，不能将Encoder局部加速直接当作端到端加速。
- 2026-11-14 04:39:42 decoder `quality_table` 失败：RFDETRMediumConfig 不接受 `cuda:0`（literal仅cpu/cuda/mps）。已将decoder配置顶层及server延迟entry的device改为 `cuda`（本机/服务器同步），04:46:45 同tmux启动脚本续跑，Encoder已跳过，质量标定首Pair d1_q128 正常推进。原始失败状态及日志保留 `decoder_v1_20261111/failures/20261114_043942/`，本机也已同步 `outputs/server_training_20261113/failures/20261114_043942/`；本次活动日志 `run_20261114_044645.log`（latest_run.log已指向它）。
- 质量表于 05:08:36 完成（16 Pair×5000图），server延迟表于05:10:13完成（16 Pair）。随后Pi5缺表失败：本地配置曾恢复为required=true，05:16已重新改false并读取服务器JSON确认，续跑正确跳过。失败快照 `failures/20261114_051013/`。Catalog server 于05:16:55生成。
- CCM 于05:17:10失败：`load_dynamic_backbone_modules` 的压缩分支硬编码CPU导致输入cuda/权重cpu。已修 `RLUpdate/src/trained_modules.py` 保持检测器原设备；真实Stage2检查点全参数在CUDA、576×576 backbone前向有限检查通过。同修 `scripts/run_decoder_pipeline.py` 续跑跳过已满足步骤时清除旧failed/running标记（保留completed记录）；本机该脚本已有其他外部修改，未覆盖服务器其他内容，仅同步本次状态修复。失败快照 `failures/20261114_051710/`。
- 当前活动运行：05:19:22 同tmux续跑，`latest_run.log` → `run_20261114_051922.log`；`ccm_pretrain` 第1/50 epoch正常推进（7393 batch/epoch），loss有限；Pi5状态done_existing，前序Encoder/标定/Catalog均跳过。三次失败快照均已同步本机outputs。
- Decoder 最终验收报告尚未生成。最终需读取 CCM best checkpoint/val loss、PPO reward/tier/pair 与 CCM 载入证据、decoder selection/pipeline 报告；任何 FAILED 保留报错原文及状态片段。


## 本轮目标与项目状态

审查 7 项问题修复已完成（本机短规模验证，未做服务器正式实验），三次提交：
- `ebd7856`：PPO 质量奖励只用最终层任务损失；CCM 按 `hidden_channels` 缩放；奖励支持 `routing_overhead_ms`（`TierPPOConfig`/`--routing-overhead-ms`，测量用 `calibrate.measure_router_overhead_ms`）；动态路径去掉冗余展平与同步。
- `c920c6e`：多 batch 分配器按 batch 自适应加权，修复冲突 LUT 下的误判不可达；Stage 2 新增 `allocation.couple_qk_v` 与 `allocation.latency_gate`（PASS / FALLBACK_COUPLED / FALLBACK_STAGE1，记录在 `stage2_allocation.json`），远端配置已默认开启门禁；批大小 1 可剖析。
- `f6a8f2e`：Stage 1/2 稠密检查点可直接作为 `pretrain_weights` / `base_detector_pth`，或作为 `backbone_modules_pth`（校验 `source_checkpoint_path`）接入标定、TierPPO、评估、部署；`export_edge_onnx.py --split` 导出 `encoder.onnx` + `router.onnx` + `decoder_d{D}_q{Q}.onnx` + `split_manifest.json`，端侧用 `edge_runtime.SplitEdgeRuntime`（本机 ORT 与 PyTorch 动态路由 Pair 一致，logits 差 ≤3.4e-6）。

## 实现与训练续接要点

- 已有输出目录上续跑 Stage 2 时，新增的 `latency_gate`/`couple_qk_v` 配置会使分配产物配置比对失败，需换新目录。
- 本机 `.venv` 已装 `onnxruntime==1.31.1`、`onnx==1.23.2`（未写入依赖文件）。
- 已知遗留：`tests/deployment/test_manifest.py::test_manifest_validates_all_runtime_identity_fields` 在本轮前即失败（`batch_size` 未校验）。

### 下一步需求（已落码，待服务器执行）
- **CCM 预训练衔接已修正**：`run_ccm_pretrain` 现在要求 `model.backbone_modules_pth`，特征提取与 `lwdetr` 路由接缝逐行一致（flatten_token 取 `srcs[0]` token 视图 / projector_p4 取特征图），`hidden_channels` 传入 `build_existing_ccm`；产物补齐 `artifact_type`/`schema_version`/`ccm_variant`/`ccm_hidden_channels`/`complexity_input_source`/`base_detector_sha256`/`backbone_modules_path`，可被 `load_pretrained_ccm` 严格加载（另新增 `expected_input_source`/`expected_hidden_channels` 校验，TierPPO 已传入）。
- **TierPPO 每 epoch 落可部署 Router**：`routers/tier_router_epoch_{n}.pt`（`output_dir` 实际为 `<out>/rlupdate/<mode>/<size>/<时间戳>`）。
- **端到端编排**：`scripts/run_decoder_pipeline.py` + `configs/decoder_pipeline_remote.json`，一条命令串 encoder pipeline → 质量标定 → 延迟表（server 实测 + rpi5 外部表，required 缺失时停下打印生成命令）→ catalog（每个延迟表一份，hash 绑定压缩 ckpt）→ CCM 预训练（hidden=64）→ router overhead 实测 → TierPPO（20ep×2048 rollout，minibatch 64，margin 0.15，bypass 关）→ epoch{5,10,15,20}+training_best × 3 route × 各 catalog 确定性评估 → 按 AP 选优到 `selected/`。
- **服务器执行**：Encoder 换新目录 `pipeline_v2_20261111` 完整重跑（latency_gate 生效）；decoder 侧在 `decoder_v1_20261111`。命令：`python scripts/run_decoder_pipeline.py --config configs/decoder_pipeline_remote.json`；rpi5 表产出后放入 `decoder_v1_20261111/latency/latency_rpi5.json` 再重跑同命令即续。
- 本机验证：tier_config/tier_workflow/tier_evaluation/ccm_moe 测试过；预训练产物↔严格加载回环（合成工件）过；编排脚本 `--dry-run` 过。

## 按需读取实验与产物

- **历史实验、失效结论的来由与旧执行记录**：[完整归档](实验结果/归档/current_实验与历史记录_20261031.md)。先按日期/标题定位片段，不默认全文加载；
- **SSH服务器 目录**：  `/home/ardeon/ComputerVision/PMDETR_agent_runs/`。
        v2 在 `pipeline_v2_20261023/`，查 `pipeline_report.json`、`pipeline_status.json`、`latency_final/latency_report.json` 及 `stage1/`、`stage2/` 权重； 
- 需要续训或复测时，再核对实际代码、配置、起点权重与产物；旧 PID、GPU 空闲和磁盘余量不作为实时状态。
 

## 后续如何保持精简

- 完成一轮后，只留影响下一轮决策的信息，不连续追加工作流水账。
- 一轮实验后的最终 AP/延迟明细、消融矩阵放在对应实验产物或 `实验结果/`；本文只留结论、适用范围和证据入口。
- 默认上下文使用 `AGENTS.md`、本文和相关代码；上传代码包时省略 `实验结果/`、`outputs/`、`标定数据/`、`Spec/Archive/` 等数据与归档目录。涉及实验分析时，再补充指定报告或数据片段。
 
