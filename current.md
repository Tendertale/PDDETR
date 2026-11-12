# 当前任务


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
 