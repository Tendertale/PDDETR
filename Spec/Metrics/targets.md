# 质量、延迟与报告口径

所有结果必须绑定检测器、精度、输入分辨率、batch size、运行时和 Catalog hash。
任何 hash 或 Pair 网格不一致都不能 join、训练、评估或部署。

| 阶段 | 质量证据 | 延迟证据 | 禁止项 |
|---|---|---|---|
| 服务器 QualityTable | COCO val 的 AP、AP50、AP75 | 无 | 设备延迟替代质量指标 |
| 设备 LatencyTable | 无 | 固定 Pair 前向的 P50、P95、FPS | 策略/控制器开销混入 Pair 延迟 |
| TierPPO | 选中 Pair 相对 tier-3 参考 Pair 的 criterion loss | Catalog P50 | 检测器梯度、墙钟奖励 |
| 确定性评估 | COCO AP、AP50、AP75 | 单独实测端到端 P50、P95、FPS | target 条件路由、训练对象 |
| 部署 | 不使用标注 | 目标设备的运行时测量 | Critic、奖励、优化器、rollout |

评估报告应同时给出实测端到端延迟与按 Pair 分布加权的 Catalog P50；后者仅是
诊断量，不得作为实测延迟替代品。比较固定参考 Pair、最快可行 Pair、平衡 Pair、
随机 tier、CCM 规则映射和 TierPPO 时，必须采用同一检测器工件和相同评估协议。

量化未在本轮实现。若将来引入量化，`precision` 和
`quantization_profile_hash` 必须变化，并重新生成两张标定表和 ActionCatalog。
