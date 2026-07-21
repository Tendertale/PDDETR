# TODO

## CCM 输入形式对照实验

- 目标：把“CCM 输入形式变化”作为单独变量做明确对照实验，验证其对 RL depth policy、精度、延迟和控制器开销的影响，禁止与其他架构改动混合。
- 对照组：当前 `flatten token -> CCM`
- 实验组：`projector P4 feature map -> CCM`
- 实现要求：在实验命令中使用 `&&` 串联，按同一环境、同一数据集、同一权重口径依次运行对照组与实验组，确保结果可直接比较。
- 对比指标：`mAP50`、`mAP50:95`、`latency_ms_mean`、`fps`、`controller_overhead_ms`、动作分布、复杂度分桶分布。
- 训练约束：除 CCM 输入形式外，其余训练配置保持一致，包括 `model size`、数据划分、reward 口径、depth candidates、随机种子、输出统计方式。
- 结果要求：分别记录收敛稳定性、最终动作分布、是否出现策略塌缩，以及“精度变化是否换来真实延迟收益”。
