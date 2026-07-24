# PMDETR 文档索引

本目录只保留当前的设备标定 `(D,Q)` Pair 路径。训练、评估和部署都以
`ActionCatalog` 为唯一的 Pair 语义来源；不存在独立的深度或 Query 决策器。

| 文档 | 用途 |
|---|---|
| `Plan/device-catalog-tier-routing-design.md` | 方法、工件图、代码设计约束和论文口径 |
| `Plan/current.md` | 当前实施范围与非目标 |
| `Train/commands.md` | 服务器标定、训练、评估和本地 smoke 命令 |
| `Algorithm/ccm.md` | 保持既有架构的 CCM 接入边界 |
| `Metrics/targets.md` | 校准、训练、评估、部署的指标边界 |

任何新增实验或代码设计都必须先满足上述文档的 batch-size-one、工件身份校验
和固定 Pair 执行约束。
