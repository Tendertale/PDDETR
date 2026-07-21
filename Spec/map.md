# VibeRDP 项目结构索引

> 标注了每个文件的作用和是否需要 AI 读取。
> 标记 `[跳过]` = 无需读取（输出文件/历史日志/第三方代码）
> 标记 `[参考]` = 仅在特定任务时读取
> 标记 `[核心]` = 必须读取

---

## 项目树

```
VibeRDP/
├── AGENTS.md                          [核心] 项目级 Agent 约束
├── TODO.md                            [参考] 待办清单
├── update.md                          [核心] RLUpdate 模块化整理与持续实验管线计划
├── deploy.md                          [参考] 部署文档
├── pyproject.toml                     [参考] 项目依赖配置
│
├── Spec/                              [核心] AI 工作指引目录
│   ├── map.md                         ← 本文件
│   ├── History/
│   │   ├── codex_sessions_index.md    [参考] Codex 历史会话与项目语境索引
│   │   └── onnx.md                    [参考] 已废弃的 ONNX 量化部署约束
│   ├── Train/
│   │   └── commands.md                [核心] 全部训练/eval/校准命令
│   ├── Algorithm/
│   │   ├── reward.md                  [核心] Reward 公式与演进
│   │   ├── ccm.md                     [核心] CCM 复杂模块设计
│   │   ├── network.md                 [核心] 算法在网络中的生效位置
│   │   ├── deploy-depth-distillation.md [核心] RL 搜索到部署态 depth 蒸馏控制器方案
│   │   └── depth-policy-overhead.md   [核心] depth 策略开销实验与架构裁剪结论
│   ├── Metrics/
│   │   └── targets.md                 [核心] 速度+精度目标指标
│   └── Plan/
│       └── current.md                 [核心] 最新执行计划
│
├── RLUpdate/                          [核心] RL 训练框架
│   ├── src/
│   │   ├── action_spaces.py           [核心] Depth/Query 动作空间定义
│   │   ├── agents.py                  [核心] PPO Agent (Depth+Query+Controller)
│   │   ├── calibrate.py              [参考] 旧 raw/real 延迟实验工具
│   │   ├── refer_cali.py             [核心] 统一 eval P50 延迟标定入口
│   │   ├── calibrate_quality.py      [核心] 全量 (depth, query) COCO bbox 精度标定
│   │   ├── prune_action_space.py     [核心] 精度/延迟标定驱动的 POMT 动作筛选
│   │   ├── action_space_manifest.py  [核心] PRUNE 动作空间工件读写与校验
│   │   ├── checkpoint_adapter.py     [参考] Checkpoint 加载适配
│   │   ├── complexity.py             [核心] CCM 复杂度模块实现
│   │   ├── config.py                 [参考] 旧版配置（不推荐）
│   │   ├── eval.py                   [核心] COCO mAP 评估 + 速度 benchmark
│   │   ├── deploy_eval.py            [核心] 部署态 LightCCM + 小 controller 对比评估
│   │   ├── modeling.py               [核心] 模型 wrapper 构建
│   │   ├── deploy_checkpoint.py      [核心] 部署态 depth controller checkpoint 装配
│   │   ├── deploy_depth_controller.py [核心] 部署态小 controller 与 margin fallback
│   │   ├── ppo.py                    [核心] PPO clipped loss + GAE
│   │   ├── profiles.py              [跳过] 废弃
│   │   ├── quantize.py              [核心] 量化工具
│   │   ├── reward.py                 [核心] Reward 函数 + 复杂度公式
│   │   ├── rollout.py                [核心] PPOTransition 数据结构
│   │   ├── runtime_masks.py          [核心] Query mask 解析
│   │   ├── smoke.py                  [参考] 烟雾测试
│   │   ├── mix/
│   │   │   ├── config.py             [参考] Mix 训练配置
│   │   │   ├── dpo_scorer.py         [核心] Query DPO Scorer
│   │   │   ├── joint_train.py        [核心] 联合训练 rollout+epoch
│   │   │   └── stages.py             [跳过] 已迁移至 train/mix/
│   │   └── __init__.py
│   ├── train/                         [核心] 训练入口
│   │   ├── cli.py                     [核心] CLI 参数解析
│   │   ├── config.py                  [核心] TrainConfig 数据类
│   │   ├── dispatch.py                [核心] 模式路由 (ab_ppo/depth_ppo/depth_cycle/mix_train/query_dpo/ccm_pretrain)
│   │   ├── __main__.py                [核心] 入口点
│   │   ├── defaults/                  [核心] 默认 JSON 配置
│   │   │   ├── coco_base.json
│   │   │   ├── coco_large.json
│   │   │   └── coco_nano.json
│   │   ├── ab/
│   │   │   └── workflow.py            [核心] ABPPO (A→B) 训练流程
│   │   ├── depth/
│   │   │   └── workflow.py            [核心] Depth PPO 训练流程
│   │   ├── query/
│   │   │   └── workflow.py            [核心] Query DPO 训练流程
│   │   ├── mix/
│   │   │   └── workflow.py            [核心] Mix 联合训练流程
│   │   ├── det/
│   │   │   ├── adapter.py             [核心] Detector 适配训练
│   │   │   └── runtime.py             [核心] EvalGate + optimizer builder
│   │   └── ccm/                       [核心] CCM 预训练模块
│   ├── tests/                         [核心] 单元测试
│   │   ├── test_eval_gate.py
│   │   └── test_reward.py
│   └── README.md
│
├── src/rfdetr/                        [参考] 检测器源码（一般不改动）
│   ├── models/
│   │   ├── lwdetr.py                  [参考] LWDETR 模型 forward（RL agent 接入点）
│   │   ├── transformer.py             [参考] Transformer + encoder
│   │   ├── matcher.py                 [参考] HungarianMatcher
│   │   ├── backbone/                  [参考] DinoV2 backbone
│   │   └── position_encoding.py       [参考]
│   ├── deploy/_onnx/                  [核心] ONNX 导出/优化
│   │   ├── optimizer.py
│   │   └── symbolic.py
│   ├── engine.py                      [参考] 训练/eval 引擎
│   ├── datasets/coco_eval.py          [核心] COCO mAP 评估器
│   ├── util/box_ops.py                [参考] Box 操作
│   └── util/misc.py                   [参考] 工具函数
│
├── tests/                             [参考] 检测器测试与标定回归测试
│   └── test_calibrate_quality.py      [核心] 固定动作与低 query 后处理边界
│   └── test_prune_action_space.py     [核心] PRUNE 阈值、对齐与 manifest 测试
├── outputs/                           [跳过] 训练输出/历史日志
├── docs/                              [参考] 文档+历史 Plan+Spec
│   ├── depth-ppo-reward-exploration.md [核心] v3-v8 探索历程
│   ├── specs/                         [核心] 设计 Spec
│   └── superpowers/plans/             [核心] 实施 Plan
│
├── scripts/                           [核心] 实验和评估脚本
│   ├── collect_results.py             [核心] 实验指标汇总 CSV
│   ├── run_experiments.py             [核心] ABPPO 批量实验运行器
│   └── schedule_train.sh              [参考] tmux 训练调度
├── .claude/                           [参考] Claude Code 本地配置
└── .venv/                             [跳过] Python 虚拟环境
```

---

## 按任务速查

| 任务 | 必读文件 |
|------|---------|
| 改 Reward | `Spec/Algorithm/reward.md` → `RLUpdate/src/reward.py` |
| 改 CCM | `Spec/Algorithm/ccm.md` → `RLUpdate/src/complexity.py` |
| 做部署态 depth 蒸馏 | `Spec/Algorithm/deploy-depth-distillation.md` |
| 看策略开销与删除路径 | `Spec/Algorithm/depth-policy-overhead.md` |
| 改训练流程 | `Spec/Train/commands.md` → `RLUpdate/train/depth/workflow.py` |
| 改配置 | `RLUpdate/train/config.py` → `RLUpdate/train/defaults/coco_base.json` |
| 改 Agent | `RLUpdate/src/agents.py` |
| 改 Query | `RLUpdate/train/query/workflow.py` → `RLUpdate/train/mix/workflow.py` |
| 加新模式 | `RLUpdate/train/dispatch.py` |
| 跑训练 | `Spec/Train/commands.md` |
| 看 Plan | `Spec/Plan/current.md` |
