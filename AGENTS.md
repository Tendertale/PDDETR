# PMDETR 项目级约束
## 工作方式
 
-  按“目标理解 → 方案设计 → 实现”推进，不主动扩大任务范围，不生成与当前目标无关的流程、规范或管理体系。
- 用户当前指令优先，在理解了用户需求后， 需要根据要进行的[逻辑生成-审查-测试-实验]等不同的目的，通过一次方案的回答输出询问一下用户的意愿； 
- 除非用户要求，不引入测试体系 、不引入质量管理风险控制；
- 实验状态、结果和结论先在聊天中向用户汇报；只有用户明确发起修改或更新 `current.md` 时，才可以写入该文件。训练启动、监控、异常修复、阶段完成、实验总结或对话结束，均不构成自动修改 `current.md` 的授权。
## 按任务定位代码
从当前任务相关入口读取，不要求通读全仓库。
| 任务 | 入口 |
|---|---|
| 整条 Encoder 流程、配置与断点续接 | `scripts/run_encoder_pipeline.py`；`configs/encoder_pipeline_v2_remote.json` |
| Stage 1 剪枝与恢复 | `scripts/run_encoder_stage1.py`；`src/rfdetr/models/backbone/encoder_iterative.py`、`encoder_scores.py`、`encoder_pruning.py` |
| Stage 2 与预算分配 | `scripts/run_encoder_stage2.py`；`src/rfdetr/models/backbone/encoder_attention_budget.py`、`encoder_budget_allocator.py` |
| 误差诊断与实际延迟 | `scripts/run_encoder_diagnostics.py`、`scripts/measure_encoder_latency.py`；`src/rfdetr/models/backbone/encoder_diagnostics.py` |
| ONNX 导出、量化、评价与 Pi 运行 | `src/rfdetr/deploy/edge_export.py`；`scripts/export_edge_onnx.py`、`scripts/quantize_edge_int8.py`、`scripts/eval_edge_onnx_coco.py`；`deploy/rpi5/` |
| Decoder 路由与训练 | `RLUpdate/catalog/`、`RLUpdate/policy/`、`RLUpdate/train/tier/workflow.py`；`src/rfdetr/models/decoder_execution.py` |
## 本仓库仅维护两份文档 
## 按需读取实验与产物

1. 本文件 `AGENTS.md`。
2. [当前任务](current.md)：
    本轮目标、状态、结果。
`current.md` 的整理、替换、归档或清空也必须由用户明确发起，不因任务完成而自动执行。在一轮对话开启后仅读AGENTS.md和current.md，近期历史的生命周期都是临时的。

[项目说明](README.md) 是 GitHub 级总览（两条研究线、现状、创新点）， 用户需要对代码逻辑提出修改需求后，先提问再去archive中查阅，
 
