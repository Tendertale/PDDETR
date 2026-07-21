# 速度与精度评估口径

状态：Current

权威范围：当前动作筛选、训练奖励、checkpoint 选择和正式实验报告

最后核验：2026-07-22

## 1. 质量指标

质量使用 COCO val2017 全量 5000 张图像的 pycocotools bbox 指标：

- 主指标：`AP@[0.50:0.95]`；
- 辅助指标：`AP50`、`AP75`、`APS`、`APM`、`APL`；
- 基准动作从同一模型标定网格的最大有效 depth/query 自动推导；
- AP drop、Pareto 和实验结论必须保持相同数据、权重、分辨率、后处理、batch 和精度设置。

## 2. 唯一正式延迟指标

正式指标名称：`eval_latency_ms`。

```text
eval_latency_ms = RLUpdate.src.eval._benchmark_speed(...)["latency_ms_p50"]
```

协议：

- 模型运行在 `model.eval()` 与无梯度模式；
- 输入来自真实验证集，固定 `(D,Q)` 或明确的动态策略；
- GPU 测量必须先 warmup，并在计时边界执行 CUDA synchronize；
- 计时范围为 model forward，不包含 data loader 等待、预处理和后处理；
- 必须记录模型、权重、设备、CUDA/框架版本、batch size、分辨率、AMP/精度、
  warmup 次数、measure 次数和样本范围；
- P50 是跳变检测、Pareto、reward 和 checkpoint 选择的唯一延迟值；
- mean、P90、P95 和 FPS 只作为同次 eval 的诊断统计。

不再定义或组合 `raw_latency`、`real_latency`、`latency_profile`、
`controller_overhead_ms`。历史文件中的这些字段不能转换成正式 `eval_latency_ms`，需要在
目标设备上按本协议重新标定。

## 3. 标定 schema

```json
{
  "latency_metric": {
    "name": "eval_latency_ms",
    "source": "RLUpdate.src.eval._benchmark_speed.latency_ms_p50",
    "aggregation": "p50",
    "scope": "model_forward"
  },
  "eval_latency": {
    "2_286": 4.276
  },
  "eval_diagnostics": {
    "2_286": {
      "latency_ms_mean": 4.281,
      "latency_ms_p50": 4.276,
      "latency_ms_p90": 4.315,
      "latency_ms_p95": 4.329,
      "fps": 233.590
    }
  }
}
```

示例数值只说明 schema，不代表正式实验结果。

## 4. Pareto 与报告

- 每个模型单独构建 AP–`eval_latency_ms` Pareto，不跨模型、设备或精度设置混合；
- 默认 AP 容差 `0.001`，延迟相对容差 `2%`，具体值必须写入 manifest；
- 正式报告至少包含 AP、AP drop、`eval_latency_ms`、P90、P95、加速比和动作 `(D,Q)`；
- smoke test 只能证明流程可运行，不能证明精度或速度提升；
- 动态策略与固定 Pair 必须使用同一 eval 延迟实现，禁止通过组件延迟相加估计最终结果。
