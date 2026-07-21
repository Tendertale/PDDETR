# Depth 策略开销实验与改进结论

## 目标

本文档记录当前 `depth-only` 策略在训练期、评估期、以及 batch 推理场景下的额外开销构成，并给出后续改进的执行依据。

重点回答三个问题：

1. 完整 online RL 控制链到底有多贵
2. 去掉 `critic / value / entropy / log_prob` 后还能剩下多少开销
3. research 版 `grouped dynamic dispatch` 是否值得保留

---

## 一、当前系统中的额外开销来源

推理期在 baseline detector 之外的新增成本主要来自：

1. `CCM`
2. `StateEncoder`
3. `Actor-Critic`
4. `action plumbing`
5. `grouped dynamic dispatch`

其中：

- `CCM` 提供复杂度 embedding / score
- `StateEncoder` 进一步对 detector feature 做重编码
- `Actor-Critic` 给出 depth 决策
- `action plumbing` 负责 `executed_layers`、query mask、metadata
- `grouped dynamic dispatch` 在 batch>1 时按 depth 分组跑 transformer

---

## 二、已知实验结论

### 1. 完整 online RL 控制链

现有实验结论：

- 完整 online RL 控制链额外开销约 `1.2 ms`

这是一个近似总量，包含：

- `CCM`
- `StateEncoder`
- `Actor`
- `Critic`
- `训练态输出链`
- `action plumbing`
- `可能的 dispatch 路径`

### 2. 去掉 critic 的简化控制器

实验结论：

- 去掉 `critic / value / entropy / log_prob` 后，额外开销约 `0.8 ms`

因此可以直接推导：

```text
Critic + 训练态输出链 额外开销 ≈ 1.2 - 0.8 = 0.4 ms
```

这条结论是可以直接落脚的。

### 3. CCM-direct

已有 `eval_ccm_direct` 结论：

- 简化控制器开销约 `0.6 ms`

它的含义是：

- 去掉 PPO 的训练态头部后
- 仍保留 `CCM + 简化 depth 决策`
- 其部署侧控制器仍然不是免费

### 4. research 版 online 控制链残余

基于当前量测：

```text
完整 online RL 额外开销 ≈ 1.2 ms
CCM-direct 额外开销 ≈ 0.6 ms
--------------------------------
research 版 online 残余 ≈ 0.6 ms
```

这里的 `0.6 ms` 不是“纯 dispatch”，而是下面这些的合并项：

- PPO 头部剩余部分
- online action plumbing
- research 版 dynamic path

因此：

> 这个量可以作为“在线控制链残余成本”使用，不能直接等价成纯 dispatch。

---

## 三、`calibrate.py` depth-only 标定结果

实验条件：

- 固定 `query=300`
- 分别测：
  - `raw_latency`：纯 detector
  - `latency_profile`：含完整 shadow controller
  - `controller_overhead_ms = real - raw`

### Medium

文件：
[medium_calibrate_q300.json](/home/ardeon/ComputerVision/OnTraining/VibeRDP/outputs/evals/medium_calibrate_q300.json)

| depth | raw latency (ms) | real latency (ms) | controller overhead (ms) |
|------|------------------:|------------------:|-------------------------:|
| 1 | 13.0579 | 14.4796 | 1.4217 |
| 2 | 13.9192 | 15.3704 | 1.4512 |
| 3 | 14.6969 | 16.1841 | 1.4872 |
| 4 | 15.6172 | 16.9280 | 1.3108 |

结论：

- Medium 上完整控制链额外开销稳定在 `1.31 ~ 1.49 ms`
- 这是一个非常大的固定成本

### Large

文件：
[large_calibrate_q300.json](/home/ardeon/ComputerVision/OnTraining/VibeRDP/outputs/evals/large_calibrate_q300.json)

| depth | raw latency (ms) | real latency (ms) | controller overhead (ms) |
|------|------------------:|------------------:|-------------------------:|
| 1 | 12.8492 | 14.2211 | 1.3719 |
| 2 | 13.6855 | 15.2113 | 1.5258 |
| 3 | 14.5416 | 16.0374 | 1.4958 |
| 4 | 15.4588 | 15.6215 | 0.1627 |

结论：

- Large 在 `depth1~3` 的完整控制链额外开销也在 `1.37 ~ 1.53 ms`
- `depth4` 时开销显著下降，说明固定跑满层数时，部分动态成本被摊薄

---

## 四、dispatch 单独消融实验

### 设计

目标是把 `dispatch` 单独隔离出来，不混入 `CCM / Actor / Critic`。

方法：

- 构造 `FixedPerSampleDepthController`
- 不跑 `CCM`
- 不跑 `Actor`
- 不跑 `Critic`
- 只固定每张图的 depth pattern

然后比较：

1. `group_dispatch`
   - batch 内直接混合 depth，一次跑完整 grouped path
2. `serial_reference`
   - 同样样本、同样 depth，逐张顺序执行

差值定义：

```math
O_{dispatch} =
L_{group-dispatch}
-
L_{serial-reference}
```

### Medium 结果

文件：

- [dispatch_medium_1111.json](/home/ardeon/ComputerVision/OnTraining/VibeRDP/outputs/evals/dispatch_medium_1111.json)
- [dispatch_medium_1212.json](/home/ardeon/ComputerVision/OnTraining/VibeRDP/outputs/evals/dispatch_medium_1212.json)
- [dispatch_medium_1234.json](/home/ardeon/ComputerVision/OnTraining/VibeRDP/outputs/evals/dispatch_medium_1234.json)

| depth pattern | grouped (ms) | serial (ms) | dispatch overhead (ms) |
|--------------|-------------:|------------:|-----------------------:|
| 1,1,1,1 | 18.7632 | 13.5247 | 5.2384 |
| 1,2,1,2 | 31.3925 | 12.4729 | 18.9197 |
| 1,2,3,4 | 46.1998 | 8.7358 | 37.4640 |

### Large 结果

文件：

- [dispatch_large_1111.json](/home/ardeon/ComputerVision/OnTraining/VibeRDP/outputs/evals/dispatch_large_1111.json)
- [dispatch_large_1212.json](/home/ardeon/ComputerVision/OnTraining/VibeRDP/outputs/evals/dispatch_large_1212.json)
- [dispatch_large_1234.json](/home/ardeon/ComputerVision/OnTraining/VibeRDP/outputs/evals/dispatch_large_1234.json)

| depth pattern | grouped (ms) | serial (ms) | dispatch overhead (ms) |
|--------------|-------------:|------------:|-----------------------:|
| 1,1,1,1 | 27.9710 | 15.9869 | 11.9841 |
| 1,2,1,2 | 45.4686 | 15.5814 | 29.8872 |
| 1,2,3,4 | 66.1152 | 12.2607 | 53.8545 |

---

## 五、dispatch 实验的直接结论

这是当前最强的实验结论：

1. `grouped dynamic dispatch` 本身就是大头
2. 它不是“略有成本”，而是：
   - Medium：`+5 ~ +37 ms`
   - Large：`+12 ~ +54 ms`
3. 即使 pattern 是 `1,1,1,1`，dispatch 仍然有巨大开销
4. 因此在 `batch > 1` 场景下，当前 research 版 grouped dispatch 完全不适合作为部署路径

换句话说：

> 对 batch>1 部署而言，当前 grouped dynamic depth 不是可优化的小问题，而是应当直接移除的路径。

---

## 六、当前状态判断

### 对 `batch_size=1` 推理

主矛盾是：

- `CCM`
- `StateEncoder`
- `Actor/Critic`

此时 grouped dispatch 基本不是主要问题。

### 对 `batch_size>1` 推理

主矛盾变成：

- `grouped dynamic dispatch`

而且它的开销已经足以压垮一切 decoder 节省收益。

---

## 七、明确的改进策略

### 应删除的部分

应删除：

- `batch>1` 下当前 research 版 grouped dynamic dispatch 路径

### 不应删除的部分

保留：

- `Stage A PPO` 作为 teacher
- `CCM` 作为复杂度特征来源
- `depth` 动态决策这个整体方向

### 应收缩的部分

部署态需要收缩为：

1. `LightCCM embedding`
2. `GAP + 小 MLP` 或极简小 controller
3. `复现 teacher actor 动作`
4. `避免保留 Critic`
5. `不再使用 grouped dispatch`

---

## 八、推荐的部署路径

训练时：

```text
CCM + StateEncoder + Actor-Critic
-> PPO teacher
```

部署时：

```text
LightCCM embedding
-> 小 controller
-> 复现 Actor 的动作偏好
```

部署阶段必须满足：

- `batch_size=1`
  或
- 使用 `预编译/静态子模型路由`

不能继续使用：

- 当前这版 `batch>1 grouped dynamic dispatch`

---

## 九、最终可落脚结论

当前实验已经足够支撑以下判断：

1. `Critic + 训练态输出链` 额外开销约 `0.4 ms`
2. 去掉 Critic 后，控制链仍有约 `0.8 ms` 成本
3. `CCM-direct` 约 `0.6 ms`
4. `grouped dispatch` 在 batch>1 场景下是灾难性的主要开销源
5. 因此：

> 训练时继续使用 `CCM + Actor-Critic` 学策略；部署时只保留 `LightCCM embedding + 小 controller` 来复现 Actor 动作，并彻底移除当前 research 版 grouped dynamic dispatch。
