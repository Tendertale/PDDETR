# Backbone Router 可学习性与 CCM 真稀疏执行修复计划

状态：核心实现与本机机制验证已完成；真实服务器 AP / wall-clock 验证待执行

日期：2026-07-26

适用分支：`plan/backbone-full-light-ffn`

## 0. 本轮目标

本轮只解决已经由代码检查和最小探针确认的两个根因，并以可重复的 Smoke
Test 作为完成门槛：

1. **Backbone Full/Light Router 可学习**：检测/特征损失反向传播后，
   Router 的 `weight` 和 `bias` 必须获得非零梯度。
2. **Backbone 路由语义与设计一致**：`num_windows=2` 时，每张图像的四个
   window 共享一个 Full/Light 决策；正式 `batch_size=1` 时，每个被替换层
   只执行一个 FFN 路径。
3. **CCM ES-MoE 真正按 Top-K 执行**：未被选中的专家不得进入
   `expert.forward()`；稀疏结果必须与修改前的 dense-weighted 数学结果一致。
4. **Smoke Test 可证明上述行为**：不仅检查“能 backward”，还要分别检查
   Router 梯度、窗口共享、专家调用次数和数值一致性。

本轮 Smoke 成功只说明代码机制正确，不宣布真实 RF-DETR 的 AP 或 wall-clock
收益。真实模型实验仍受 `backbone-full-light-ffn-plan.md` 的 P0/P0.5/P1
门槛约束。

## 1. 冻结边界与非目标

### 1.1 必须保持

- Decoder、`(D,Q)` Pair、Tier、ActionCatalog 和 TierPPO 语义不变。
- Backbone 仍只有 Full 与 Light 两条 FFN 路径。
- 推理仍为 Hard Top-1，不计算未选中的 Backbone FFN。
- CCM 保留现有 Router、专家集合、Top-K 权重、shared expert 和输出接口。
- 训练/推理 shape、dtype、device 与被替换模块一致。
- 现有 checkpoint key 尽量保持稳定；新增运行态诊断字段不进入 `state_dict`。

### 1.2 本轮明确不做

- 不修改 CCM 辅助损失、balance loss、z-loss 或 TierPPO loss 聚合。
- 不引入新的专家结构、MoA、MoT、token pruning 或 POMT token selector。
- 不做 COCO 正式训练、AP 结论、全网格重标定或 Catalog 重建。
- 不把 per-window 路由作为同一轮的第二种实现；它留作未来独立消融。
- 不以参数量、FLOPs 或 tiny 延迟作为最终加速结论。

## 2. 已确认的根因

### 2.1 Backbone Router 梯度被 Hard Argmax 截断

当前路径：

```text
pooled feature
  -> Linear Router
  -> logits
  -> argmax
  -> integer path index
  -> selected expert output
```

`argmax` 产生离散整数，主损失无法对 Router logits 求导。已有 backward 测试
只检查模型中任意参数存在梯度，因此专家或 Backbone 的梯度会掩盖 Router
`grad=None`。

### 2.2 `num_windows=2` 时实际是四个窗口级决策

Windowed DINOv2 会把一张图像在空间上分为 `2 × 2 = 4` 个窗口，FFN 接收到的
第一维是 `B * 4`。当前 Router 把这四行当成四张独立图像，可能在同一层同时
启动 Full 与 Light，不符合当前“image-level Router”的设计叙述。

### 2.3 CCM 在判断是否选中前已经执行专家

当前 CCM 循环先运行 `expert(x)`，之后才检查专家是否被 Top-K 选中。将
`expert_out` 乘零只会清除输出贡献，不会取消已经发生的 Conv、GroupNorm、
激活和 kernel launch。

## 3. 推荐的目标设计

```text
Backbone window tokens
  -> 每个 window mean pool
  -> 按原图分组并跨 4 windows 聚合
  -> 每图 2-way logits
  -> train: Straight-Through Gumbel Top-1
  -> eval: deterministic argmax Top-1
  -> 决策广播回该图的 4 windows
  -> 只 dispatch 被选中的 Full 或 Light

CCM feature map
  -> existing CCM router
  -> existing Top-K indices + normalized weights
  -> 先找出每个专家的选中样本
  -> 未选中：continue，不调用 expert
  -> 已选中：只对选中样本执行 expert
  -> weighted index-add
  -> existing shared expert（保持不变）
```

### 3.1 为什么选择图像级 Backbone Router

- 与当前代码注释和 SPEC 的“image-level mean pool”一致。
- 正式 `batch_size=1` 时保证一个被替换层只启动一条 FFN 路径。
- 避免四个窗口分流后同时启动 Full/Light，优先验证最有可能获得 wall-clock
  收益的简单设计。
- per-window 路由可能提高局部适应性，但会改变研究问题和 kernel 行为，应作为
  后续独立消融，而不是在本轮混入。

### 3.2 为什么选择 Straight-Through Gumbel Top-1

- forward 为严格 one-hot，保持 Hard Top-1 与稀疏执行。
- backward 使用 soft surrogate，Router 能从主损失获得梯度。
- 相比重新引入一套 PPO，改动范围小，适合当前二路径原型。
- 相比训练期 dense soft mixture，不需要同时运行 Full 和 Light。

## 4. Backbone 实施任务

### T1：为 Dynamic FFN 增加图像分组信息

文件：`src/rfdetr/models/backbone/ffn_routing.py`

改动：

1. `FullLightDynamicFFN` 新增显式参数：
   - `routing_group_size: int = 1`
   - `router_temperature: float = 1.0`
2. 构造时验证：
   - `routing_group_size >= 1`
   - `router_temperature > 0`
3. `apply_dynamic_full_light_ffn()` 从目标 layer 的 `num_windows` 读取：

   ```python
   routing_group_size = int(layer.num_windows) ** 2
   ```

4. forward 时强制：

   ```text
   internal_batch % routing_group_size == 0
   ```

   不满足时 fail-fast，禁止静默错误分组。

设计理由：不从 tensor shape 猜测原图 batch；由模型已有的 `num_windows` 显式
提供依赖，行为更容易测试和复现。

### T2：实现每图聚合并广播决策

文件：`src/rfdetr/models/backbone/ffn_routing.py`

计算：

```python
pooled_windows = hidden_state.mean(dim=1)  # [B*G, C]
pooled_images = pooled_windows.reshape(B, G, C).mean(dim=1)  # [B, C]
logits = router(pooled_images)  # [B, 2]
```

其中 `G = routing_group_size`。

每图得到一个 gate/path 后：

```python
window_gate = image_gate.repeat_interleave(G, dim=0)
window_path = image_path.repeat_interleave(G, dim=0)
```

新增非持久诊断状态：

- `last_image_path_indices`
- `last_window_path_indices`
- `last_router_logits`

诊断 tensor 一律 `detach()`，不得保留上一轮计算图。

### T3：训练态 ST-Gumbel，评估态确定性 Top-1

文件：`src/rfdetr/models/backbone/ffn_routing.py`

训练态：

```python
image_gate = F.gumbel_softmax(
    logits,
    tau=self.router_temperature,
    hard=True,
    dim=-1,
)
```

评估态：

```python
image_path = logits.argmax(dim=-1)
image_gate = F.one_hot(image_path, num_classes=2).to(logits.dtype)
```

稀疏 dispatch：

```python
for path_id, expert in enumerate(self.paths):
    mask = window_path == path_id
    if not mask.any():
        continue
    selected_gate = window_gate[mask, path_id].reshape(-1, 1, 1)
    output[mask] = expert(hidden_state[mask]) * selected_gate
```

关键约束：

- `expert(...)` 必须位于 `if not mask.any(): continue` 之后。
- 训练态 hard gate 的 forward 值为 1，但 backward 必须保留 Router 梯度。
- eval 不注入 Gumbel 或 Gaussian 噪声。
- 第一轮实现不同时叠加 Gumbel 与 `router_noise_std`；旧参数保留兼容时应明确
  标记为不参与新路径，后续再决定是否移除。

### T4：验证 Full 路径与原 MLP 等价

文件：`tests/backbone/test_ffn_routing.py`

新增测试：

1. 复制 baseline。
2. Dynamic Full 从 baseline MLP 复制权重。
3. 将 Router bias 强制为始终选择 Full。
4. eval 下比较 baseline 与 Dynamic 的输出：

   ```python
   torch.testing.assert_close(...)
   ```

该测试用于排除 Router 封装、gate 或窗口广播改变 Full 数值语义。

## 5. CCM 真稀疏实施任务

### T5：把专家选择判断移动到 forward 之前

文件：`RLUpdate/src/ccm_moe/block.py`

保留 RouterOutput 和 Top-K 权重定义，只重写专家 dispatch：

```python
mixed = x.new_zeros(x.shape)

for expert_index, expert in enumerate(self.experts):
    selected_batch, selected_slot = torch.where(
        route.topk_indices.eq(expert_index)
    )
    if selected_batch.numel() == 0:
        continue

    expert_input = x.index_select(0, selected_batch)
    expert_output = expert(expert_input)
    weights = route.topk_weights[selected_batch, selected_slot]
    contribution = expert_output * weights.reshape(-1, 1, 1, 1)
    mixed = mixed.index_add(0, selected_batch, contribution)
```

Top-K 对同一张图不会重复返回同一专家，因此 `(batch, expert)` 不会重复；若未来
Router 契约改变，应新增校验而不是依赖该假设。

本轮保留：

```python
if self.shared_expert is not None:
    mixed = mixed + self.shared_expert(x)
```

这样不改变论文参考结构，只修复“未选专家仍执行”的实现偏差。

### T6：明确训练和部署边界

- 正式推理 `batch_size=1`：
  - Top-1 应仅执行 1 个 routed expert；
  - Top-2 应仅执行 2 个 routed experts；
  - shared expert 若启用，作为独立固定支路另计。
- CCM 独立预训练 batch 可大于 1；一个 batch 内所有专家都可能各自被部分样本
  选中，这仍是按样本稀疏，不等于实现退回 dense。
- 当前正式路径为单 GPU；若未来使用 DDP，未选专家可能出现 unused parameters，
  应在 DDP 计划中显式处理，不为规避该未来问题而恢复 `expert(x) * 0`。

## 6. 测试计划

### 6.1 Backbone 单元测试

文件：`tests/backbone/test_ffn_routing.py`

必须新增或强化：

| 测试 | 证明内容 |
|---|---|
| `test_dynamic_router_receives_nonzero_gradient` | Router weight/bias 均有非零梯度 |
| `test_dynamic_bs1_executes_one_path` | G=4、原图 bs=1 时 Full/Light 调用数之和为 1 |
| `test_dynamic_windows_share_image_decision` | 同一图四个窗口 path 完全相同 |
| `test_dynamic_two_images_may_use_different_paths` | 分组没有错误地让整个 batch 共用决策 |
| `test_dynamic_eval_is_deterministic` | 相同输入连续 eval 路由一致 |
| `test_dynamic_full_matches_baseline` | 强制 Full 后输出与原 MLP 一致 |
| `test_dynamic_rejects_invalid_window_group` | 内部 batch 不能整除 G 时 fail-fast |

测试不得只使用 `any(model_parameter.grad)` 作为 Router 可学习性的证据。

### 6.2 CCM 单元测试

文件：`tests/ccm_moe/test_es_moe_block.py`

必须新增或强化：

| 测试 | 证明内容 |
|---|---|
| `test_top1_calls_only_selected_expert` | Top-1 只有一个 routed expert forward |
| `test_top2_calls_at_most_two_experts_for_bs1` | Top-2 不调用另外两个专家 |
| `test_sparse_dispatch_matches_dense_reference` | 新旧数学输出在容差内一致 |
| `test_unselected_expert_has_no_forward` | hook 计数明确为 0 |
| `test_sparse_dispatch_backward` | 输入、Router、选中专家梯度有限 |
| `test_eval_routing_is_deterministic` | eval 不受训练噪声残留影响 |

`shared_expert` 的调用次数单独记录，不得混入 routed expert Top-K 计数。

### 6.3 Smoke 脚本

#### 更新 Backbone Smoke

文件：`scripts/smoke_full_light_ffn.py`

新增检查：

- `num_windows=2` 的 tiny backbone 路径；
- Router 梯度非零；
- 同图四窗口共享路径；
- bs=1 未选 Backbone FFN forward 次数为 0；
- 强制 Full 与 baseline 输出接近；
- Fixed-Light 与 Dynamic 输出 shape 正确且无 NaN/Inf。

#### 新增 CCM Sparse Smoke

建议文件：`scripts/smoke_ccm_sparse_moe.py`

运行矩阵：

```text
bs=1, top_k=1, shared=True
bs=1, top_k=2, shared=True
bs=3, top_k=1, shared=False
bs=3, top_k=2, shared=False
```

每组输出：

- selected expert indices；
- 每个 routed expert forward count；
- shared expert forward count；
- output shape / finite；
- sparse 与 dense reference 最大绝对误差；
- backward 后 Router 和 selected expert gradient 状态。

Smoke 不设置硬延迟提升阈值；可打印微基准作为诊断，但硬件性能仍属于后续真实实验。

## 7. 验证命令

### 7.1 快速定向验证

```powershell
uv run pytest tests/backbone/test_ffn_routing.py -q
uv run pytest tests/ccm_moe/test_es_moe_block.py tests/ccm_moe/test_es_moe_ccm.py -q

uv run python scripts/smoke_full_light_ffn.py
uv run python scripts/smoke_ccm_sparse_moe.py
```

### 7.2 静态和相关回归

```powershell
uv run python -m compileall -q src RLUpdate scripts tests

uv run pytest `
  tests/backbone `
  tests/ccm_moe `
  tests/policy `
  tests/runtime `
  tests/train `
  -q
```

若系统临时目录权限导致 pytest `tmp_path` 失败，应使用工作区内一个全新、
明确命名的 `--basetemp` 重跑；该环境错误不能当作代码失败，也不能省略重跑。

## 8. Smoke Test 完成定义

只有同时满足以下条件才可写 `PASS`：

### Backbone

- [ ] Router `weight.grad` 与 `bias.grad` 均非空、有限且绝对值和大于 0。
- [ ] `num_windows=2` 时同图四个窗口共享一个 path。
- [ ] bs=1 每个 Dynamic 层只调用 Full 或 Light 之一。
- [ ] 未选路径 forward count 为 0。
- [ ] eval 相同输入路由确定。
- [ ] 强制 Full 输出与 baseline 在规定容差内一致。
- [ ] Fixed-Light/Dynamic 输出 shape、dtype、device 正确。

### CCM

- [ ] Top-1、bs=1 只调用 1 个 routed expert。
- [ ] Top-2、bs=1 只调用 2 个 routed experts。
- [ ] 未选 routed expert forward count 为 0。
- [ ] sparse dispatch 与 dense reference 数值一致。
- [ ] 输出及梯度不存在 NaN/Inf。
- [ ] state_dict 保存/加载后 eval 输出一致。

### 工程

- [ ] 定向测试全部通过。
- [ ] 相关回归全部通过。
- [ ] compileall 通过。
- [ ] `git diff --check` 通过。
- [ ] Smoke 报告明确声明不代表真实 AP/延迟收益。

## 9. 失败处理与回滚点

| 失败 | 优先检查 | 处理 |
|---|---|---|
| Router 仍无梯度 | gate 是否参与 selected output 乘法 | 不得退回裸 argmax；修复计算图 |
| Full 与 baseline 不一致 | 权重复制、gate 前向值、activation | 先恢复 Full 等价，再继续 Light |
| 四窗口决策不同 | G 的来源、reshape/repeat 顺序 | fail-fast，不接受静默 per-window |
| CCM 未选专家仍被调用 | `expert(...)` 是否位于选择判断前 | 调整 dispatch，不用乘零掩盖 |
| sparse/dense 输出不一致 | batch/slot 索引与权重广播 | 用小 tensor 手算并修正 index-add |
| 训练出现 unused expert | 是否进入 DDP | 单 GPU允许未选专家无梯度；DDP 另立项 |
| tiny 延迟变慢 | Router/索引开销 | 本轮记录但不据此改架构；真实 P0 决策 |

建议提交拆分：

1. `Fix Backbone router gradients and image-level window grouping`
2. `Implement sparse CCM expert dispatch`
3. `Strengthen sparse-routing smoke tests and docs`

每个提交均可独立回滚，禁止把三个阶段压成无法定位回归的单次大改。

## 10. 实施顺序与依赖

| 顺序 | 任务 | 依赖 | 完成证据 |
|---|---|---|---|
| 1 | T1 分组参数与校验 | 无 | invalid-group 单测 |
| 2 | T2 图像聚合与广播 | T1 | 四窗口共享单测 |
| 3 | T3 ST-Gumbel 稀疏路由 | T2 | Router 非零梯度 + 未选路径 0 次 |
| 4 | T4 Full 等价验证 | T3 | baseline close 单测 |
| 5 | T5 CCM sparse dispatch | 无，可与 1–4 分支内顺序执行 | Top-K 调用计数 |
| 6 | T6 CCM 数值/梯度测试 | T5 | dense reference close |
| 7 | 更新两个 Smoke 脚本 | T4、T6 | 两脚本 PASS |
| 8 | 相关回归与文档同步 | 1–7 | 回归、compileall、diff-check |

## 11. 本轮之后的真实实验边界

本计划完成后，代码才具备进入真实实验的最低条件。下一阶段仍必须按既有 SPEC：

1. RF-DETR Medium、576×576、FP32、bs=1、RTX 4070。
2. 固定一个 `(D,Q)`。
3. P0 测真实 FFN/Backbone/e2e，并搜索 layer set 与 Light ratio。
4. P0.5 比较 baseline 与 Fixed-Light 的 COCO AP 和 wall-clock。
5. 只有 P0.5 Go，才训练和评估 Dynamic。
6. Backbone 最终冻结后重新生成 Quality/Latency/Catalog。

Smoke PASS 不得跳过上述门槛。

## 12. 服务器启动入口

本轮代码的 Linux 环境变量、固定实验配置、tmux 后台启动、日志跟踪和恢复命令统一
维护在：

- `Spec/Train/multi-machine-setup.md` 第 5 节；
- `Spec/Train/commands.md` 第 7 节。

服务器首先运行定向测试、Backbone Smoke 和 CCM Sparse Smoke；这一步只确认机制与
服务器兼容性。当前 tiny 合成流水线和尚未接入正式训练 CLI 的 `ccm_moe` 不得作为
真实 AP 或端到端加速结论。正式 P0/P0.5/P1 仍需真实 RF-DETR Medium runner。
