核心判断：POMT 的真正创新不只是“如何选 token”，而是把“模型—设备—batch size 对应的非线性延迟曲线”纳入 token pruning 决策。它的工程实现可拆成“离线确定剪多少、在线确定剪谁、只在早期单层执行”三部分。

  ## 一、论文创新点

  ### 1. 面向硬件延迟曲线，而不是只追求 FLOPs

  论文指出，ViT 的 token 数量与实际延迟并非线性关系。GPU kernel 调度、部分 wave、显存带宽、框架算子选择和 pipeline stall 都可能导致：

  - 删除 token 后延迟几乎不变；
  - 删除极少 token 后延迟突然下降；
  - token sparsification 反而增加延迟。

  例如论文观察到，AGX Orin 上 token 数从 97 减到 96 时，延迟最多下降约 33%。因此，POMT 不预设“减少多少 token 就能获得多少加速”，而是针对目标设备实测 L(n)。论文将这一点作为核心贡献之一。WACV 2025 论文
  (https://openaccess.thecvf.com/content/WACV2025/papers/Eliopoulos_Pruning_One_More_Token_is_Enough_Leveraging_Latency-Workload_Non-Linearities_for_WACV_2025_paper.pdf)

  ### 2. 用离线搜索确定设备相关的 pruning 数量

  POMT 对候选 token 数 n 进行网格搜索：

  1. 测量每个 n 对应的延迟 L(n)；
  2. 通过随机删除 token 估计准确率 A(n)；
  3. 归一化为延迟效用和准确率效用；
  4. 用 alpha 加权；
  5. 选择最优 token 数，并计算需要剪掉的 R。

  论文公式为：

  [
  U_L(n)=1-\frac{L(n)}{\max L(n)}
  ]

  [
  U_A(n)=\frac{A(n)}{\max A(n)}
  ]

  [
  R=N-\arg\max_n\left[\alpha U_A(n)+(1-\alpha)U_L(n)\right]
  ]

  论文最终使用 alpha=0.5，即延迟和准确率等权。论文第 3.1、4.2 节 (https://openaccess.thecvf.com/content/WACV2025/papers/Eliopoulos_Pruning_One_More_Token_is_Enough_Leveraging_Latency-Workload_Non-Linearities_for_WACV_2025_paper.pdf)

  代码对应 compute_utility() 和 compute_r()，见 pomt/utils.py:106。

  ### 3. 一次性早期剪枝，而不是逐层渐进剪枝

  POMT 将全部 R 个 token 放在较早的一层一次性剪除：

  - 早剪：后续更多 Transformer block 可以受益；
  - 单层执行：减少重复排序、gather、merge 等 pruning 开销；
  - 避免在小 workload 下出现“剪枝操作本身比节省的计算更贵”。

  论文默认在 ViT 前约 25% 层之后进行剪枝。论文第 3.2 节 (https://openaccess.thecvf.com/content/WACV2025/papers/Eliopoulos_Pruning_One_More_Token_is_Enough_Leveraging_Latency-Workload_Non-Linearities_for_WACV_2025_paper.pdf)

  TIMM 实现中，剪枝层由：

  r[args.pomt_prune_layer_index] = args.pomt_R

  控制，见 pomt/timm_patch.py:281。

  ### 4. 重要性评分同时使用 Attention 和 V

  POMT 的 token 重要性由两个部分组成：

  #### Attention importance

  代码计算非 prefix token 之间的 attention：

  - 对 head 维度取最大值；
  - 对 query 方向求和；
  - 估计一个 token 被其他 token 关注的程度。

  #### V magnitude importance

  代码对 V：

  - 对 head 维度取最大值；
  - 对 feature 维度求和；
  - 在 token 维度做 softmax。

  最终：

  metric = metric_attn + metric_v

  对应 pomt/timm_patch.py:13。

  这部分比单纯使用 CLS attention 或 Top-K 更丰富，但其增益主要来自轻量的启发式信息，而不是训练得到的 pruning head。

  ### 5. 将被剪 token 平均成一个 inattentive token

  POMT 不直接丢弃所有低分 token，而是：

  1. 保留高分 token；
  2. 将被剪除 token 的 feature 求平均；
  3. 将平均结果作为一个新的 token 拼回序列。

  代码在 pomt/timm_patch.py:96。

  因此，POMT 本质上是：

  - token selection：偏向 pruning；
  - discarded-token aggregation：带有 EViT 风格的 hybrid 特征。

  论文也明确说明，POMT 主要属于 ranking-based pruning，而不是 ToMe 那种 matching-based merging。论文第 3.3、3.4 节
  (https://openaccess.thecvf.com/content/WACV2025/papers/Eliopoulos_Pruning_One_More_Token_is_Enough_Leveraging_Latency-Workload_Non-Linearities_for_WACV_2025_paper.pdf)

  ## 二、代码实现流程

  ### 离线阶段

  offline_computation.py 负责：

  - 构造候选 token 数；
  - 测量每个 token 数下的 latency；
  - 使用随机 pruning 估计准确率；
  - 计算 utility；
  - 输出 R。

  关键代码位置：

   功能               代码位置
  ━━━━━━━━━━━━━━━━━  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   随机 pruning       offline_computation.py:20
  ─────────────────  ────────────────────────────
   候选 token 网格    offline_computation.py:100
  ─────────────────  ────────────────────────────
   latency 测量       offline_computation.py:134
  ─────────────────  ────────────────────────────
   准确率估计         offline_computation.py:143
  ─────────────────  ────────────────────────────
   计算 R             offline_computation.py:245

  ### 在线阶段

  TIMM 模型通过动态替换原始类实现：

  1. 替换 Attention；
  2. 替换 Transformer Block；
  3. 在 forward 开始时重置每层 r；
  4. 在目标层计算重要性；
  5. 保留高分 token；
  6. 将低分 token 平均为一个 token。

  入口为 pomt/timm_patch.py:262。

  POMT 使用：

  r = [0] * len(vit.blocks)
  r[args.pomt_prune_layer_index] = args.pomt_R

  所以默认只在一层 pruning，其他层的 r=0。

  ## 三、关键参数配置

   参数                        当前默认值    作用与建议
  ━━━━━━━━━━━━━━━━━━━━━━━━━━  ━━━━━━━━━━━━  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   --pomt-R                          None    实际剪除 token 数，必须由离线搜索得到
  ──────────────────────────  ────────────  ──────────────────────────────────────────────────────────────
   --pomt-prune-layer-index             3    0-based 层索引；12 层 ViT 中 3 表示第 4 个 block
  ──────────────────────────  ────────────  ──────────────────────────────────────────────────────────────
   --alpha                            0.5    延迟和准确率的权衡参数；论文使用 0.5
  ──────────────────────────  ────────────  ──────────────────────────────────────────────────────────────
   --batch-size                         4    必须与实际部署 workload 一致，batch 改变会改变 latency curve
  ──────────────────────────  ────────────  ──────────────────────────────────────────────────────────────
   --device                        cuda:0    必须在目标设备上测量，不能直接迁移其他 GPU 的 R
  ──────────────────────────  ────────────  ──────────────────────────────────────────────────────────────
   --max-vit-token-count              196    默认适合 224×224、patch size=16 的 196 个 patch token
  ──────────────────────────  ────────────  ──────────────────────────────────────────────────────────────
   --grid-token-start                 196    搜索起点
  ──────────────────────────  ────────────  ──────────────────────────────────────────────────────────────
   --grid-token-end                     2    搜索终点
  ──────────────────────────  ────────────  ──────────────────────────────────────────────────────────────
   --grid-token-stride                  1    搜索粒度；越小越准确但越慢
  ──────────────────────────  ────────────  ──────────────────────────────────────────────────────────────
   --prefix-tokens                      1    仅支持一个 CLS token
  ──────────────────────────  ────────────  ──────────────────────────────────────────────────────────────
   BENCHMARK_MIN_RUN_TIME          2.0 秒    每个 latency 候选的 benchmark 时间
  ──────────────────────────  ────────────  ──────────────────────────────────────────────────────────────
   输入分辨率                     224×224    与预训练模型和 token 数配置绑定
  ──────────────────────────  ────────────  ──────────────────────────────────────────────────────────────
   目标设备时钟                    需锁定    Jetson 上建议固定 CPU/GPU/memory clock

  参数定义集中在 pomt/utils.py:25。

  ### 不同模型的 token 数

  对于 224×224 输入：

  - DeiT/ViT，patch size=16：196 个 patch token + 1 个 CLS = 197；
  - DINOv2，patch size=14：256 个 patch token + 1 个 CLS = 257。

  因此，DINOv2 不能直接沿用默认的 196，需要重新设置搜索范围和 max-vit-token-count。

  ### 层索引建议

  对于 12 层 DeiT/ViT：

  pomt_prune_layer_index = 3

  通常对应论文中的前 25% 层位置。

  对于 24 层或 40 层模型，不能机械使用 3。应根据目标模型重新测量：

  - 第 4 层：index=3
  - 第 6 层：index=5
  - 第 10 层：index=9

  论文在 DinoV2-G 实验中讨论了第 10 层附近的早期 pruning，但当前代码默认仍然是 3，因此需要按实验配置显式覆盖。

  ## 四、实现中需要重点注意的问题

  ### 1. alpha 的代码语义与论文相反

  论文中：

  alpha 越大，越重视准确率

  但代码是：

  U = args.alpha * U_L + (1.0 - args.alpha) * U_A

  见 pomt/utils.py:107。

  因此当前代码中：

  alpha 越大，越重视 latency

  alpha=0.5 时没有影响，所以论文主实验仍然表面一致；但做 alpha ablation 时，代码结果会与论文语义反向。

  ### 2. DINOv2 POMT 路径存在明显代码错误

  pomt/dinov2_patch.py:216 中：

  r = [0] * len(vit.blocks)

  但 vit 是 _LinearClassifierWrapper，block 位于：

  vit.backbone.blocks

  随后又出现：

  vit.r = args.r

  args.r 并未定义，理论上应该使用前面构造的 r。

  因此，当前仓库中的 TIMM POMT 路径更可信；DINOv2 POMT 在正式实验前必须先修复并验证。

  此外，DINOv2 的 MemEffAttention 在 xFormers 可用时会主动抛出：

  AssertionError("POMT does not support MemEffAttention")

  见 pomt/dinov2_patch.py:107。

  ### 3. README 示例命令与代码参数不一致

  README 使用了：

  --grid-token-stop 2

  但代码定义的是：

  --grid-token-end 2

  并且 README 示例没有传入 --latency 或 --accuracy，而入口要求至少指定其中一个：

  assert args.latency or args.accuracy

  所以 README 中的命令不能直接按当前代码运行。相关位置见 README.md:62 和 offline_computation.py:293。

  ### 4. 离线 token 计数存在边界歧义

  代码默认：

  max-vit-token-count = 196
  prefix_tokens = 1

  但输入实际是 197 个 token。候选搜索从 196 开始，而不是从 197 开始：

  range(grid_token_start, ...)

  同时 compute_r() 使用：

  R = N - (target_token_count + prefix_tokens)

  而在线阶段 POMTForward() 又使用：

  T = N - r - 2

  见 pomt/timm_patch.py:82。

  这会造成 patch token、CLS token、最终 token 数和 R 之间存在潜在的 off-by-one 甚至两位偏差。正式实验应记录 pruning 前后实际 tensor shape，不能只相信 CSV 中的 R。

  ### 5. 随机准确率估计没有固定随机种子

  random_prune() 使用：

  torch.randperm(...)

  但离线脚本没有设置随机种子，也没有对同一 n 重复多次取均值。因此 A(n) 可能有噪声，尤其是在候选 token 数较少时。

  论文的设计是把随机 pruning 当作保守代理，但当前代码更接近单次随机估计。若用于严谨实验，应至少记录 seed，并对关键候选重复测量。

  ### 6. 论文与代码的 latency 测量条件不同

  论文描述 latency 测量约 16 秒；代码中：

  BENCHMARK_MIN_RUN_TIME = 2.0

  见 pomt/utils.py:7。

  因此当前代码更适合快速搜索，不应直接认为与论文的测量精度和数值完全一致。

  ### 7. 当前 benchmark 的 accuracy 样本变量没有生效

  benchmark.py 中定义：

  accuracy_estimation_sample_count = len(dataloader) // args.batch_size

  但后续没有使用它，实际会遍历整个 dataloader，见 benchmark.py:70。

  这与离线阶段最多估计 1024 个样本的逻辑不同。比较实验时应明确：

  - 离线 A(n) 使用多少样本；
  - 最终 benchmark 使用整个验证集还是子集；
  - latency 与 accuracy 是否使用相同 batch size。

  ## 五、推荐的实验配置

  对于 DeiT-S/ViT-S，224×224、patch size=16、目标 GPU 为 cuda:0，建议使用：

  python offline_computation.py \
    --model deit_small_patch16_224 \
    --dataset-root /path/to/ILSVRC/Data/CLS-LOC \
    --batch-size 4 \
    --device cuda:0 \
    --latency \
    --accuracy \
    --max-vit-token-count 196 \
    --grid-token-start 196 \
    --grid-token-end 2 \
    --grid-token-stride 1 \
    --alpha 0.5 \
    --output-dir bin/deit_s_bs4

  得到 R 后：

  python benchmark.py \
    --model deit_small_patch16_224 \
    --dataset-root /path/to/ILSVRC/Data/CLS-LOC \
    --batch-size 4 \
    --device cuda:0 \
    --wrapper pomt \
    --pomt-R <离线得到的R> \
    --pomt-prune-layer-index 3 \
    --output-dir bin/deit_s_bs4_eval

  论文报告的总体结果是：在若干边缘设备和小 workload 下，POMT 取得约 9%–26% 的延迟下降，而其他 token 方法在部分条件下反而增加 2%–30% 延迟；这些是论文实验结果，不能直接视为当前仓库代码已经复现。论文实验部分
  (https://openaccess.thecvf.com/content/WACV2025/papers/Eliopoulos_Pruning_One_More_Token_is_Enough_Leveraging_Latency-Workload_Non-Linearities_for_WACV_2025_paper.pdf)