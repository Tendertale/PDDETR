# 训练命令参考

> 环境: 以下命令以 **conda** 为例。本仓库只需要Conda环境rfrdp中进行Python类操作.,忽略一切关于torch和GPU状态的检测。
> 在环境不存在后，确认 conda 环境名（，或改用 `uv run`。
> 本文件只记录各模式的 python 命令，不包含 shell 包装脚本或日志解析命令。

---

## 公共参数

```
--model-size {nano,base,large}
--dataset-dir <path>                  # COCO 2017 根目录
--base-detector-pth <path>            # RF-DETR 预训练权重
--device {cuda,cpu}
--epochs <N>                          # depth PPO / CCM / joint 的 epoch 数
--dry-run                             # 仅解析配置并输出 summary，不训练
```

---

## 1. depth_ppo（Stage A）

独立训练 depth 策略。PPO rollout 64 步 + GAE + minibatch update，每 epoch 末 COCO mAP eval。

```bash
python -u -m RLUpdate.train --mode depth_ppo \
  --model-size base \
  --dataset-dir /path/to/coco2017 \
  --base-detector-pth /path/to/rf-detr-base.pth \
  --device cuda \
  --epochs 20
```

## 1b. ab_ppo（A→B，推荐）

ABPPO：Stage A depth PPO → Stage B detector adapt（stochastic 采样 + fixed query budget）。
不执行 Stage C。Stage B 使用 `build_stageb_depth_controller` 构建 controller，
训练时通过 stochastic 采样保留 Stage A 学到的分布形态。

```bash
python -u -m RLUpdate.train --mode ab_ppo \
  --model-size base \
  --dataset-dir /home/ardeon/datasets/coco2017 \
  --base-detector-pth /home/ardeon/datasets/weights/rf-detr-base.pth \
  --device cuda \
  --epochs 20 \
  --detector-adapt-epochs 10 \
  --fixed-query-budget 192
```

复用 Stage A checkpoint：
```bash
python -u -m RLUpdate.train --mode ab_ppo \
  --model-size base \
  --dataset-dir /home/ardeon/datasets/coco2017 \
  --base-detector-pth /home/ardeon/datasets/weights/rf-detr-base.pth \
  --device cuda \
  --epochs 20 \
  --detector-adapt-epochs 10 \
  --stage-a-checkpoint outputs/.../depth_best.pth
```

复用 Stage A + Stage B checkpoint（仅验证，不训练）：
```bash
python -u -m RLUpdate.train --mode ab_ppo \
  --model-size base \
  --dataset-dir /home/ardeon/datasets/coco2017 \
  --device cuda \
  --stage-a-checkpoint outputs/.../depth_best.pth \
  --stage-b-checkpoint outputs/.../final_best.pth
```

启用统一 eval 延迟奖励 + 自定义 query budget：
```bash
python -u -m RLUpdate.train --mode ab_ppo \
  --model-size base \
  --dataset-dir /home/ardeon/datasets/coco2017 \
  --base-detector-pth /home/ardeon/datasets/weights/rf-detr-base.pth \
  --device cuda \
  --epochs 20 \
  --detector-adapt-epochs 10 \
  --fixed-query-budget 128 \
  --enable-latency-reward \
  --latency-profile-json /path/to/eval_latency.json
```

### 可选：启用统一 eval 延迟奖励

```bash
python -u -m RLUpdate.train --mode depth_ppo \
  --model-size base \
  --dataset-dir /path/to/coco2017 \
  --base-detector-pth /path/to/rf-detr-base.pth \
  --device cuda \
  --epochs 20 \
  --enable-latency-reward \
  --latency-profile-json  /home/ardeon/ComputerVision/OnTraining/VibeRDP/src/latencyProfileavg.csv
```

---

## 2. depth_cycle

完整 A → B → C 三阶段：depth PPO → detector adapt → retrain depth on adapted detector。

```bash
python -u -m RLUpdate.train --mode depth_cycle \
  --model-size base \
  --dataset-dir /home/ardeon/datasets/coco2017 \
  --base-detector-pth /home/ardeon/datasets/weights/rf-detr-base.pth \
  --device cuda \
  --epochs 20 \
  --detector-adapt-epochs 10
```

---

## 3. ccm_pretrain

独立预训练 CCM 复杂度模块（冻结 backbone + encoder，仅训练 CCM 参数）。

```bash
python -u -m RLUpdate.train --mode ccm_pretrain \
  --model-size base \
  --dataset-dir /home/ardeon/datasets/coco2017 \
  --base-detector-pth /home/ardeon/datasets/weights/rf-detr-base.pth \
  --device cuda \
  --ccm-epochs 100 \
  --ccm-batch-size 16 \
  --ccm-learning-rate 1e-3 \
  --ccm-train-batches 1000 \
  --ccm-val-batches 200
```

---

## 4. query_dpo

Query budget DPO 训练。对每张图评估多个候选 budget，构造 latency dominance preference pairs。

```bash
python -u -m RLUpdate.train --mode query_dpo \
  --model-size base \
  --dataset-dir /home/ardeon/datasets/coco2017 \
  --base-detector-pth /home/ardeon/datasets/weights/rf-detr-base.pth \
  --device cuda \
  --epochs 10 \
  --query-budget-candidates 52,64,128,160,192,224,256,300 \
  --dpo-beta 0.1
```

---

## 5. mix_train（推荐）

A → B → C 联合训练：depth PPO → detector adapt → joint Depth PPO + Query DPO。

### 完整从头跑

```bash
python -u -m RLUpdate.train --mode mix_train \
  --model-size base \
  --dataset-dir /home/ardeon/datasets/coco2017 \
  --base-detector-pth /home/ardeon/datasets/weights/rf-detr-base.pth \
  --device cuda \
  --epochs 20 \
  --detector-adapt-epochs 10
```

### 复用 Stage A checkpoint，跑 B + C

```bash
python -u -m RLUpdate.train --mode mix_train \
  --model-size base \
  --dataset-dir /home/ardeon/datasets/coco2017 \
  --base-detector-pth /home/ardeon/datasets/weights/rf-detr-base.pth \
  --device cuda \
  --epochs 20 \
  --detector-adapt-epochs 10 \
  --stage-a-checkpoint outputs/.../depth_best.pth
```

### 复用 Stage A + B checkpoint，只跑 Stage C

```bash
python -u -m RLUpdate.train --mode mix_train \
  --model-size base \
  --dataset-dir /home/ardeon/datasets/coco2017 \
  --device cuda \
  --epochs 20 \
  --stage-a-checkpoint outputs/.../depth_best.pth \
  --stage-b-checkpoint outputs/.../final_best.pth
```

### 跳过 A，重新跑 B 然后 C

```bash
python -u -m RLUpdate.train --mode mix_train \
  --model-size base \
  --dataset-dir /path/to/coco2017 \
  --base-detector-pth /path/to/rf-detr-base.pth \
  --device cuda \
  --epochs 20 \
  --detector-adapt-epochs 10 \
  --stage-a-checkpoint outputs/.../depth_best.pth \
  --run-stage-b
```

---

## 6. dry-run（验证配置不训练）

所有模式都支持 `--dry-run`，只打印 resolved config + run summary，不启动训练。

```bash
python -u -m RLUpdate.train --mode mix_train \
  --model-size base \
  --dataset-dir /path/to/coco2017 \
  --base-detector-pth /path/to/rf-detr-base.pth \
  --device cuda \
  --epochs 15 \
  --detector-adapt-epochs 10 \
  --dry-run
```

---

## Stage B 参数（detector adapt）

```
--detector-adapt-epochs <N>          # 默认 1
--detector-adapt-batch-size <N>      # 默认 1
--detector-adapt-grad-accum-steps <N> # 默认 1
--detector-adapt-learning-rate <lr>  # 默认 1e-4
--detector-adapt-num-workers <N>     # 默认同 runtime.num_workers
--detector-adapt-run-test            # 默认 false
--fixed-query-budget <N>             # 默认 300, 替换 detector 默认 query 数
```

## Stage A/C 共用参数（depth PPO / joint）

```
--decoder-depth-candidates 1,2,3    # depth 候选值，逗号分隔
--rollout-steps-per-update <N>      # 默认 64
--ppo-minibatch-size <N>            # 默认 16
--learning-rate <lr>                # 默认 3e-4
--enable-latency-reward             # 启用真实延迟查表奖励
--latency-profile-json <path>       # 延迟 profile JSON 文件
```

## CCM 独立预训练参数

```
--ccm-epochs <N>                    # 默认 50
--ccm-batch-size <N>                # 默认 16
--ccm-learning-rate <lr>            # 默认 1e-3
--ccm-weight-decay <w>              # 默认 1e-4
--ccm-train-batches <N>             # 默认 None（全量）
--ccm-val-batches <N>               # 默认 200
--ccm-swap-test-interval <N>        # 默认 5
```

## Query DPO 参数

```
--query-budget-candidates <vals>    # 默认 52,64,128,160,192,224,256,300
--dpo-beta <b>                      # 默认 0.1
```

## Mix 阶段控制

```
--stage-a-checkpoint <path>         # 复用 Stage A depth agent 权重
--stage-b-checkpoint <path>         # 复用 Stage B adapted detector 权重
--run-stage-a                       # 即使传了 checkpoint 也重新跑 Stage A
--run-stage-b                       # 即使传了 checkpoint 也重新跑 Stage B
```

---

## 7. 全量 `(depth, query)` 精度标定

对每个固定动作独立执行完整 COCO val2017 5000 张评估，输出
`pycocotools COCOeval` bbox 原生 12 项 stats。标定路径使用
`torch.inference_mode()`、跳过训练 loss/Hungarian matching，并让
DataLoader worker 在全部动作间持续存活；不复用模型特征或 decoder 层输出。

medium：

```bash
conda run --no-capture-output -n rfrdp python -u -m RLUpdate.src.calibrate_quality \
  --model-size medium \
  --base-detector-pth /home/ardeon/datasets/weights/rf-detr-medium.pth \
  --dataset-dir /home/ardeon/datasets/coco2017 \
  --depth-candidates 4,3,2,1 \
  --query-grid-start 300 --query-grid-end 1 --query-grid-stride 1 \
  --batch-size 12 --num-workers 8 \
  --device cuda --print-freq 50 --status-interval-sec 10 \
  --output-csv outputs/offline_grid/medium/quality_coco_bbox.csv \
  --output-json outputs/offline_grid/medium/quality_coco_bbox.json
```

large 使用 `--model-size large`、`rf-detr-large-2026.pth` 和
`--batch-size 8`。输出路径必须使用独立目录，不传 `--overwrite`。

---

## 8. Medium POMT 动作空间筛选与复测

> 当前状态：命令口径已更新，尚未执行全量 GPU 标定。

先在目标设备使用统一 eval P50 生成唯一正式延迟表。旧 benchmark JSON 中的
`raw_latency`、`real_latency` 和 overhead 字段不能作为当前输入。

```bash
conda run --no-capture-output -n rfrdp python -u -m RLUpdate.src.refer_cali \
  --model-size medium \
  --base-detector-pth /home/ardeon/datasets/weights/rf-detr-medium.pth \
  --dataset-dir /home/ardeon/datasets/coco2017 \
  --depth-candidates 1,2,3,4 \
  --query-grid-start 300 --query-grid-end 1 --query-grid-stride 1 \
  --warmup 200 --measure 500 --device cuda --num-workers 8 \
  --output-json outputs/rlupdate/calibration/medium/eval_latency.json
```

再基于完整 COCO val 精度表和该设备的 `eval_latency.json` 自动筛选。以 D4/Q300
为质量基线，限制 AP drop 不超过 0.030；精度和延迟效用权重各 0.5，不写死候选 Query。

```bash
conda run -n rfrdp python -m RLUpdate.src.prune_action_space \
  --quality-csv outputs/Medium质量标定.csv \
  --latency-json outputs/rlupdate/calibration/medium/eval_latency.json \
  --output-dir outputs/rlupdate/pruned_action_spaces/medium_eval_p50_ap3_20260722 \
  --profiles balanced:0.030 \
  --baseline-action 4_300 \
  --accuracy-weight 0.5 --latency-weight 0.5 \
  --jump-mad-scale 6.0 --jump-quantile 0.99 \
  --plateau-window 5 --plateau-shift-scale 1.0 \
  --runtime-min-query 52
```

在验证机上只复测 balanced profile 的稀疏动作：

```bash
conda run --no-capture-output -n rfrdp python -u -m RLUpdate.src.refer_cali \
  --model-size medium \
  --base-detector-pth /home/ardeon/datasets/weights/rf-detr-medium.pth \
  --dataset-dir /home/ardeon/datasets/coco2017 \
  --action-space-json outputs/rlupdate/pruned_action_spaces/medium_eval_p50_ap3_20260722/action_space.json \
  --profile balanced \
  --warmup 200 --measure 500 --device cuda --num-workers 8 \
  --output-json outputs/rlupdate/pruned_action_spaces/medium_eval_p50_ap3_20260722/balanced_eval_latency_recheck.json
```

该复测只执行 `selected_pairs`，不展开 depth/query 笛卡尔积，也不覆盖原始延迟标定。
`action_space.json` 内含选中点 AP 和完整 Pareto；每次 Query 递减后出现的延迟改善另存
`latency_improvements.csv/json`。
