#!/usr/bin/env bash
set -euo pipefail

# 串行训练 medium/large 的不同 CCM 规模，并在不同“推理 batch size”下评估延迟。
# 注意：
# - INFERENCE_BATCH_SIZES/BATCH_SIZES 控制 eval dataloader 的 batch_size，衡量部署态吞吐/延迟。
# - PPO_MINIBATCH_SIZE 只控制 PPO 更新时的 buffer minibatch，不作为实验变量。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"

DATASET_DIR="${DATASET_DIR:-/home/ardeon/datasets/coco2017}"
DEVICE="${DEVICE:-cuda}"
MODEL_SIZES="${MODEL_SIZES:-medium large}"
CCM_VARIANT="${CCM_VARIANT:-light_conv}"
CCM_HIDDEN_CHANNELS="${CCM_HIDDEN_CHANNELS:-16 32 64 128}"
INFERENCE_BATCH_SIZES="${INFERENCE_BATCH_SIZES:-${BATCH_SIZES:-1 2 4 8 16}}"
PPO_MINIBATCH_SIZE="${PPO_MINIBATCH_SIZE:-16}"
ROLLOUT_STEPS="${ROLLOUT_STEPS:-64}"
SPEED_WARMUP_ITERS="${SPEED_WARMUP_ITERS:-200}"
SPEED_MEASURE_ITERS="${SPEED_MEASURE_ITERS:-500}"
EVAL_NUM_WORKERS="${EVAL_NUM_WORKERS:-2}"
EVAL_CHECKPOINT_FIELD="${EVAL_CHECKPOINT_FIELD:-best_latency_checkpoint}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/home/ardeon/ComputerVision/OnTraining/VibeRDP/outputs/rlupdate/CCMScaleBatch/${RUN_TAG}}"

declare -A MODEL_WEIGHTS=(
  [medium]="/home/ardeon/datasets/weights/rf-detr-medium.pth"
  [large]="/home/ardeon/datasets/weights/rf-detr-large-2026.pth"
)

read -r -a MODEL_LIST <<< "${MODEL_SIZES}"
read -r -a HIDDEN_LIST <<< "${CCM_HIDDEN_CHANNELS}"
read -r -a BS_LIST <<< "${INFERENCE_BATCH_SIZES}"

latest_final_report() {
  local train_root="$1"
  local model_size="$2"
  local report_root="${train_root}/rlupdate/depth_ppo/${model_size}"
  find "${report_root}" -name final_report.json -printf '%T@ %p\n' \
    | sort -nr \
    | head -n 1 \
    | cut -d' ' -f2-
}

read_checkpoint_from_report() {
  local report_path="$1"
  local checkpoint_field="$2"
  python - "${report_path}" "${checkpoint_field}" <<'PY'
import json
import sys

report_path, checkpoint_field = sys.argv[1], sys.argv[2]
with open(report_path, "r", encoding="utf-8") as handle:
    report = json.load(handle)

fallback_fields = {
    "best_latency_checkpoint": ("best_latency_record", "best_latency_checkpoint"),
    "best_checkpoint": ("best_map50_record", "best_checkpoint"),
    "checkpoint": (None, "checkpoint"),
}

value = report.get(checkpoint_field)
nested = fallback_fields.get(checkpoint_field)
if not value and nested is not None:
    parent, key = nested
    if parent is None:
        value = report.get(key)
    else:
        value = (report.get(parent) or {}).get(key)

if not value:
    raise SystemExit(f"{report_path} missing checkpoint field: {checkpoint_field}")
print(value)
PY
}

write_latency_summary() {
  local eval_root="$1"
  local summary_csv="${eval_root}/batch_latency_summary.csv"
  python - "${eval_root}" "${summary_csv}" <<'PY'
import csv
import json
import math
import sys
from pathlib import Path

eval_root = Path(sys.argv[1])
summary_csv = Path(sys.argv[2])

def number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result

def div(a, b):
    if not b or math.isnan(a) or math.isnan(b):
        return math.nan
    return a / b

rows = []
for path in sorted(eval_root.glob("eval_bs*.json")):
    with path.open("r", encoding="utf-8") as handle:
        report = json.load(handle)
    batch_size = int(report["batch_size"])
    base_speed = report.get("base_speed") or {}
    rl_speed = report.get("rl_speed") or {}
    base_metrics = report.get("base_metrics") or {}
    rl_metrics = report.get("rl_metrics") or {}
    base_batch_ms = number(base_speed.get("latency_ms_mean"))
    rl_batch_ms = number(rl_speed.get("latency_ms_mean"))
    rows.append({
        "model_size": report.get("model_size"),
        "batch_size": batch_size,
        "checkpoint": report.get("rl_depth_checkpoint") or report.get("joint_checkpoint"),
        "base_batch_latency_ms": base_batch_ms,
        "rl_batch_latency_ms": rl_batch_ms,
        "delta_batch_latency_ms": rl_batch_ms - base_batch_ms,
        "base_latency_ms_per_image": div(base_batch_ms, batch_size),
        "rl_latency_ms_per_image": div(rl_batch_ms, batch_size),
        "base_images_per_second": div(batch_size * 1000.0, base_batch_ms),
        "rl_images_per_second": div(batch_size * 1000.0, rl_batch_ms),
        "base_map50": number(base_metrics.get("map_50")),
        "rl_map50": number(rl_metrics.get("map_50")),
        "base_map50_95": number(base_metrics.get("map_50_95")),
        "rl_map50_95": number(rl_metrics.get("map_50_95")),
        "rl_action_distribution": json.dumps(
            rl_speed.get("action_distribution") or {},
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        "report_json": str(path),
    })

fieldnames = [
    "model_size",
    "batch_size",
    "base_batch_latency_ms",
    "rl_batch_latency_ms",
    "delta_batch_latency_ms",
    "base_latency_ms_per_image",
    "rl_latency_ms_per_image",
    "base_images_per_second",
    "rl_images_per_second",
    "base_map50",
    "rl_map50",
    "base_map50_95",
    "rl_map50_95",
    "rl_action_distribution",
    "checkpoint",
    "report_json",
]
summary_csv.parent.mkdir(parents=True, exist_ok=True)
with summary_csv.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(summary_csv)
PY
}

for model_size in "${MODEL_LIST[@]}"; do
  weight_path="${MODEL_WEIGHTS[${model_size}]:-}"
  if [[ -z "${weight_path}" ]]; then
    printf 'Unknown model size: %s\n' "${model_size}" >&2
    exit 1
  fi

  for hidden_channels in "${HIDDEN_LIST[@]}"; do
    train_root="${OUTPUT_ROOT}/${model_size}/${CCM_VARIANT}_h${hidden_channels}/train"
    eval_root="${OUTPUT_ROOT}/${model_size}/${CCM_VARIANT}_h${hidden_channels}/batch_latency"

    train_cmd=(
      python -m RLUpdate.train
      --mode depth_ppo
      --model-size "${model_size}"
      --dataset-dir "${DATASET_DIR}"
      --base-detector-pth "${weight_path}"
      --output-dir "${train_root}"
      --device "${DEVICE}"
      --ccm-variant "${CCM_VARIANT}"
      --ccm-hidden-channels "${hidden_channels}"
      --complexity-input-source projector_p4
      --ppo-minibatch-size "${PPO_MINIBATCH_SIZE}"
      --rollout-steps-per-update "${ROLLOUT_STEPS}"
    )
    if [[ -n "${EPOCHS:-}" ]]; then
      train_cmd+=(--epochs "${EPOCHS}")
    fi
    train_cmd+=("$@")

    printf '[train] model=%s ccm=%s hidden=%s ppo_minibatch=%s output_root=%s\n' \
      "${model_size}" "${CCM_VARIANT}" "${hidden_channels}" "${PPO_MINIBATCH_SIZE}" "${train_root}"
    "${train_cmd[@]}"

    final_report="$(latest_final_report "${train_root}" "${model_size}")"
    if [[ -z "${final_report}" ]]; then
      printf 'No final_report.json found under %s\n' "${train_root}" >&2
      exit 1
    fi
    depth_checkpoint="$(read_checkpoint_from_report "${final_report}" "${EVAL_CHECKPOINT_FIELD}")"

    for batch_size in "${BS_LIST[@]}"; do
      output_json="${eval_root}/eval_bs${batch_size}.json"
      eval_cmd=(
        python -m RLUpdate.src.eval
        --dataset-dir "${DATASET_DIR}"
        --dataset-file auto
        --model-size "${model_size}"
        --base-detector-pth "${weight_path}"
        --rl-depth-checkpoint "${depth_checkpoint}"
        --batch-size "${batch_size}"
        --num-workers "${EVAL_NUM_WORKERS}"
        --device "${DEVICE}"
        --speed-warmup-iters "${SPEED_WARMUP_ITERS}"
        --speed-measure-iters "${SPEED_MEASURE_ITERS}"
        --output-json "${output_json}"
      )
      printf '[eval] model=%s hidden=%s batch_size=%s checkpoint=%s output=%s\n' \
        "${model_size}" "${hidden_channels}" "${batch_size}" "${depth_checkpoint}" "${output_json}"
      "${eval_cmd[@]}"
    done

    printf '[summary] %s\n' "$(write_latency_summary "${eval_root}")"
  done
done
