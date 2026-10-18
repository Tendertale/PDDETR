#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage:
  run_encoder_budget_study.sh --prepare-score-ids COCO_ROOT SEED VERSION OUTPUT_DIR
  run_encoder_budget_study.sh --prepare-latency-ids COCO_ROOT SEED VERSION OUTPUT_DIR
  run_encoder_budget_study.sh RUN_ID WEIGHTS COCO_ROOT TRAIN_SCORE_IDS_JSON LATENCY_IDS_JSON FROZEN_FEATURE_PROTOCOL_JSON RATIO [RATIO ...]
  run_encoder_budget_study.sh --compare-score-stability RUN_ID OUTPUT_DIR STUDY_100 STUDY_200 STUDY_500

Example shape only (supply user-frozen paths and ratios):
  run_encoder_budget_study.sh <explicit-run-id> <weights.pth> <coco2017> <train-ids.json> <val-latency-ids.json> <frozen-protocol.json> <ratio> [ratio ...]

The run ID must state model scale, fullval evidence, AP and latency sample scopes,
device, and timestamp. TRAIN_SCORE_IDS_JSON is one frozen train2017 ID list with
exactly 100, 200, or 500 IDs. One invocation uses one scoring tier across its
explicit budget ratios; invoke again with a separate run ID to compare another
scoring tier. The script does not expand all scoring-tier/budget combinations.
LATENCY_IDS_JSON is exactly 500 unique val2017 IDs. The feature protocol must be
frozen and match the same weights, Small model, resolution, precision, and all
5,000 val2017 IDs. Ratios are explicit inputs; this script does not default to
the proposed 1/2/5/10% budget points.

This script runs on the GPU server from the project checkout. It keeps complete
raw outputs and logs under RUN_ROOT on that server, then writes the final report
there. It prints only step status and log paths; it does not stream full logs or
retrieve/copy raw records to a local machine.

--prepare-score-ids creates one ordered 500-image sample from train2017 and
100/200-image prefix lists. SEED and VERSION are required; the output directory
must be new. The mode creates ID manifests only and does not start scoring.

--prepare-latency-ids creates the single ordered 500-image val2017 latency
sample required by the latency contract: `latency-round` accepts exactly 500
unique IDs that are part of the frozen fullval evaluation set, and the same
sample is reused by all three rounds. SEED and VERSION are required; the output
directory must be new. The mode creates an ID manifest only and does not start
measuring.
EOF
}

if [[ "${1:-}" == "--prepare-score-ids" ]]; then
  shift
  if (( $# != 4 )); then
    usage
    exit 2
  fi
  COCO_ROOT=$1
  SAMPLE_SEED=$2
  SAMPLE_VERSION=$3
  OUTPUT_DIR=$4
  REPO_ROOT=${PMDETR_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
  PYTHON_BIN=${PYTHON_BIN:-python3}
  SCRIPT="${REPO_ROOT}/scripts/prepare_encoder_score_ids.py"
  if [[ ! -d "$COCO_ROOT/train2017" || ! -f "$COCO_ROOT/annotations/instances_train2017.json" \
      || ! -f "$SCRIPT" || -e "$OUTPUT_DIR" ]] || ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    printf 'COCO train2017 data, generator, Python, or a new output directory is required.\n' >&2
    exit 2
  fi
  "$PYTHON_BIN" "$SCRIPT" --coco-root "$COCO_ROOT" --seed "$SAMPLE_SEED" \
    --version "$SAMPLE_VERSION" --output-dir "$OUTPUT_DIR"
  exit 0
fi

if [[ "${1:-}" == "--prepare-latency-ids" ]]; then
  shift
  if (( $# != 4 )); then
    usage
    exit 2
  fi
  COCO_ROOT=$1
  SAMPLE_SEED=$2
  SAMPLE_VERSION=$3
  OUTPUT_DIR=$4
  REPO_ROOT=${PMDETR_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
  PYTHON_BIN=${PYTHON_BIN:-python3}
  SCRIPT="${REPO_ROOT}/scripts/prepare_encoder_latency_ids.py"
  if [[ ! -d "$COCO_ROOT/val2017" || ! -f "$COCO_ROOT/annotations/instances_val2017.json" \
      || ! -f "$SCRIPT" || -e "$OUTPUT_DIR" ]] || ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    printf 'COCO val2017 data, generator, Python, or a new output directory is required.\n' >&2
    exit 2
  fi
  "$PYTHON_BIN" "$SCRIPT" --coco-root "$COCO_ROOT" --seed "$SAMPLE_SEED" \
    --version "$SAMPLE_VERSION" --output-dir "$OUTPUT_DIR"
  exit 0
fi

if [[ "${1:-}" == "--compare-score-stability" ]]; then
  shift
  if (( $# != 5 )); then
    usage
    exit 2
  fi
  ANALYSIS_RUN_ID=$1
  OUTPUT_DIR=$2
  STUDY_100=$3
  STUDY_200=$4
  STUDY_500=$5
  REPO_ROOT=${PMDETR_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
  CONDA_BIN=${CONDA_BIN:-/home/ardeon/miniconda3/bin/conda}
  CONDA_ENV=${CONDA_ENV:-rfrdp}
  SCRIPT="${REPO_ROOT}/scripts/run_encoder_motivation.py"
  if [[ ! -x "$CONDA_BIN" || ! -f "$SCRIPT" || ! -d "$STUDY_100" || ! -d "$STUDY_200" || ! -d "$STUDY_500" ]]; then
    printf 'Conda, runner, and all three source study directories are required.\n' >&2
    exit 2
  fi
  for path in "$OUTPUT_DIR" "${OUTPUT_DIR}.log" "${OUTPUT_DIR}.exit_code.tsv" \
      "${OUTPUT_DIR}.manifest.txt" "${OUTPUT_DIR}.commands.txt"; do
    if [[ -e "$path" ]]; then
      printf 'Output or report sidecar already exists; refusing to overwrite: %s\n' "$path" >&2
      exit 2
    fi
  done
  mkdir -p "$(dirname "$OUTPUT_DIR")"
  LOG_FILE="${OUTPUT_DIR}.log"
  EXIT_FILE="${OUTPUT_DIR}.exit_code.tsv"
  MANIFEST_FILE="${OUTPUT_DIR}.manifest.txt"
  printf 'run_id=%s\nsource_100=%s\nsource_200=%s\nsource_500=%s\noutput=%s\n' \
    "$ANALYSIS_RUN_ID" "$STUDY_100" "$STUDY_200" "$STUDY_500" "$OUTPUT_DIR" > "$MANIFEST_FILE"
  {
    printf '%q ' "$CONDA_BIN" run --no-capture-output -n "$CONDA_ENV" python -u "$SCRIPT" score-stability \
      --source-runs "$STUDY_100" "$STUDY_200" "$STUDY_500" --run-id "$ANALYSIS_RUN_ID" --output "$OUTPUT_DIR"
    printf '\n'
  } > "${OUTPUT_DIR}.commands.txt"
  status=0
  if "$CONDA_BIN" run --no-capture-output -n "$CONDA_ENV" python -u "$SCRIPT" score-stability \
      --source-runs "$STUDY_100" "$STUDY_200" "$STUDY_500" --run-id "$ANALYSIS_RUN_ID" --output "$OUTPUT_DIR" \
      > "$LOG_FILE" 2>&1; then
    status=0
  else
    status=$?
  fi
  printf 'score_stability\t%s\n' "$status" > "$EXIT_FILE"
  if (( status != 0 )); then
    printf 'Score stability comparison failed (exit %s); full log retained on server: %s\n' "$status" "$LOG_FILE" >&2
    tail -n 30 "$LOG_FILE" >&2
    exit "$status"
  fi
  printf 'Score stability comparison completed; report: %s/report.md\n' "$OUTPUT_DIR"
  printf 'Full log retained on server: %s\n' "$LOG_FILE"
  exit 0
fi

if (( $# < 7 )); then
  usage
  exit 2
fi

RUN_ID=$1
WEIGHTS=$2
COCO_ROOT=$3
TRAIN_SCORE_IDS=$4
LATENCY_IDS=$5
FROZEN_FEATURE_PROTOCOL=$6
shift 6
BUDGET_RATIOS=("$@")

REPO_ROOT=${PMDETR_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
CONDA_BIN=${CONDA_BIN:-/home/ardeon/miniconda3/bin/conda}
CONDA_ENV=${CONDA_ENV:-rfrdp}
DEVICE=${DEVICE:-cuda}
SCORE_BATCH_SIZE=${SCORE_BATCH_SIZE:-1}
RUN_ROOT=${RUN_ROOT:-"${REPO_ROOT}/实验结果/agent_runs/${RUN_ID}"}
SCRIPT="${REPO_ROOT}/scripts/run_encoder_motivation.py"

for token in dinov2small fullval ap5000 latency500 rtx4090; do
  if [[ "$RUN_ID" != *"$token"* ]]; then
    printf 'RUN_ID must explicitly include token %s: %s\n' "$token" "$RUN_ID" >&2
    exit 2
  fi
done
if [[ ! "$RUN_ID" =~ [0-9]{8}T[0-9]{4} ]]; then
  printf 'RUN_ID must include an Asia/Shanghai timestamp like YYYYMMDDTHHMM: %s\n' "$RUN_ID" >&2
  exit 2
fi

for input in "$WEIGHTS" "$TRAIN_SCORE_IDS" "$LATENCY_IDS" "$FROZEN_FEATURE_PROTOCOL"; do
  if [[ ! -f "$input" ]]; then
    printf 'Required input file not found: %s\n' "$input" >&2
    exit 2
  fi
done
if [[ ! -d "$COCO_ROOT" || ! -f "${COCO_ROOT}/annotations/instances_train2017.json" || ! -f "${COCO_ROOT}/annotations/instances_val2017.json" ]]; then
  printf 'COCO_ROOT must contain train2017 and val2017 annotations: %s\n' "$COCO_ROOT" >&2
  exit 2
fi
if [[ ! -x "$CONDA_BIN" ]]; then
  printf 'Conda executable not found: %s\n' "$CONDA_BIN" >&2
  exit 2
fi
if [[ -e "$RUN_ROOT" ]]; then
  printf 'Run directory already exists; refusing to overwrite: %s\n' "$RUN_ROOT" >&2
  exit 2
fi
declare -A seen_budget_tokens=()
for ratio in "${BUDGET_RATIOS[@]}"; do
  if ! awk -v ratio="$ratio" 'BEGIN { value = ratio + 0; exit !(value > 0 && value < 1) }'; then
    printf 'Budget ratio must be a number in (0, 1): %s\n' "$ratio" >&2
    exit 2
  fi
  token=$(awk -v ratio="$ratio" 'BEGIN { printf "%g", ratio * 100 }' | sed 's/\./p/')
  if [[ -n "${seen_budget_tokens[$token]+x}" ]]; then
    printf 'Budget ratios collide at the run directory token %s.\n' "$token" >&2
    exit 2
  fi
  seen_budget_tokens[$token]=1
done

mkdir -p "$RUN_ROOT/config" "$RUN_ROOT/logs"
cp -- "$TRAIN_SCORE_IDS" "$RUN_ROOT/config/train_score_image_ids.json"
cp -- "$LATENCY_IDS" "$RUN_ROOT/config/latency_image_ids.json"
cp -- "$FROZEN_FEATURE_PROTOCOL" "$RUN_ROOT/config/frozen_feature_protocol.json"

printf 'run_id=%s\nrepo=%s\nweights=%s\ncoco=%s\ndevice=%s\nconda_env=%s\nscoring_ids=%s\nlatency_ids=%s\nfeature_protocol=%s\nratios=%s\n' \
  "$RUN_ID" "$REPO_ROOT" "$WEIGHTS" "$COCO_ROOT" "$DEVICE" "$CONDA_ENV" \
  "$RUN_ROOT/config/train_score_image_ids.json" "$RUN_ROOT/config/latency_image_ids.json" \
  "$RUN_ROOT/config/frozen_feature_protocol.json" "${BUDGET_RATIOS[*]}" \
  > "$RUN_ROOT/manifest.txt"
: > "$RUN_ROOT/commands.txt"
: > "$RUN_ROOT/exit_codes.tsv"

run_logged() {
  local step=$1
  shift
  local logfile="${RUN_ROOT}/logs/${step}.log"
  {
    printf '%q ' "$@"
    printf '\n'
  } >> "$RUN_ROOT/commands.txt"
  local status=0
  if "$@" > "$logfile" 2>&1; then
    status=0
  else
    status=$?
  fi
  printf '%s\t%s\n' "$step" "$status" >> "$RUN_ROOT/exit_codes.tsv"
  if (( status != 0 )); then
    printf 'Step %s failed with exit code %s; see %s\n' "$step" "$status" "$logfile" >&2
    tail -n 30 "$logfile" >&2
    return "$status"
  fi
  printf 'Step %s completed (exit %s); full log retained on server: %s\n' "$step" "$status" "$logfile"
}

budget_token() {
  awk -v ratio="$1" 'BEGIN { printf "%g", ratio * 100 }' | sed 's/\./p/'
}

run_logged "input_preflight" "$CONDA_BIN" run --no-capture-output -n "$CONDA_ENV" python -c \
  'import json,sys; score=json.load(open(sys.argv[1],encoding="utf-8-sig")); score=score.get("image_ids") if isinstance(score,dict) else score; latency=json.load(open(sys.argv[2],encoding="utf-8-sig")); latency=latency.get("image_ids") if isinstance(latency,dict) else latency; protocol=json.load(open(sys.argv[3],encoding="utf-8-sig")); valid=lambda x,n: isinstance(x,list) and len(x)==n and all(type(v) is int for v in x) and len(set(x))==n; raise SystemExit(0 if isinstance(score,list) and len(score) in (100,200,500) and valid(score,len(score)) and valid(latency,500) and isinstance(protocol,dict) and protocol.get("frozen") is True else "Invalid scoring IDs, latency IDs, or unfrozen feature protocol")' \
  "$RUN_ROOT/config/train_score_image_ids.json" "$RUN_ROOT/config/latency_image_ids.json" \
  "$RUN_ROOT/config/frozen_feature_protocol.json"

first_study=""
first_reference_ap=""
for ratio in "${BUDGET_RATIOS[@]}"; do
  token=$(budget_token "$ratio")
  budget_root="${RUN_ROOT}/budget_${token}pct"
  mkdir -p "$budget_root"
  score_args=()
  ap_args=()
  if [[ -n "$first_study" ]]; then
    score_args+=(--reuse-scores "${first_study}/scores.pth")
    ap_args+=(--reuse-reference-ap "$first_reference_ap")
  fi
  run_logged "${token}pct_budget_plan" "$CONDA_BIN" run --no-capture-output -n "$CONDA_ENV" \
    python -u "$SCRIPT" budget-plan \
      --weights "$WEIGHTS" --coco "$COCO_ROOT" --target-param-ratio "$ratio" --tolerance 4620 \
      --scoring-image-ids "$RUN_ROOT/config/train_score_image_ids.json" \
      --feature-protocol "$RUN_ROOT/config/frozen_feature_protocol.json" \
      --score-batch-size "$SCORE_BATCH_SIZE" \
      ${score_args[@]+"${score_args[@]}"} \
      --run-id "$RUN_ID" --device "$DEVICE" --output "$budget_root/study"
  run_logged "${token}pct_fullval_ap" "$CONDA_BIN" run --no-capture-output -n "$CONDA_ENV" \
    python -u "$SCRIPT" ap-matrix --source-run "$budget_root/study" \
      ${ap_args[@]+"${ap_args[@]}"} \
      --run-id "$RUN_ID" --device "$DEVICE" --output "$budget_root/ap"
  if [[ -z "$first_study" ]]; then
    first_study="$budget_root/study"
    first_reference_ap="$budget_root/ap/reference/ap.json"
  fi
done

for ratio in "${BUDGET_RATIOS[@]}"; do
  token=$(budget_token "$ratio")
  budget_root="${RUN_ROOT}/budget_${token}pct"
  for round_index in 1 2 3; do
    run_logged "${token}pct_latency_round_${round_index}" "$CONDA_BIN" run --no-capture-output -n "$CONDA_ENV" \
      python -u "$SCRIPT" latency-round --source-run "$budget_root/study" \
        --image-ids "$RUN_ROOT/config/latency_image_ids.json" --round-index "$round_index" --warmup 50 \
        --run-id "${RUN_ID}_latency_round_${round_index}" --device "$DEVICE" \
        --output "$budget_root/latency_round_${round_index}"
  done
done

run_logged "final_server_aggregate" "$CONDA_BIN" run --no-capture-output -n "$CONDA_ENV" \
  python -u "$SCRIPT" aggregate --run-root "$RUN_ROOT" --budget-ratios "${BUDGET_RATIOS[@]}" \
    --run-id "$RUN_ID" --device "$DEVICE" --output "$RUN_ROOT/final"

printf '\nCompleted server-side report: %s\n' "$RUN_ROOT/final/report.md"
printf 'Exit-code summary: %s\n' "$RUN_ROOT/exit_codes.tsv"
