#!/usr/bin/env bash
# Full RF-DETR edge bench on Raspberry Pi 5.
# Usage (from the extracted bundle root):
#   bash run_rpi.sh [--iters 100] [--warmup 20] [--e0] [--only m1,m2]
set -euo pipefail
cd "$(dirname "$0")"

ITERS=100
WARMUP=20
THREADS=3
WORKER_CORES=1,2,3
READER_CORE=0
MODE="full"
ONLY=""
SWEEP_MODELS=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --iters) ITERS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --worker-cores) WORKER_CORES="$2"; shift 2 ;;
    --reader-core) READER_CORE="$2"; shift 2 ;;
    --e0) MODE="e0"; shift ;;
    --only) ONLY="$2"; shift 2 ;;
    --sweep-models) SWEEP_MODELS="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 1 ;;
  esac
done

VENV=.venv-rpi
if [[ ! -d "$VENV" ]]; then
  python3 -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
if ! python -c "import onnxruntime, cv2, numpy, PIL; assert onnxruntime.__version__ == '1.28.0'" >/dev/null 2>&1; then
  if [[ -d /home/ubuntu/wheels ]]; then
    pip install --no-index --find-links /home/ubuntu/wheels -r requirements-rpi.txt
  else
    pip install --upgrade pip
    pip install -r requirements-rpi.txt
  fi
fi

OUT="bench_out_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"

python -c "import json, edge_runtime; print(json.dumps(edge_runtime.runtime_info(), indent=2))" | tee "$OUT/runtime_info.json"

ONLY_ARGS=()
if [[ -n "$ONLY" ]]; then
  ONLY_ARGS=(--only "$ONLY")
fi
SWEEP_ARGS=()
if [[ -n "$SWEEP_MODELS" ]]; then
  SWEEP_ARGS=(--sweep-models "$SWEEP_MODELS")
elif [[ -n "$ONLY" ]]; then
  SWEEP_ARGS=(--sweep-models "$ONLY")
fi

if [[ "$MODE" == "e0" ]]; then
  echo "== E0.3: memory bandwidth baseline (1,2,3,4T) =="
  python bench_rpi.py --membw --membw-threads 1,2,3,4 --out "$OUT/membw"

  echo "== E0.1: thread sweep (1,2,3 on isolated $WORKER_CORES; 4 on shared all) =="
  python bench_rpi.py \
    --models models.json \
    --out "$OUT/sweep" \
    --threads 4 \
    --worker-cores "$WORKER_CORES" \
    --warmup "$WARMUP" \
    --iters "$ITERS" \
    --thread-sweep 1,2,3,4 \
    "${SWEEP_ARGS[@]}"

  echo "== E0.2: ORT operator/module profile (t=1,2,3 isolated; t=4 shared) =="
  python bench_rpi.py \
    --models models.json \
    --out "$OUT/profile" \
    --profile \
    --profile-threads 1,2,3,4 \
    --worker-cores "$WORKER_CORES" \
    --warmup 10 \
    --iters 30 \
    "${ONLY_ARGS[@]}"

  AB_IMG_ARGS=()
  if [[ -d images ]]; then
    AB_IMG_ARGS=(--images images --e2e-rounds 1)
  fi
  echo "== E0.1b: runtime & core-isolation A/B (Plan 2+2 vs 3+1 vs 4T shared spin/nospin vs denormal0) =="
  python bench_rpi.py --models models.json --out "$OUT/ab_2t_plan22" \
    --threads 2 --worker-cores 2,3 --reader-core "$READER_CORE" \
    --pipeline-modes pinned31 "${AB_IMG_ARGS[@]}" --warmup "$WARMUP" --iters "$ITERS" "${ONLY_ARGS[@]}"
  python bench_rpi.py --models models.json --out "$OUT/ab_3t_pinned_nospin" \
    --threads 3 --worker-cores "$WORKER_CORES" --reader-core "$READER_CORE" \
    --pipeline-modes pinned31 "${AB_IMG_ARGS[@]}" --warmup "$WARMUP" --iters "$ITERS" "${ONLY_ARGS[@]}"
  python bench_rpi.py --models models.json --out "$OUT/ab_4t_shared_nospin" \
    --threads 4 --worker-cores none --pipeline-modes shared4_nospin \
    "${AB_IMG_ARGS[@]}" --warmup "$WARMUP" --iters "$ITERS" "${ONLY_ARGS[@]}"
  python bench_rpi.py --models models.json --out "$OUT/ab_4t_shared_spin" \
    --threads 4 --worker-cores none --spinning --pipeline-modes shared4 \
    "${AB_IMG_ARGS[@]}" --warmup "$WARMUP" --iters "$ITERS" "${ONLY_ARGS[@]}"
  python bench_rpi.py --models models.json --out "$OUT/ab_3t_denormal0" \
    --threads 3 --worker-cores "$WORKER_CORES" --extra-config session.set_denormal_as_zero=1 \
    --warmup "$WARMUP" --iters "$ITERS" "${ONLY_ARGS[@]}"

  echo "== E0 done; results in $OUT =="
  exit 0
fi

echo "== full bench (Plan 3+1 hard core isolation: worker_cores=$WORKER_CORES reader_core=$READER_CORE no-spin) =="
python bench_rpi.py \
  --models models.json \
  --images images \
  --out "$OUT/full" \
  --threads "$THREADS" \
  --worker-cores "$WORKER_CORES" \
  --reader-core "$READER_CORE" \
  --pipeline-modes pinned31 \
  --warmup "$WARMUP" \
  --iters "$ITERS" \
  "${ONLY_ARGS[@]}"

SWEEP_TARGET_ARGS=()
if [[ ${#SWEEP_ARGS[@]} -gt 0 ]]; then
  SWEEP_TARGET_ARGS=("${SWEEP_ARGS[@]}")
else
  AUTO_SWEEP=$(python -c "import json; ms=json.load(open('models.json'))['models']; ordered=sorted(ms, key=lambda m: (0 if 'stage2' in m['name'] else 1, 0 if 'int8_dynamic' in m['name'] else 1)); seen=[]; [seen.append(m['name']) for m in ordered if m.get('precision') in ('fp32','int8_dynamic','int8_mixed_v3') and len(seen)<3]; print(','.join(seen))")
  if [[ -n "$AUTO_SWEEP" ]]; then
    SWEEP_TARGET_ARGS=(--sweep-models "$AUTO_SWEEP")
  fi
fi

if [[ ${#SWEEP_TARGET_ARGS[@]} -gt 0 ]]; then
  echo "== thread sweep (1,2,3 on isolated $WORKER_CORES; 4 on shared all: ${SWEEP_TARGET_ARGS[*]}) =="
  python bench_rpi.py \
    --models models.json \
    --out "$OUT/sweep" \
    --threads "$THREADS" \
    --worker-cores "$WORKER_CORES" \
    --warmup "$WARMUP" \
    --iters "$ITERS" \
    --thread-sweep 1,2,3,4 \
    "${SWEEP_TARGET_ARGS[@]}"
else
  echo "== thread sweep: skipped (no matching fp32/int8_dynamic/int8_mixed_v3 models in models.json) =="
fi

AB_TARGET_ARGS=()
if [[ ${#ONLY_ARGS[@]} -gt 0 ]]; then
  AB_TARGET_ARGS=("${ONLY_ARGS[@]}")
else
  AUTO_AB=$(python -c "import json; ms=json.load(open('models.json'))['models']; ordered=sorted(ms, key=lambda m: (0 if 'stage2_576' in m['name'] else (1 if 'stage2_384' in m['name'] else 2), 0 if 'int8_dynamic' in m['name'] else 1)); picked=[m['name'] for m in ordered if m.get('precision') in ('int8_dynamic','fp32')][:2]; print(','.join(picked))")
  if [[ -n "$AUTO_AB" ]]; then
    AB_TARGET_ARGS=(--only "$AUTO_AB")
  fi
fi

if [[ ${#AB_TARGET_ARGS[@]} -gt 0 ]]; then
  echo "== pipeline isolation A/B (pinned31 vs shared4 vs shared4_nospin: ${AB_TARGET_ARGS[*]}) =="
  python bench_rpi.py \
    --models models.json \
    --images images \
    --out "$OUT/pipeline_ab" \
    --threads 4 \
    --worker-cores none \
    --reader-core "$READER_CORE" \
    --warmup "$WARMUP" \
    --iters "$ITERS" \
    --e2e-rounds 1 \
    "${AB_TARGET_ARGS[@]}"

  echo "== Plan 2+2 check (threads=2 pinned on cores 2,3; Core 0/1 free: ${AB_TARGET_ARGS[*]}) =="
  python bench_rpi.py \
    --models models.json \
    --images images \
    --out "$OUT/plan22" \
    --threads 2 \
    --worker-cores 2,3 \
    --reader-core "$READER_CORE" \
    --pipeline-modes pinned31 \
    --warmup "$WARMUP" \
    --iters "$ITERS" \
    --e2e-rounds 1 \
    "${AB_TARGET_ARGS[@]}"
else
  echo "== pipeline isolation A/B: skipped (no matching int8_dynamic/fp32 models in models.json) =="
fi

echo "== done; results in $OUT =="
