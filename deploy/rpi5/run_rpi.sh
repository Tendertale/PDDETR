#!/usr/bin/env bash
# Full RF-DETR edge bench on Raspberry Pi 5.
# Usage (from the extracted bundle root):
#   bash run_rpi.sh [--iters 100] [--warmup 20]
set -euo pipefail
cd "$(dirname "$0")"

ITERS=100
WARMUP=20
THREADS=3
WORKER_CORES=1,2,3
READER_CORE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --iters) ITERS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --worker-cores) WORKER_CORES="$2"; shift 2 ;;
    --reader-core) READER_CORE="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 1 ;;
  esac
done

VENV=.venv-rpi
if [[ ! -d "$VENV" ]]; then
  python3 -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
pip install --upgrade pip
pip install -r requirements-rpi.txt

OUT="bench_out_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"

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
  --iters "$ITERS"

echo "== thread sweep: stage2_576_int8_dynamic (1,2,3 on isolated cores + 4 shared) =="
python bench_rpi.py \
  --models models.json \
  --out "$OUT/sweep" \
  --threads "$THREADS" \
  --worker-cores none \
  --warmup "$WARMUP" \
  --iters "$ITERS" \
  --thread-sweep 1,2,3,4 \
  --sweep-models stage2_576_int8_dynamic,stage2_576_int8_mixed_v3

echo "== pipeline isolation A/B (pinned31 vs shared4 vs shared4_nospin) =="
python bench_rpi.py \
  --models models.json \
  --images images \
  --out "$OUT/pipeline_ab" \
  --threads 4 \
  --worker-cores none \
  --warmup "$WARMUP" \
  --iters "$ITERS" \
  --e2e-rounds 1 \
  --only stage2_576_int8_dynamic,stage2_576_fp32

echo "== done; results in $OUT =="
