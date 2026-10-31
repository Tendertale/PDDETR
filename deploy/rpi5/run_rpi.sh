#!/usr/bin/env bash
# Full RF-DETR edge bench on Raspberry Pi 5.
# Usage (from the extracted bundle root):
#   bash run_rpi.sh [--iters 100] [--warmup 20]
set -euo pipefail
cd "$(dirname "$0")"

ITERS=100
WARMUP=20
THREADS=4
while [[ $# -gt 0 ]]; do
  case "$1" in
    --iters) ITERS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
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

echo "== full bench: all models =="
python bench_rpi.py \
  --models models.json \
  --images images \
  --out "$OUT/full" \
  --threads "$THREADS" \
  --warmup "$WARMUP" \
  --iters "$ITERS"

echo "== thread sweep: stage2_576 fp32 + int8_mixed_v3 =="
python bench_rpi.py \
  --models models.json \
  --out "$OUT/sweep" \
  --threads "$THREADS" \
  --warmup "$WARMUP" \
  --iters "$ITERS" \
  --thread-sweep 1,2,3,4 \
  --sweep-models stage2_576_fp32,stage2_576_int8_mixed_v3

echo "== serial vs pipelined modes (2 rounds): stage2_576 fp32 + int8_mixed_v3 =="
python bench_rpi.py \
  --models models.json \
  --images images \
  --out "$OUT/pipeline_ab" \
  --threads "$THREADS" \
  --warmup "$WARMUP" \
  --iters "$ITERS" \
  --e2e-rounds 2 \
  --only stage2_576_fp32,stage2_576_int8_mixed_v3

echo "== done; results in $OUT =="
