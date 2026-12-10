#!/bin/sh
# Quick end-to-end check on ONE server machine (a few minutes on a laptop CPU):
# train the detector, calibrate tau on the host, quantize it with every back end,
# then compare the copied threshold with CODA. Prints the headline table.
#   scripts/demo.sh [machine] [seed]        default: machine-3-11 seed 0
set -e
cd "$(dirname "$0")/.."
MACHINE=${1:-machine-3-11}
SEED=${2:-0}
PY=.venv/bin/python
OUT=results/demo
[ -x "$PY" ] || scripts/setup.sh
[ -d data/smd/train ] || scripts/get_smd.sh
export TF_CPP_MIN_LOG_LEVEL=3 CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg  # CPU only; hide TensorFlow GPU probing messages
mkdir -p "$OUT"
echo "== 1/3 train + calibrate + quantize: $MACHINE seed $SEED (about 2 minutes; details in $OUT/log.txt)"
if ! "$PY" experiments/cache_scores.py --machines "$MACHINE" --seeds "$SEED" --results "$OUT" > "$OUT/log.txt" 2>&1; then
  tail -30 "$OUT/log.txt"; echo "demo: step 1 failed, full log in $OUT/log.txt"; exit 1
fi
echo "== 2/3 copied threshold vs CODA (20 random draws of 500 probes)"
"$PY" experiments/e4_methods.py "$OUT/scores_blocks" --repeats 20 --workers 1
echo "== 3/3 summary"
"$PY" experiments/summarize_main.py "$OUT/e4_scores_blocks.csv"
