#!/bin/sh
# Full main experiment: 28 server machines x 5 seeds = 140 models, every back end, both splits.
# Takes many hours on a laptop (training + 7 quantized back ends per model); finished runs are
# skipped, so it can be stopped and restarted. Use more processes with WORKERS=n (each uses 3 threads).
#   scripts/run_all.sh            main results (block split) + drift (time split)
#   scripts/run_all.sh nasa       also the NASA SMAP / MSL datasets (telemetry score)
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
N=${WORKERS:-2}
[ -x "$PY" ] || scripts/setup.sh
[ -d data/smd/train ] || scripts/get_smd.sh
export TF_CPP_MIN_LOG_LEVEL=3 CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg  # CPU only; hide TensorFlow GPU probing messages
mkdir -p results/logs
echo "Running with $N processes. Progress: tail -f results/logs/cache_*.log (a line per finished model)"

cache() {  # cache <tag> <cache_scores.py args>: N parallel shards
  tag=$1; shift; i=0
  while [ $i -lt "$N" ]; do
    "$PY" experiments/cache_scores.py "$@" --worker $i --workers "$N" > "results/logs/cache_${tag}_$i.log" 2>&1 &
    i=$((i + 1))
  done
  wait
  echo "$(date +%H:%M) scores done: $tag"
}

cache blocks --protocol blocks
cache time --protocol time
for f in scores_blocks scores_time; do
  "$PY" experiments/e4_methods.py "results/$f" --repeats 20 --workers "$N"
done
if [ "${1:-}" = nasa ]; then
  [ -d data/nasa/train ] || scripts/get_nasa.sh
  cache smap --dataset smap --score telemetry
  cache msl --dataset msl --score telemetry
  for f in scores_smap_blocks_tel scores_msl_blocks_tel; do
    "$PY" experiments/e4_methods.py "results/$f" --repeats 20 --workers "$N"
  done
fi
echo; echo "== main results (block split, no drift)"
"$PY" experiments/summarize_main.py results/e4_scores_blocks.csv
echo; echo "== drift (time split): the host itself is far above alpha here, so compare the excess"
"$PY" experiments/summarize_main.py results/e4_scores_time.csv
