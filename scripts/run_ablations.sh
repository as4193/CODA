#!/bin/bash
# Ablation and generality runs (other detectors, window lengths, widths, NASA telemetry score).
#
#   scripts/run_ablations.sh cache <study> [<study> ...]   score caches, WORKERS shards each
#   scripts/run_ablations.sh e3 <folder> [<folder> ...]    e3_correction.py, WORKERS at a time
#   scripts/run_ablations.sh base                          baseline links for e3 (see below)
#   scripts/run_ablations.sh extras                        default-model sizes, recurrent back-end probe
#   scripts/run_ablations.sh all                           everything (the runs for the doc did
#                                                          extras last; the order does not matter)
#
# Studies: nasa_tel (SMAP and MSL, telemetry score, seeds 0-4), dense (SMD, seeds 0-4),
#          window (32 and 128, seeds 0-1), gru (seeds 0-2), width (16 and 64, seeds 0-1),
#          lstm (seeds 0-1). All SMD studies use the blocks protocol and all 28 machines.
# Env: PY (default .venv/bin/python), CODA_RESULTS (default results/), WORKERS (default 4;
#      every shard uses 3 TensorFlow threads). Finished runs are skipped, so it resumes.
# "base" links the existing default caches into $CODA_RESULTS/ablation_base/ so that
# e3_correction.py writes its CSVs there and leaves results/e3_scores_*.csv alone.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-.venv/bin/python}
export CODA_RESULTS=${CODA_RESULTS:-$PWD/results}
N=${WORKERS:-4}
LOGS="$CODA_RESULTS/logs_ablations"
mkdir -p "$LOGS"

shards() {  # shards <log tag> <cache_scores.py args ...>
  local tag=$1 i
  shift
  for i in $(seq 0 $((N - 1))); do
    "$PY" experiments/cache_scores.py "$@" --worker "$i" --workers "$N" >> "$LOGS/cache_${tag}_w$i.log" 2>&1 &
  done
  wait
  echo "$(date +%H:%M) cache $tag: $(cat "$LOGS"/cache_"${tag}"_w*.log | grep -c ' done (') runs logged"
}

cache() {
  case $1 in
    nasa_tel) shards smap_tel --dataset smap --score telemetry
              shards msl_tel --dataset msl --score telemetry ;;
    dense)    shards dense --model dense ;;
    window)   shards w32 --window 32 --seeds 0 1
              shards w128 --window 128 --seeds 0 1 ;;
    gru)      shards gru --model gru --seeds 0 1 2 ;;
    width)    shards width16 --width 16 --seeds 0 1
              shards width64 --width 64 --seeds 0 1 ;;
    lstm)     shards lstm --model lstm --seeds 0 1 ;;
    *) echo "unknown study $1"; exit 1 ;;
  esac
}

e3() {  # e3 <folder under $CODA_RESULTS> ...
  local f
  for f in "$@"; do echo "$f"; done | xargs -P "$N" -I{} sh -c \
    '"$0" experiments/e3_correction.py "$CODA_RESULTS/{}" > "$1/e3_$(echo {} | tr / _).log" 2>&1' "$PY" "$LOGS"
  echo "$(date +%H:%M) e3 done: $*"
}

base() {
  mkdir -p "$CODA_RESULTS/ablation_base"
  local d
  for d in scores_blocks scores_smap_blocks scores_msl_blocks; do
    [ -e "$CODA_RESULTS/ablation_base/$d" ] || ln -s "../$d" "$CODA_RESULTS/ablation_base/$d"
  done
}

extras() {  # model sizes of the default detector (the old caches do not store them); recurrent back-end probe
  "$PY" experiments/cache_scores.py --machines machine-3-11 --seeds 0 \
    --results "$CODA_RESULTS/ablation_base/default_rerun" > "$LOGS/default_rerun.log" 2>&1 &
  "$PY" experiments/probe_recurrent_backends.py > "$LOGS/probe_recurrent_backends.log" 2>&1 &
  wait
  echo "$(date +%H:%M) extras done"
}

cmd=${1:-}
[ $# -gt 0 ] && shift
case $cmd in
  cache) for s in "$@"; do cache "$s"; done ;;
  e3)    e3 "$@" ;;
  base)  base ;;
  extras) extras ;;
  all)
    base
    extras
    cache nasa_tel
    e3 scores_smap_blocks_tel scores_msl_blocks_tel ablation_base/scores_blocks \
       ablation_base/scores_smap_blocks ablation_base/scores_msl_blocks
    cache dense; cache window
    e3 scores_blocks_dense scores_blocks_w32 scores_blocks_w128
    cache gru; cache width; cache lstm
    e3 scores_blocks_gru scores_blocks_width16 scores_blocks_width64 scores_blocks_lstm
    "$PY" experiments/summarize_ablations.py ;;
  *) sed -n '2,19p' "$0"; exit 1 ;;
esac
