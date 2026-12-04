#!/bin/sh
# One-command reproduction (also the Docker entry point, see Dockerfile).
#
#   scripts/reproduce.sh paper   (default, minutes) unit tests, then all tables / figure / numbers of the
#                                paper from the tracked aggregates in reports/final/data/ (no data, no
#                                training), checked byte for byte against the committed reports/final/gen/,
#                                then the PDF with tectonic -> reports/final/paper.pdf
#   scripts/reproduce.sh full    (hours) download SMD and NASA (pinned, checksummed), retrain and score every
#                                back end, rerun E4/E5/E6 and the ablations into results/, then rebuild the
#                                paper from results/ (make_final.py; the hardware table comes from
#                                reports/final/data/boards.json, because the board/emulator runs need the
#                                firmware toolchains in firmware/ and docs/emulation.md, not this script)
#   scripts/reproduce.sh test    unit tests only
#
# Env: PY (default: python, or .venv/bin/python if it exists), WORKERS (shards / processes, default 4;
#      every TensorFlow process uses 3 intra-op threads, for which training is bit-reproducible).
set -eu
cd "$(dirname "$0")/.."
if [ -z "${PY:-}" ]; then
  if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python; fi
fi
export PY
export TF_NUM_INTRAOP_THREADS=${TF_NUM_INTRAOP_THREADS:-3}
N=${WORKERS:-4}

tests() {
  "$PY" -m pytest -q tests     # tests that need SMD / NASA skip themselves when data/ is empty
}

gen_check() {  # regenerate reports/final/gen/ and compare with the files it had before
  ref=$(mktemp -d)
  cp reports/final/gen/* "$ref"/
  "$PY" experiments/make_final.py "$@" > "$ref/make_final.log" || { cat "$ref/make_final.log"; exit 1; }
  tail -n 1 "$ref/make_final.log"
  bad=0
  for f in "$ref"/*.tex "$ref"/*.pdf; do
    g=reports/final/gen/$(basename "$f")
    if cmp -s "$f" "$g"; then
      echo "identical  $g"
    elif [ "${f%.pdf}" != "$f" ]; then
      # the figure embeds the Times New Roman font of the machine that made it (macOS); systems without
      # that font fall back to DejaVu Serif, so only the font bytes differ, not the plotted data
      echo "DIFFERENT  $g (figure; expected when Times New Roman is not installed)"
    else
      echo "DIFFERENT  $g"; diff "$f" "$g" | head -20; bad=1
    fi
  done
  rm -rf "$ref"
  [ "$bad" = 0 ] || { echo "generated tables/numbers differ from the committed ones"; return 1; }
}

pdf() {
  (cd reports/final && tectonic -X compile paper.tex)
  echo "paper: reports/final/paper.pdf"
}

shards() {  # shards <cache_scores.py args ...>
  i=0
  while [ "$i" -lt "$N" ]; do
    "$PY" experiments/cache_scores.py "$@" --worker "$i" --workers "$N" &
    i=$((i + 1))
  done
  wait
}

full() {
  [ -f data/smd/train/machine-1-1.txt ] || scripts/get_smd.sh
  [ -f data/nasa/labeled_anomalies.csv ] || scripts/get_nasa.sh
  tests
  # score caches: SMD 28 machines x 5 seeds, blocks and time protocols (finished runs are skipped)
  shards --protocol blocks
  shards --protocol time
  # ablations and NASA (dense / GRU / LSTM, window, width, telemetry score) + ablation_summary.csv
  WORKERS=$N scripts/run_ablations.sh all
  # E4 method comparison on every cache the paper uses (20 probe draws per run)
  for d in scores_blocks scores_time scores_blocks_dense scores_blocks_gru scores_blocks_lstm \
           scores_blocks_w32 scores_blocks_w128 scores_blocks_width16 scores_blocks_width64 \
           scores_smap_blocks_tel scores_msl_blocks_tel; do
    "$PY" experiments/e4_methods.py "results/$d" --repeats 20 --workers "$N"
  done
  # E5 online baseline (time protocol)
  "$PY" experiments/e5_online.py results/scores_time --workers "$N"
  # E6 probe sources (docs/results_probe_sources.md)
  i=0
  while [ "$i" -lt "$N" ]; do
    "$PY" experiments/e6_probe_sources.py gen --seeds 0 1 2 3 4 --worker "$i" --workers "$N" &
    i=$((i + 1))
  done
  wait
  i=0
  while [ "$i" -lt "$N" ]; do
    "$PY" experiments/e6_probe_sources.py feat --seeds 0 1 2 3 4 --worker "$i" --workers "$N" &
    i=$((i + 1))
  done
  wait
  "$PY" experiments/e6_probe_sources.py analyze --workers "$N"
  # paper from results/ (the comparison shows what differs from the committed outputs)
  gen_check || true
  pdf
}

case ${1:-paper} in
  paper) tests; gen_check --from-data; pdf ;;
  full)  full ;;
  test)  tests ;;
  sh|bash) exec /bin/sh ;;
  *) sed -n '2,17p' "$0"; exit 1 ;;
esac
