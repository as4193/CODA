# Shared by run_cortex_m33.sh and run_esp32s3.sh (sourced). Settings (environment variables):
#   MACHINES="machine-1-1 machine-2-1 machine-3-11"  SEED=0  VARIANTS="int8-pc int8-pt w4a8"  M=500
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="$ROOT/.venv/bin/python"
MACHINES="${MACHINES:-machine-1-1 machine-2-1 machine-3-11}"
VARIANTS="${VARIANTS:-int8-pc int8-pt w4a8}"
SEED="${SEED:-0}"
M="${M:-500}"
export OUT="${OUT:-$ROOT/results/boards}"
# macOS: do not let the Mac go to sleep in the middle of a run
KEEP_AWAKE=""; command -v caffeinate >/dev/null && KEEP_AWAKE="caffeinate -i"

# Make sure models/ holds the same trained models as the score cache in results/ (see scripts/coda_models.py).
prepare_models() {
  "$PY" "$ROOT/scripts/coda_models.py" --machines $MACHINES --seed "$SEED" 2>/dev/null
}

# Wait until something listens on TCP port $1 (the emulator's serial port).
wait_port() {
  for _ in $(seq 1 100); do
    if nc -z 127.0.0.1 "$1" 2>/dev/null; then return 0; fi
    sleep 0.2
  done
  echo "emulator did not open port $1"; return 1
}

# Wait until the firmware answers the INFO command on TCP port $1 (booting under -icount takes a while).
wait_board() {
  "$PY" - "$1" "$ROOT/scripts" <<'PYEOF'
import sys, time
sys.path.insert(0, sys.argv[2])
from coda_serial import Board, BoardError
for _ in range(40):
    try:
        b = Board(f"socket://127.0.0.1:{sys.argv[1]}")
        print(f"emulated board is up: {b.info['board']} ({b.info['backend']})")
        b.close()
        sys.exit(0)
    except (BoardError, OSError):
        time.sleep(2)
sys.exit("the emulated board never answered")
PYEOF
}

# Run board_probe.py for every machine x variant against the emulated board on TCP port $1.
# Extra arguments ($2...) are passed to board_probe.py (e.g. --name qemu-esp32s3).
probe_all() {
  local port="$1" m v
  shift
  for m in $MACHINES; do
    for v in $VARIANTS; do
      $KEEP_AWAKE "$PY" "$ROOT/scripts/board_probe.py" --port "socket://127.0.0.1:$port" --machine "$m" --seed "$SEED" \
        --variant "$v" --m "$M" --out "$OUT" "$@" 2>/dev/null | grep -v '^  [0-9]*/[0-9]* '
    done
  done
}
