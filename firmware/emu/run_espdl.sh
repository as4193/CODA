#!/usr/bin/env bash
# Stretch goal, one command: run Espressif's ESP-DL runtime with the .espdl model exported by esp-ppq
# on the emulated ESP32-S3 and compare its scores with esp-ppq's simulator (the "espdl-s3" scores).
# Usage: firmware/emu/run_espdl.sh             (about 15 min for 3 machines x 500 probes, after the exports)
#        MACHINES=machine-1-1 M=100 firmware/emu/run_espdl.sh
# Needs: firmware/setup.sh done once; .venv with esp-ppq (requirements.txt). Details: firmware/README.md
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/common.sh"
source "$HERE/esp32s3/qemu.sh"
PORT="${PORT:-45534}"
BUILD="$HOME/Library/Caches/coda-firmware/espdl/esp32s3"   # set in firmware/emu/espdl/platformio.ini

"$ROOT/firmware/.pio-venv/bin/pio" run -d "$HERE/espdl" -j 6 | tail -6
"$PY" "$HERE/esp32s3/make_image.py" "$BUILD"
prepare_models
for m in $MACHINES; do   # export the .espdl model + simulator scores (retrains the cached model; ~2 min each)
  t="$ROOT/models/${m}_seed${SEED}_blocks_b128_espdl-s3"
  if [ ! -f "$t.espdl" ] || [ ! -f "${t}_meta.npz" ]; then
    "$PY" "$HERE/espdl/export_espdl.py" --machine "$m" --seed "$SEED" 2>/dev/null | tail -1 ||
      "$PY" "$HERE/espdl/export_espdl.py" --machine "$m" --seed "$SEED" --threads 3 2>/dev/null | tail -1
  fi
done
start_esp_qemu "$BUILD" "$PORT"
trap 'kill $QEMU 2>/dev/null || true' EXIT
wait_port "$PORT"
wait_board "$PORT"
for m in $MACHINES; do   # 1 CCOUNT tick = 25 instructions, see run_esp32s3.sh
  $KEEP_AWAKE "$PY" "$HERE/espdl/probe_espdl.py" --port "socket://127.0.0.1:$PORT" --machine "$m" --seed "$SEED" \
    --m "$M" --name qemu-esp32s3-espdl --cycle-scale 25 --out "$OUT" 2>/dev/null | grep -v '^  [0-9]*/[0-9]* '
done
