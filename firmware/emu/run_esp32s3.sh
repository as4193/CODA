#!/usr/bin/env bash
# One command: boot the UNCHANGED ESP32-S3 firmware image (firmware/esp32: ESP-IDF + TFLite Micro +
# ESP-NN with its ESP32-S3 assembly kernels) in Espressif's QEMU and run the probe experiment
# through the emulated UART0.
# Usage: firmware/emu/run_esp32s3.sh           (about 30 min for 3 machines x 3 variants x 500 probes)
#        MACHINES=machine-1-1 VARIANTS=int8-pc M=100 firmware/emu/run_esp32s3.sh   (quick check)
# Needs: firmware/setup.sh done once; Espressif QEMU (downloaded here on first use). Details: firmware/README.md
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/common.sh"
source "$HERE/esp32s3/qemu.sh"
PORT="${PORT:-45532}"
BUILD="$HOME/Library/Caches/coda-firmware/esp32/esp32s3"   # set in firmware/esp32/platformio.ini

"$ROOT/firmware/.pio-venv/bin/pio" run -d "$ROOT/firmware/esp32" -j 6 | tail -6
"$PY" "$HERE/esp32s3/make_image.py" "$BUILD"
prepare_models
start_esp_qemu "$BUILD" "$PORT"
trap 'kill $QEMU 2>/dev/null || true' EXIT
wait_port "$PORT"
wait_board "$PORT"
# The firmware reports CCOUNT ticks. In this QEMU, CCOUNT advances at 40 MHz of virtual time (not the
# 240 MHz the firmware configures), and with -icount shift=0 virtual time is 1 ns per executed
# instruction, so 1 tick = 25 instructions. Measured, not assumed: a loop of 2,000,000 instructions
# read 80,105 ticks (firmware/emu/espdl, command CAL; see firmware/README.md).
probe_all "$PORT" --name qemu-esp32s3 --cycle-scale 25
"$PY" "$HERE/summarize.py" qemu-esp32s3
