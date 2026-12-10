#!/usr/bin/env bash
# One command: build the CODA firmware for an emulated Cortex-M33 (the Pico 2's CPU core), boot it
# in QEMU (machine mps2-an505), and run the probe experiment through the emulated UART.
# Usage: firmware/emu/run_cortex_m33.sh        (about 40 min for 3 machines x 3 variants x 500 probes)
#        MACHINES=machine-1-1 VARIANTS=int8-pc M=100 firmware/emu/run_cortex_m33.sh   (quick check)
# Needs: brew install qemu; firmware/setup.sh done once (compiler + TFLM tree). Details: firmware/README.md
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/common.sh"
PORT="${PORT:-45505}"
command -v qemu-system-arm >/dev/null || { echo "qemu-system-arm not found: brew install qemu"; exit 1; }

make -C "$HERE/cortex_m33" -j6
prepare_models
# -icount shift=0: virtual time = 1 ns per executed instruction (deterministic instruction counts)
qemu-system-arm -M mps2-an505 -cpu cortex-m33 -nographic -monitor none -icount shift=0 \
  -kernel "$HERE/cortex_m33/coda_m33.elf" -serial "tcp:127.0.0.1:$PORT,server=on,wait=off" &
QEMU=$!
trap 'kill $QEMU 2>/dev/null || true' EXIT
wait_port "$PORT"
probe_all "$PORT"
"$PY" "$HERE/summarize.py" qemu-cortex-m33
