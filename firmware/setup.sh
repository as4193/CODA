#!/usr/bin/env bash
# One-time setup + build of the CODA firmware. Usage: firmware/setup.sh [stm32] [rp2350] [esp32]
# (no argument: all three). Emulators only: firmware/setup.sh rp2350 esp32
set -euo pipefail
cd "$(dirname "$0")"
if [ -z "${UV_CACHE_DIR:-}" ] && ! { mkdir -p "$HOME/.cache/uv" 2>/dev/null && [ -w "$HOME/.cache/uv" ]; }; then
  export UV_CACHE_DIR="$PWD/../.uv-cache"
fi
if [ ! -x .pio-venv/bin/pio ]; then
  if command -v uv >/dev/null; then
    uv venv --python 3.11 .pio-venv
    uv pip install --python .pio-venv/bin/python "platformio==6.2.0"
  else
    python3 -m venv .pio-venv && .pio-venv/bin/pip install "platformio==6.2.0"
  fi
fi
[ -f lib/tflm/library.json ] || ../scripts/fetch_tflm.sh
BOARDS=("$@"); [ ${#BOARDS[@]} -gt 0 ] || BOARDS=(stm32 rp2350 esp32)
for p in "${BOARDS[@]}"; do
  echo "=== building $p ==="
  .pio-venv/bin/pio run -d "$p"
done
