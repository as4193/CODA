#!/usr/bin/env bash
# Is the code in the emulated Cortex-M33 build the same machine code as in the Pico 2 build?
# Compares the disassembly (with relocations) of every TFLM / CMSIS-NN / firmware-common object
# file of firmware/rp2350 (PlatformIO build) with firmware/emu/cortex_m33/build.
# Usage: firmware/emu/cortex_m33/compare_with_pico.sh      (after building both)
set -euo pipefail
cd "$(dirname "$0")"
OD="${TC:-$HOME/.platformio/packages/toolchain-rp2040-earlephilhower/bin/arm-none-eabi-}objdump"
PICO=../../rp2350/.pio/build/pico2
[ -d "$PICO" ] || { echo "build the Pico firmware first: firmware/.pio-venv/bin/pio run -d firmware/rp2350"; exit 1; }
dis() { "$OD" -d -r "$1" | tail -n +3; }   # all code sections; drop the file-name header
same=0; diff=0; missing=0
while IFS= read -r emu; do
  rel="${emu#build/}"                     # lib/tflm/... or common/...
  case "$rel" in
    lib/tflm/*) pico=$(ls "$PICO"/lib*/tflm/"${rel#lib/tflm/}" 2>/dev/null | head -1) ;;
    common/*)   pico=$(ls "$PICO"/lib*/common/"${rel#common/}" 2>/dev/null | head -1) ;;
    *) continue ;;
  esac
  if [ -z "${pico:-}" ]; then missing=$((missing+1)); echo "not in the Pico build: $rel"; continue; fi
  if [ "$(dis "$emu" | shasum)" = "$(dis "$pico" | shasum)" ]; then same=$((same+1));
  else diff=$((diff+1)); echo "DIFFERENT: $rel"; fi
done < <(find build/lib build/common -name '*.o' | sort)
echo "object files with identical machine code: $same; different: $diff; missing on the Pico side: $missing"
