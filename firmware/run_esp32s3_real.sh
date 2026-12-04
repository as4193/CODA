#!/usr/bin/env bash
# One command for the REAL ESP32-S3-DevKitC-1 board: flash, measure, compare. Details: docs/esp32s3_real.md
#
#   firmware/run_esp32s3_real.sh [PORT]        PORT is found automatically if not given
#
# What it does:
#   1. flashes the TFLite Micro + ESP-NN firmware (firmware/esp32) and runs 3 machines x 3 TFLite variants
#      x 500 probes  -> results/boards/esp32s3_<machine>_seed0_<variant>.json
#   2. flashes the ESP-DL firmware (firmware/emu/espdl) and runs the 3 machines with the .espdl model
#      -> results/boards/esp32s3-espdl_<machine>_seed0_espdl-s3.json
#   3. prints the summary: real chip vs host TFLite / esp-ppq simulator / QEMU, latency in ms, memory
# Both images are the files that ran in Espressif's QEMU on Dec 3 (docs/emulation.md), byte for byte.
# Safe to run again: finished runs are skipped, the firmware is only flashed if it is not on the board.
#
# Options:
#   --dry-run        print what would be done; touches neither the board nor results/
#   --rehearse       full run against QEMU instead of a board (M=20, results in a temporary folder)
#   --only tflm|espdl   only one of the two firmwares
#   --compare-only   only step 3
#   --force          redo runs that are already finished
#   -h, --help
# Settings (environment): MACHINES="machine-1-1 machine-2-1 machine-3-11"  VARIANTS="int8-pc int8-pt w4a8"
#   SEED=0  M=500  OUT=results/boards  FLASH_BAUD=460800
#   BAUD=115200   fallback if the board does not answer at 921600 baud: flashes the 115200-baud build
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
M_USER="${M:-}"
source "$HERE/emu/common.sh"       # ROOT PY MACHINES VARIANTS SEED M OUT KEEP_AWAKE wait_port
PIOPY="$HERE/.pio-venv/bin/python"
ESPTOOL="$HOME/.platformio/packages/tool-esptoolpy/esptool.py"
CACHE="$HOME/Library/Caches/coda-firmware"
BAUD="${BAUD:-921600}"              # serial speed of the CODA protocol (compiled into the firmware)
case "$BAUD" in
  921600) ENV=esp32s3 ;;
  115200) ENV=esp32s3_115k ;;
  *) echo "ERROR: BAUD must be 921600 or 115200"; exit 64 ;;
esac
BUILD_TFLM="$CACHE/esp32/$ENV"      # build folders are set in firmware/esp32/platformio.ini
BUILD_ESPDL="$CACHE/espdl/$ENV"     # and firmware/emu/espdl/platformio.ini
VALIDATED="$CACHE/validated-qemu-2026-12-03"   # copies of the exact files that ran in QEMU (docs/esp32s3_real.md)
if [ "$ENV" = esp32s3 ] && [ -z "${USE_BUILD:-}" ]; then
  [ -f "$VALIDATED/esp32/firmware.bin" ] && BUILD_TFLM="$VALIDATED/esp32"
  [ -f "$VALIDATED/espdl/firmware.bin" ] && BUILD_ESPDL="$VALIDATED/espdl"
fi
FLASH_BAUD="${FLASH_BAUD:-460800}"

DRY=0 REHEARSE=0 FORCE=0 ONLY=both COMPARE_ONLY=0 PORT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --rehearse) REHEARSE=1 ;;
    --force) FORCE=1 ;;
    --compare-only) COMPARE_ONLY=1 ;;
    --only) shift; ONLY="${1:-}"
            case "$ONLY" in tflm|espdl) ;; *) echo "ERROR: --only needs tflm or espdl"; exit 64 ;; esac ;;
    -h|--help) sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "ERROR: unknown option $1 (see --help)"; exit 64 ;;
    *) [ -z "$PORT" ] || { echo "ERROR: more than one port given: $PORT and $1"; exit 64; }; PORT="$1" ;;
  esac
  shift
done

say()  { printf '\n== %s\n' "$*"; }
die()  { printf '\nERROR: %s\n' "$1" >&2; exit "${2:-1}"; }
run()  { if [ $DRY = 1 ]; then printf '   would run:'; printf ' %q' "$@"; echo; else "$@"; fi; }

DOWNLOAD_HELP="Put the board in download mode by hand: hold the BOOT button, tap RESET (RST/EN), release BOOT."

# ---- 0. checks that do not need the board
[ -x "$PY" ] || die "no Python environment at $PY (see README.md)"
[ -x "$PIOPY" ] && [ -f "$ESPTOOL" ] || die "PlatformIO / esptool not installed: run firmware/setup.sh once"
build_if_missing() {   # $1 project dir, $2 build dir
  if [ ! -f "$2/firmware.bin" ] || [ ! -f "$2/bootloader.bin" ] || [ ! -f "$2/partitions.bin" ]; then
    say "building $1 (first time: several minutes)"
    run "$HERE/.pio-venv/bin/pio" run -d "$1" -e "$ENV" || die "build of $1 failed"
  fi
}
if [ $COMPARE_ONLY = 0 ]; then
  [ $ONLY = espdl ] || build_if_missing "$HERE/esp32" "$BUILD_TFLM"
  [ $ONLY = tflm ]  || build_if_missing "$HERE/emu/espdl" "$BUILD_ESPDL"
fi

if [ $REHEARSE = 1 ]; then
  source "$HERE/emu/esp32s3/qemu.sh"
  [ -n "$M_USER" ] || M=20
  OUT="$(mktemp -d "${TMPDIR:-/tmp}/coda-esp32s3-rehearsal.XXXXXX")"; export OUT
  QPORT="${QPORT:-45536}"; PORT="socket://127.0.0.1:$QPORT"; QEMU=""
  trap '[ -n "$QEMU" ] && kill $QEMU 2>/dev/null' EXIT
  say "REHEARSAL against QEMU: M=$M, results in $OUT (never in results/boards)"
fi
EMU_DIR="${EMU_DIR:-$ROOT/results/boards}"
LOGS="$OUT/esp32s3_logs"

compare() {
  say "summary (also saved to $OUT/esp32s3_summary.md)"
  local n_t=0 n_d=0 m v
  for m in $MACHINES; do n_d=$((n_d + 1)); for v in $VARIANTS; do n_t=$((n_t + 1)); done; done
  [ $ONLY = espdl ] && n_t=0; [ $ONLY = tflm ] && n_d=0
  if [ $DRY = 1 ]; then
    run "$PY" "$HERE/emu/compare_esp32s3_real.py" --dir "$OUT" --emu-dir "$EMU_DIR" --expect $n_t $n_d; return 0
  fi
  "$PY" "$HERE/emu/compare_esp32s3_real.py" --dir "$OUT" --emu-dir "$EMU_DIR" --expect $n_t $n_d | tee "$OUT/esp32s3_summary.md"
  return "${PIPESTATUS[0]}"
}
if [ $COMPARE_ONLY = 1 ]; then compare; exit $?; fi

# ---- 1. which runs are left
is_done() { [ $FORCE = 0 ] && "$PY" "$HERE/esp32s3_real.py" done "$1" "$M" "$2"; }
TODO_TFLM=() TODO_ESPDL=()
for m in $MACHINES; do
  if [ $ONLY != espdl ]; then
    for v in $VARIANTS; do
      is_done "$OUT/esp32s3_${m}_seed${SEED}_${v}.json" esp32s3 || TODO_TFLM+=("$m $v")
    done
  fi
  if [ $ONLY != tflm ]; then
    is_done "$OUT/esp32s3-espdl_${m}_seed${SEED}_espdl-s3.json" esp32s3-espdl || TODO_ESPDL+=("$m")
  fi
done
say "to do: ${#TODO_TFLM[@]} TFLite Micro run(s), ${#TODO_ESPDL[@]} ESP-DL run(s) (M=$M probes each; finished runs are skipped)"
if [ ${#TODO_TFLM[@]} = 0 ] && [ ${#TODO_ESPDL[@]} = 0 ]; then compare; exit $?; fi

# ---- 2. models (host side, no board needed)
if [ $DRY = 0 ]; then
  # models/ is used as it is (the same files the QEMU runs used); only missing models are built
  MISSING="$("$PY" "$HERE/esp32s3_real.py" models "$EMU_DIR" "$SEED" $MACHINES)" || die "model check failed"
  if [ -n "$MISSING" ]; then
    "$PY" "$ROOT/scripts/coda_models.py" --machines $MISSING --seed "$SEED" 2>/dev/null ||
      die "could not build the TFLite models (scripts/coda_models.py)"
  fi
  for m in $MACHINES; do
    [ ${#TODO_ESPDL[@]} = 0 ] && break
    t="$ROOT/models/${m}_seed${SEED}_blocks_b128_espdl-s3"
    if [ ! -f "$t.espdl" ] || [ ! -f "${t}_meta.npz" ]; then
      say "exporting the ESP-DL model for $m (about 2 min)"
      "$PY" "$HERE/emu/espdl/export_espdl.py" --machine "$m" --seed "$SEED" 2>/dev/null | tail -1 ||
        "$PY" "$HERE/emu/espdl/export_espdl.py" --machine "$m" --seed "$SEED" --threads 3 2>/dev/null | tail -1 ||
        die "ESP-DL export failed for $m"
    fi
  done
fi

# ---- 3. serial port
if [ $REHEARSE = 0 ]; then
  if [ $DRY = 1 ]; then
    PORT="$("$PY" "$HERE/esp32s3_real.py" port $PORT 2>/dev/null)" || PORT="/dev/cu.usbserial-XXXX"
    echo "   port: $PORT$([ "$PORT" = /dev/cu.usbserial-XXXX ] && echo '  (no board connected now; placeholder)')"
  else
    PORT="$("$PY" "$HERE/esp32s3_real.py" port $PORT)" || exit 2
    say "board on $PORT"
    mkdir -p "$LOGS"
  fi
fi

# ---- flashing
esptool() { "$PIOPY" "$ESPTOOL" --chip esp32s3 --port "$PORT" "$@"; }
whoami() { "$PY" "$HERE/esp32s3_real.py" whoami "$PORT" "$BAUD" 2>/dev/null; }

flash_once() {   # $1 build dir, $2 baud, $3 log
  esptool --baud "$2" --before default_reset --after hard_reset write_flash -z \
    --flash_mode keep --flash_freq keep --flash_size detect \
    0x0 "$1/bootloader.bin" 0x8000 "$1/partitions.bin" 0x10000 "$1/firmware.bin" 2>&1 | tee "$3"
  return "${PIPESTATUS[0]}"
}

# ensure_firmware <tflm|espdl>: make sure this firmware is the one running on the board
ensure_firmware() {
  local kind="$1" build want who
  if [ "$kind" = tflm ]; then build="$BUILD_TFLM"; want="esp-nn"; else build="$BUILD_ESPDL"; want="esp-dl"; fi
  if [ $DRY = 1 ]; then
    echo "   flash $kind firmware unless it already answers on the board:"
    run "$PIOPY" "$ESPTOOL" --chip esp32s3 --port "$PORT" --baud "$FLASH_BAUD" --before default_reset --after hard_reset \
      write_flash -z --flash_mode keep --flash_freq keep --flash_size detect \
      0x0 "$build/bootloader.bin" 0x8000 "$build/partitions.bin" 0x10000 "$build/firmware.bin"
    return 0
  fi
  if [ $REHEARSE = 1 ]; then   # "flashing" = boot this image in QEMU
    [ -n "$QEMU" ] && { kill $QEMU 2>/dev/null; wait $QEMU 2>/dev/null; }
    "$PY" "$HERE/emu/esp32s3/make_image.py" "$build" >/dev/null || die "make_image failed"
    start_esp_qemu "$build" "$QPORT"; wait_port "$QPORT" || die "QEMU did not start"
    for _ in $(seq 1 30); do who="$(whoami)" && break; sleep 2; done
    case "$who" in *"$want"*) echo "   QEMU runs: $who"; return 0 ;; *) die "QEMU firmware did not answer ($who)" ;; esac
  fi
  who="$(whoami)" || who=""
  case "$who" in *"$want"*) echo "   firmware already on the board: $who"; return 0 ;; esac
  say "flashing the $kind firmware to $PORT"
  echo "   image: $build/firmware.bin ($(wc -c < "$build/firmware.bin" | tr -d ' ') bytes, sha256 $(shasum -a 256 "$build/firmware.bin" | cut -c1-16)...)"
  local log="$LOGS/flash_$kind.log" ok=1
  shasum -a 256 "$build"/bootloader.bin "$build"/partitions.bin "$build"/firmware.bin > "$LOGS/flashed_$kind.sha256"
  flash_once "$build" "$FLASH_BAUD" "$log" && ok=0
  if [ $ok != 0 ]; then
    echo; echo "   flashing at $FLASH_BAUD baud failed; trying 115200 baud"
    flash_once "$build" 115200 "$log" && ok=0
  fi
  if [ $ok != 0 ] && [ -t 0 ]; then
    echo; echo "$DOWNLOAD_HELP"; echo "Then press Enter here."; read -r _
    flash_once "$build" 115200 "$log" && ok=0
  fi
  [ $ok = 0 ] || die "could not flash the board (log: $log).
$DOWNLOAD_HELP Then run the same command again.
Also check: the cable is a data cable and sits in the socket labelled UART/COM; no other program (serial
monitor, Arduino IDE, screen) has $PORT open." 3
  sleep 1
  who="$(whoami)" || who=""
  if [ -z "$who" ] && [ -t 0 ]; then
    echo; echo "The firmware does not answer yet. Tap the RESET (RST/EN) button on the board once, then press Enter."
    read -r _; sleep 1; who="$(whoami)" || who=""
  fi
  case "$who" in
    *"$want"*) echo "   firmware is running: $who" ;;
    *) die "flashed, but the $kind firmware does not answer on $PORT at $BAUD baud (got: '${who:-nothing}').
Tap RESET on the board and run the same command again. If it still fails, use the slower build:
  BAUD=115200 firmware/run_esp32s3_real.sh $PORT
More: docs/esp32s3_real.md (Troubleshooting)." 4 ;;
  esac
}

# probe <label> <command...>: run one probe set, up to 3 tries, progress lines hidden
probe() {
  local label="$1" try; shift
  if [ $DRY = 1 ]; then run "$@"; return 0; fi
  for try in 1 2 3; do
    echo "-- $label (try $try)"
    if $KEEP_AWAKE "$@" 2>"$LOGS_ERR" | grep -v '^  [0-9]*/[0-9]* '; [ "${PIPESTATUS[0]}" = 0 ]; then return 0; fi
    echo "   failed: $(tail -1 "$LOGS_ERR")"; sleep 2
  done
  return 1
}
if [ $DRY = 0 ]; then mkdir -p "$LOGS"; fi
LOGS_ERR="$LOGS/last_probe_stderr.log"
RESET_FLAG="--esp-reset"; [ $REHEARSE = 1 ] && RESET_FLAG=""
FAILED=0

# ---- 4. TFLite Micro + ESP-NN
if [ ${#TODO_TFLM[@]} -gt 0 ]; then
  say "firmware 1 of 2: TFLite Micro + ESP-NN"
  ensure_firmware tflm
  if [ $DRY = 0 ] && [ $REHEARSE = 0 ] && [ ! -s "$LOGS/chip.log" ]; then   # chip, flash size, PSRAM (for the record)
    esptool --baud 115200 flash_id > "$LOGS/chip.log" 2>&1 || true
    grep -E "Chip is|Features|Crystal|MAC|flash size|Flash type" "$LOGS/chip.log" | sed 's/^/   /'
    sleep 1
  fi
  for mv in "${TODO_TFLM[@]}"; do
    set -- $mv
    probe "esp32s3 $1 $2" "$PY" "$ROOT/scripts/board_probe.py" --port "$PORT" --machine "$1" --seed "$SEED" \
      --variant "$2" --m "$M" --name esp32s3 --out "$OUT" --baud "$BAUD" $RESET_FLAG || { FAILED=$((FAILED + 1)); echo "   GIVING UP on $1 $2"; }
  done
fi

# ---- 5. ESP-DL
if [ ${#TODO_ESPDL[@]} -gt 0 ]; then
  say "firmware 2 of 2: ESP-DL runtime"
  ensure_firmware espdl
  CLOCK_FLAG="--clock-check"; [ $REHEARSE = 1 ] && CLOCK_FLAG=""
  for m in "${TODO_ESPDL[@]}"; do
    probe "esp32s3-espdl $m" "$PY" "$HERE/emu/espdl/probe_espdl.py" --port "$PORT" --machine "$m" --seed "$SEED" \
      --m "$M" --name esp32s3-espdl --out "$OUT" --baud "$BAUD" $RESET_FLAG $CLOCK_FLAG || { FAILED=$((FAILED + 1)); echo "   GIVING UP on $m"; }
  done
fi

# ---- 6. summary
compare; RC=$?
if [ $FAILED -gt 0 ]; then
  die "$FAILED run(s) failed (last error: $LOGS_ERR). Run the same command again: finished runs are skipped." 5
fi
[ $DRY = 1 ] && { echo; echo "dry run: nothing was flashed or written."; exit 0; }
exit $RC
