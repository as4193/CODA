# Espressif QEMU for the ESP32-S3 (sourced by the run scripts). Pinned release; downloaded on first use.
ESP_QEMU_TAG=esp-develop-9.2.2-20261109
ESP_QEMU_TAR=qemu-xtensa-softmmu-esp_develop_9.2.2_20261109-aarch64-apple-darwin.tar.xz
ESP_QEMU_SHA256=35d0b68908c90697f997543e0c604d4462b46abff7c4bcb07ba513dcc300c792
ESP_QEMU_DIR="$HOME/Library/Caches/coda-firmware/qemu-esp"
ESP_QEMU="$ESP_QEMU_DIR/qemu/bin/qemu-system-xtensa"
# The prebuilt binary looks for libSDL2 under Homebrew's sdl2-compat name; plain sdl2 works too.
export DYLD_FALLBACK_LIBRARY_PATH="/opt/homebrew/opt/sdl2-compat/lib:/opt/homebrew/opt/sdl2/lib:/opt/homebrew/lib"

get_esp_qemu() {
  [ -x "$ESP_QEMU" ] && return 0
  [ "$(uname -sm)" = "Darwin arm64" ] || { echo "edit ESP_QEMU_TAR in $BASH_SOURCE for your OS"; return 1; }
  mkdir -p "$ESP_QEMU_DIR"
  curl -fsSL -o "$ESP_QEMU_DIR/$ESP_QEMU_TAR" \
    "https://github.com/espressif/qemu/releases/download/$ESP_QEMU_TAG/$ESP_QEMU_TAR"
  echo "$ESP_QEMU_SHA256  $ESP_QEMU_DIR/$ESP_QEMU_TAR" | shasum -a 256 -c -
  tar -xf "$ESP_QEMU_DIR/$ESP_QEMU_TAR" -C "$ESP_QEMU_DIR"
  "$ESP_QEMU" --version >/dev/null || { echo "QEMU does not start: brew install pixman libgcrypt sdl2"; return 1; }
}

# start_esp_qemu <build_dir with qemu_flash.bin + qemu_efuse.bin> <tcp port>; sets $QEMU (pid).
# Same arguments as ESP-IDF's `idf.py qemu` (tools/idf_py_actions/qemu_ext.py), plus:
#   -icount shift=0  virtual time = 1 ns per executed instruction (deterministic instruction counts)
start_esp_qemu() {
  get_esp_qemu
  "$ESP_QEMU" -M esp32s3 -m 4M -nographic -monitor none -icount shift=0 \
    -drive "file=$1/qemu_flash.bin,if=mtd,format=raw" \
    -drive "file=$1/qemu_efuse.bin,if=none,format=raw,id=efuse" \
    -global driver=nvram.esp32s3.efuse,property=drive,value=efuse \
    -global driver=timer.esp32s3.timg,property=wdt_disable,value=true \
    -serial "tcp:127.0.0.1:$2,server=on,wait=off" &
  QEMU=$!
}
