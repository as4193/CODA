"""Build the files Espressif's QEMU needs from an ESP-IDF build directory:
  qemu_flash.bin  the whole SPI flash: bootloader @0x0, partition table @0x8000, app @0x10000,
                  rest 0xFF (what `esptool merge_bin --fill-flash-size` / `idf.py qemu` produce)
  qemu_efuse.bin  blank eFuses, chip revision v0.3 (same bytes as ESP-IDF tools/idf_py_actions/qemu_ext.py)
The flash size is taken from the bootloader image header (8 MB for the DevKitC-1 N8 build): ESP-IDF
aborts at boot if the flash chip is smaller than the header says.
Usage: make_image.py <build_dir>     (build_dir holds bootloader.bin partitions.bin firmware.bin)
"""
import sys
from pathlib import Path

d = Path(sys.argv[1])
mb = 1 << ((d / "bootloader.bin").read_bytes()[3] >> 4)  # header byte 3, high nibble: 0=1MB 1=2MB 2=4MB 3=8MB
img = bytearray(b"\xff" * (mb << 20))
for off, name in ((0x0, "bootloader.bin"), (0x8000, "partitions.bin"), (0x10000, "firmware.bin")):
    b = (d / name).read_bytes()
    assert off + len(b) <= len(img), f"{name} does not fit in {mb} MB"
    img[off:off + len(b)] = b
(d / "qemu_flash.bin").write_bytes(img)
efuse = bytearray(1024)
efuse[38] = 0x0C
(d / "qemu_efuse.bin").write_bytes(efuse)
print(f"wrote {d}/qemu_flash.bin ({mb} MB) and qemu_efuse.bin")
