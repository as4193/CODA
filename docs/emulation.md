# Emulated boards

We have one real board (Raspberry Pi Pico 2 W). The other chips are emulated: our real firmware
runs inside a program that executes the chip's machine code one instruction at a time.
All numbers below were produced on Dec 3, 2026 by the commands in this file.

## What runs where

| Target name in `results/boards/` | Emulator | CPU | Code that runs |
|---|---|---|---|
| `qemu-cortex-m33` | QEMU 11.1.4, machine `mps2-an505` | Arm Cortex-M33 (the Pico 2's core) | `firmware/common` + TFLite Micro + CMSIS-NN (DSP kernels) |
| `qemu-esp32s3` | Espressif QEMU `esp-develop-9.2.2-20261109`, machine `esp32s3` | Xtensa LX7 | the unchanged `firmware/esp32` image: ESP-IDF + TFLite Micro + ESP-NN |
| `qemu-esp32s3-espdl` | same | same | `firmware/emu/espdl`: ESP-IDF + Espressif ESP-DL 3.3.15 with the `.espdl` model |

One command per target (from the `coda` folder):
```sh
firmware/emu/run_cortex_m33.sh     # ~25 min: 3 machines x 3 variants x 500 probes
firmware/emu/run_esp32s3.sh        # ~30 min
firmware/emu/run_espdl.sh          # ~12 min (plus ~2 min per machine the first time, to export the model)
```
Each script builds the firmware, starts the emulator, and drives it with the same serial protocol
as a real board (`scripts/board_probe.py --port socket://127.0.0.1:<port>`). Settings:
`MACHINES="machine-1-1" VARIANTS="int8-pc" M=50 firmware/emu/run_cortex_m33.sh`.
Needs `firmware/setup.sh` done once and `brew install qemu`. Espressif's QEMU is downloaded
automatically (checksum pinned in `firmware/emu/esp32s3/qemu.sh`).

## What is real and what is emulated

Real (the same code a board would run):
- Cortex-M33: every TFLite Micro, CMSIS-NN and `firmware/common` object file has **the same machine
  code** as in the Pico 2 build (279 of 279 files, checked by `firmware/emu/cortex_m33/compare_with_pico.sh`).
  Same compiler (GCC 16.1.0 from Arduino-Pico) and same CPU flags
  (`-mcpu=cortex-m33 -march=armv8-m.main+fp+dsp -mfloat-abi=softfp -mcmse -O2 -ffp-contract=off`).
  CMSIS-NN therefore uses its DSP-extension kernels (`smlad`, `sxtb16`), not plain C and not MVE,
  exactly as on the Pico 2.
- ESP32-S3: the flash image is the one `firmware/flash.sh esp32s3` would write to a real board,
  bit for bit (bootloader, partition table, app). ESP-NN is built with its default
  `CONFIG_NN_OPTIMIZED=y`, i.e. the ESP32-S3 assembly kernels. QEMU does emulate the ESP32-S3
  vector instructions (PIE, `EE.*`): during one inference the assembly kernel
  `esp_nn_conv_s8_filter_aligned_input_padded_esp32s3` (16 PIE instructions) is entered 4 times,
  once per Conv2D layer. No ANSI-C fallback was needed. The two TransposeConv layers do not go
  through ESP-NN (no ESP-NN function is entered for them).

Emulated or replaced:
- Cortex-M33: the board around the core is an Arm MPS2 (AN505), not an RP2350. Only
  `firmware/emu/cortex_m33/main.cc`, `startup.c` and the linker script differ from the Pico build:
  UART instead of USB serial, a board timer instead of the DWT cycle counter, no Arduino core.
- ESP32-S3: flash chip, UART, timers and clocks are QEMU models. The flash image is padded to
  8 MB (the size written in the image header; ESP-IDF refuses to boot on a smaller chip).

## What the emulator cannot tell us

- **Time and energy.** QEMU does not model pipelines, caches, flash wait states or clock speed.
  The "cycles" in these JSON files are **executed instruction counts**, not time. Each JSON says so
  (`"emulated": true`, `"timing_note"`). Real latency comes only from the real board.
- Real peripherals: USB, real UART baud rate and errors, flash speed, power, temperature.
- Hardware bugs or differences in silicon. QEMU implements the instruction set as documented.
- Second core, Wi-Fi, interrupts under load: not exercised.

What it does tell us: the integer arithmetic. Scores depend only on that, so a bit-identical score
in the emulator is strong evidence for the chip. It is still not a measurement on the chip.

## Results: scores (seed 0, 500 probes each)

"Identical" = the float32 score from the emulated chip equals the host score bit for bit.

| machine | variant | Cortex-M33: identical to host TFLite | ESP32-S3: identical to host TFLite | mean shift vs FP32 | q_hat (delta = 0.01) |
|---|---|---|---|---|---|
| machine-1-1 | int8-pc | 500/500 | 500/500 | 7.55e-06 | 2.34e-05 |
| machine-1-1 | int8-pt | 500/500 | 500/500 | 8.31e-06 | 1.98e-05 |
| machine-1-1 | w4a8 | 500/500 | 500/500 | 0.000887 | 0.00193 |
| machine-2-1 | int8-pc | 500/500 | 500/500 | 1.01e-05 | 4.02e-05 |
| machine-2-1 | int8-pt | 500/500 | 500/500 | 1.98e-05 | 9.87e-05 |
| machine-2-1 | w4a8 | 500/500 | 500/500 | 0.00136 | 0.00515 |
| machine-3-11 | int8-pc | 500/500 | 500/500 | 6.93e-06 | 2.1e-05 |
| machine-3-11 | int8-pt | 500/500 | 500/500 | 1.36e-05 | 3.73e-05 |
| machine-3-11 | w4a8 | 500/500 | 500/500 | 0.00167 | 0.00233 |

The two targets give the same scores, so shift and q_hat are the same for both.

Read: TFLite Micro with CMSIS-NN (Cortex-M33) and with ESP-NN (ESP32-S3) gives exactly the host
TFLite reference-kernel scores, for all 4,500 + 4,500 windows. This confirms finding 2 in CLAUDE.md
on two instruction sets: boards running the same TFLite model do not differ from each other.

### ESP-DL on the emulated ESP32-S3 (stretch goal)

The `.espdl` model exported by esp-ppq (`src/coda/runtimes.py espdl()`) runs in Espressif's
ESP-DL runtime (PIE kernels) on the emulated chip. Reference = esp-ppq's simulator.

| machine | identical to simulator, one window at a time | identical to the cached simulator scores (one batch) | largest score difference to the cache | int8 outputs that differ from the cache | mean shift vs FP32: chip / cache | q_hat: chip / cache |
|---|---|---|---|---|---|---|
| machine-1-1 | 500/500 | 285/500 | 2.76e-06 | 3,381 of 1,216,000 (up to 2 steps) | 3.301e-05 / 3.303e-05 | 7.879e-05 / 7.906e-05 |
| machine-2-1 | 500/500 | 84/500 | 5.05e-06 | 6,316 of 1,216,000 (up to 3 steps) | 3.917e-05 / 3.921e-05 | 9.626e-05 / 9.456e-05 |
| machine-3-11 | 500/500 | 210/500 | 5.65e-06 | 4,341 of 1,216,000 (up to 2 steps) | 9.473e-05 / 9.478e-05 | 0.001328 / 0.001328 |

Read:
- The chip computes **exactly** what the esp-ppq simulator computes when the simulator is given
  one window at a time: 1,500 of 1,500 scores and all 3,648,000 int8 output values are identical.
- The scores used in the paper so far ("espdl-s3" in `results/scores_blocks`) were simulated with
  all windows in one batch. The simulator works in float32 and rounds, and its result changes
  slightly with the batch: 0.3-0.5% of the int8 outputs move by 1-3 steps. So only 84-285 of 500
  cached scores are bit-identical to the chip. The differences are small: at most 5.7e-06 per
  score; the mean shift changes by less than 0.2% and q_hat by at most 2% (table).
- So the claim "ESP-DL shifts scores more than TFLite" holds on the emulated chip, and the
  cached simulator scores are within 6e-06 of the chip's. On these three machines the mean ESP-DL shift
  is 4.4x, 3.9x and 13.7x the TFLite int8-pc shift (the "~8x" in CLAUDE.md is a fleet average
  that this run does not re-measure).

## Results: size and work per inference

| Target | Flash | Static RAM | Model memory in use | Instructions per `Invoke()` (emulator estimate, not latency) |
|---|---|---|---|---|
| `qemu-cortex-m33` (TFLM + CMSIS-NN) | 187,552 B | 237,788 B | arena 15,220 B | 1,518,800-1,518,850 (same for every window, model and variant) |
| `qemu-esp32s3` (TFLM + ESP-NN) | 402,187 B (incl. ESP-IDF) | 231,512 B | arena 16,428 B | 10,047,550-10,050,425 (varies slightly with the data) |
| `qemu-esp32s3-espdl` (ESP-DL) | 1,273,471 B (incl. ESP-IDF; ESP-DL links every operator) | 38,496 B + 131,072 B upload buffer on the heap | heap 45,876-51,088 B | 361,500-371,925 (medians 362,025-365,200) |
| Pico 2 build, for comparison | 206,432 B | 226,472 B | (not run) | (not run) |
| Pico 2 W build (flashed) | 247,104 B (size of `firmware.bin`, env `pico2w_debug`) | - | see the real-board section | see the real-board section |
| ESP32-S3 TFLM build (flashed) | 404,688 B (size of `firmware.bin`; the QEMU image plus one `uart_set_pin` call, Dec 6) | - | see `results/boards/esp32s3_summary.md` | - |
| ESP32-S3 ESP-DL build (flashed) | 1,276,016 B (size of `firmware.bin`; same change) | - | see `results/boards/esp32s3_summary.md` | - |

- Flash and static RAM come from the build (`size` for the Cortex-M33 ELF: text+data and data+bss;
  PlatformIO's report for the others). Static RAM includes the reserved 64 KB arena, the 128 KB
  model buffer and two 9.7 KB window buffers, so it says little about what the model needs.
- How instructions are counted: QEMU runs with `-icount shift=0`, so its clock advances 1 ns per
  executed instruction, and the firmware reads a timer. Cortex-M33: 20 MHz board timer, 1 tick =
  50 instructions (self-check: a 3,000,000-instruction loop measured 3,000,000). ESP32-S3: the
  CCOUNT register, which in this QEMU runs at 40 MHz, 1 tick = 25 instructions (self-check: a
  2,000,000-instruction loop measured 80,105-80,141 ticks = 24.96 instructions per tick; the
  small excess is timer interrupts, so ESP32-S3 counts are about 0.1-0.2% high).
- ESP32-S3 counts include everything both cores execute during the inference (idle core, tick
  interrupts), which is the "about 0.1-0.2%" above.
- These counts compare the amount of work, not speed. One instruction is not one clock cycle, and
  an ESP32-S3 vector instruction does far more than a Cortex-M33 instruction.

## Models: which ones were run

`models/` held TFLite files from before training was made reproducible (finding 5). They were
moved to `models/_old_nondeterministic/` and rebuilt. The models used here are bit-identical to the
ones behind `results/scores_blocks/`: every JSON carries `"model_matches_score_cache": true`, and
its FP32 and host-TFLite probe scores equal the cached ones.

Training is reproducible for a fixed number of TensorFlow threads, but the weights differ in the
last bits between thread counts. The score cache was made with 3 threads for most machines
(machine-1-1 seed 0 with the default). `scripts/coda_models.py --machines ... --seed 0` rebuilds
with the right setting and checks the result; the run scripts call it.

Old board results made with the pre-fix model were moved to `results/_old_nondeterministic/boards/`;
`host-sim_*` and `dryrun-*` were regenerated with the current models.

## Pinned versions

| Thing | Version |
|---|---|
| QEMU (Cortex-M33) | 11.1.4 (Homebrew), machine `mps2-an505`, `-cpu cortex-m33` |
| Espressif QEMU | `esp-develop-9.2.2-20261109`, macOS arm64 tarball sha256 `35d0b689...300c792` |
| Arm compiler | arm-none-eabi-gcc 16.1.0 (PlatformIO `toolchain-rp2040-earlephilhower` 5.160100.260719) |
| TFLite Micro | `06f0b461` with CMSIS-NN `4ab83cc3` (`scripts/fetch_tflm.sh`) |
| ESP-IDF | 6.1.0 (PlatformIO `espressif32@7.1.3`) |
| esp-tflite-micro / ESP-NN | 1.4.1 / 1.4.1 (`firmware/esp32/dependencies.lock`) |
| ESP-DL | 3.3.15, commit `512ed0b0` (`firmware/emu/espdl/dependencies.lock`); esp-ppq 1.3.12 |

## When the real Pico 2 W is plugged in

```sh
firmware/flash.sh pico2            # hold BOOTSEL while plugging in the first time
ls /dev/cu.usbmodem*               # find the port
for m in machine-1-1 machine-2-1 machine-3-11; do for v in int8-pc int8-pt w4a8; do
  .venv/bin/python scripts/board_probe.py --port /dev/cu.usbmodemXXXX --machine $m --seed 0 --variant $v
done; done
.venv/bin/python firmware/emu/compare_targets.py pico2 qemu-cortex-m33
```
The last command prints, for each of the 9 runs, how many of the 500 scores are bit-identical on
the real and the emulated chip (expected: 500) and the real cycles next to the emulated
instructions (their ratio = average cycles per instruction on the RP2350).
The JSON files of the real board also give latency in ms and the arena size.

If the board does not show up as a serial port after flashing: the build targets the Pico 2;
for the Pico 2 W change `board = rpipico2` to `board = rpipico2w` in `firmware/rp2350/platformio.ini`
and flash again. (Not tested: no board was connected when this was written.)

## Real Pico 2 W run (Dec 4, 2026)

Flashed with `firmware/flash.sh pico2w` (new env `pico2w`, board `rpipico2w`). The normal build did not
enumerate as a USB serial port on this board; the diagnostic build `pico2w_debug` (waits 3 s after reset,
`-DCODA_BOOT_DEBUG`) does, and was used for all runs (flash it by copying
`firmware/rp2350/.pio/build/pico2w_debug/firmware.uf2` to the RP2350 drive while holding BOOTSEL).
Result (`firmware/emu/compare_targets.py pico2w qemu-cortex-m33`): 9 runs (3 machines x 3 variants x 500
probes), **4500/4500 scores bit-identical to the emulated Cortex-M33 and to host TFLite**, max difference 0.
Cycles per inference about 1.68 M at 150 MHz (11.2 ms), 1.11 cycles per emulated instruction; tensor arena
15,220 B (same as emulation). Root cause of the non-enumerating normal build not investigated.

## Not verified

- Instruction counts are not latency, and nothing here measures energy.
- ESP-DL was run with the ESP32-S3 model only (`espdl-s3`), not the ESP32-P4 one.
- Seeds 1-4 and other machines were not run in the emulators.
